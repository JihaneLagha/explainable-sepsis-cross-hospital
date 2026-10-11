from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "results" / "phase26_validation_only_recalibration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-6
TARGET = "SepsisLabel"
N_BINS = 10

# ----------------------------------------------------------------------
# Frozen Model A
# ----------------------------------------------------------------------
MODEL_A_MODEL = (
    BASE_DIR / "results" / "phase11_tree_model_comparison" /
    "11_hist_gradient_boosting_model.joblib"
)
MODEL_A_VAL = BASE_DIR / "model_data" / "09_A_validation_modelA.pkl.gz"
MODEL_A_INTERNAL = BASE_DIR / "model_data" / "09_A_internal_test_modelA.pkl.gz"
MODEL_A_EXTERNAL = BASE_DIR / "model_data" / "09_B_external_test_modelA.pkl.gz"
MODEL_A_THRESHOLD_FILE = (
    BASE_DIR / "results" / "phase13_physionet_utility_thresholds" /
    "13_model_comparison_utility_optimized.csv"
)

MODEL_A_FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing",
]

# ----------------------------------------------------------------------
# Frozen Model B
# ----------------------------------------------------------------------
MODEL_B_MODEL = (
    BASE_DIR / "results" / "phase17_modelB_validation" /
    "17_hist_gradient_boosting_model.joblib"
)
MODEL_B_FEATURE_FILE = (
    BASE_DIR / "model_data_modelB" /
    "16_modelB_final_model_features.csv"
)
MODEL_B_VAL = (
    BASE_DIR / "model_data_modelB" /
    "16_A_validation_modelB.pkl.gz"
)
MODEL_B_INTERNAL = (
    BASE_DIR / "model_data_modelB" /
    "16_A_internal_test_modelB.pkl.gz"
)
MODEL_B_EXTERNAL = (
    BASE_DIR / "model_data_modelB" /
    "16_B_external_test_modelB.pkl.gz"
)
MODEL_B_THRESHOLD_FILE = (
    BASE_DIR / "results" / "phase17_modelB_validation" /
    "17_modelB_validation_comparison.csv"
)

print("=" * 104, flush=True)
print("PHASE 26 - VALIDATION-ONLY LOGISTIC RECALIBRATION OF FROZEN MODELS", flush=True)
print("=" * 104, flush=True)

required = [
    MODEL_A_MODEL, MODEL_A_VAL, MODEL_A_INTERNAL, MODEL_A_EXTERNAL,
    MODEL_A_THRESHOLD_FILE,
    MODEL_B_MODEL, MODEL_B_FEATURE_FILE, MODEL_B_VAL,
    MODEL_B_INTERNAL, MODEL_B_EXTERNAL, MODEL_B_THRESHOLD_FILE,
]
for p in required:
    if not p.exists():
        raise FileNotFoundError(p)

print("\nLoading frozen models and features...", flush=True)

model_a = joblib.load(MODEL_A_MODEL)
model_b = joblib.load(MODEL_B_MODEL)
features_b = pd.read_csv(MODEL_B_FEATURE_FILE)["feature"].tolist()

# Frozen original thresholds
a_thr_table = pd.read_csv(MODEL_A_THRESHOLD_FILE)
a_row = a_thr_table[a_thr_table["model"] == "hist_gradient_boosting"]
if len(a_row) != 1:
    raise ValueError("Could not identify Model A HGB threshold")
THRESHOLD_A = float(a_row.iloc[0]["utility_optimal_threshold"])

b_thr_table = pd.read_csv(MODEL_B_THRESHOLD_FILE)
b_row = b_thr_table[b_thr_table["model"] == "hist_gradient_boosting"]
if len(b_row) != 1:
    raise ValueError("Could not identify Model B HGB threshold")
THRESHOLD_B = float(b_row.iloc[0]["utility_optimal_threshold"])

print(f"Model A frozen threshold: {THRESHOLD_A:.6f}", flush=True)
print(f"Model B frozen threshold: {THRESHOLD_B:.6f}", flush=True)

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))

def expit(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))

def fit_logistic_recalibrator(y, raw_prob):
    X = logit(raw_prob).reshape(-1, 1)
    cal = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000
    )
    cal.fit(X, y)
    return cal

def apply_recalibrator(cal, raw_prob):
    return cal.predict_proba(
        logit(raw_prob).reshape(-1, 1)
    )[:, 1]

def calibration_intercept_slope(y_true, prob):
    cal = fit_logistic_recalibrator(y_true, prob)
    return float(cal.intercept_[0]), float(cal.coef_[0][0])

def make_bins(y, prob):
    d = pd.DataFrame({"y": y, "prob": prob})
    d["bin"] = pd.qcut(
        d["prob"],
        q=N_BINS,
        labels=False,
        duplicates="drop"
    )
    g = (
        d.groupby("bin", observed=True)
        .agg(
            observations=("y", "size"),
            mean_predicted_probability=("prob", "mean"),
            observed_event_rate=("y", "mean"),
        )
        .reset_index()
    )
    g["absolute_error"] = (
        g["mean_predicted_probability"] -
        g["observed_event_rate"]
    ).abs()
    g["weight"] = g["observations"] / g["observations"].sum()
    return g

def ece_from_bins(g):
    return float((g["weight"] * g["absolute_error"]).sum())

def summarize(y, prob):
    intercept, slope = calibration_intercept_slope(y, prob)
    bins = make_bins(y, prob)
    return {
        "observed_prevalence": float(np.mean(y)),
        "mean_predicted_probability": float(np.mean(prob)),
        "Brier_score": float(brier_score_loss(y, prob)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ECE_10_quantile_bins": ece_from_bins(bins),
    }, bins

def process_model(
    feature_set,
    model,
    features,
    val_file,
    internal_file,
    external_file,
    frozen_threshold,
):
    print("\n" + "-" * 104, flush=True)
    print(feature_set, flush=True)
    print("-" * 104, flush=True)

    print("Loading A_validation...", flush=True)
    val = pd.read_pickle(val_file, compression="gzip")
    y_val = val[TARGET].astype(int).to_numpy()
    raw_val = model.predict_proba(val[features])[:, 1]

    print("Fitting logistic recalibrator on A_validation ONLY...", flush=True)
    recal = fit_logistic_recalibrator(y_val, raw_val)

    cal_intercept = float(recal.intercept_[0])
    cal_slope = float(recal.coef_[0][0])

    print(f"Recalibration intercept: {cal_intercept:.6f}", flush=True)
    print(f"Recalibration slope: {cal_slope:.6f}", flush=True)

    # Monotonic mapping of the original frozen decision threshold.
    transformed_threshold = float(
        apply_recalibrator(
            recal,
            np.array([frozen_threshold], dtype=float)
        )[0]
    )

    print(
        f"Original frozen threshold {frozen_threshold:.6f} "
        f"maps to calibrated probability {transformed_threshold:.6f}",
        flush=True
    )

    joblib.dump(
        recal,
        OUTPUT_DIR /
        f"26_{feature_set.replace(' ', '_').replace('-', '')}_recalibrator.joblib"
    )

    rows = []
    plot_data = []

    for cohort_name, file in [
        ("A_validation_calibration_fit", val_file),
        ("A_internal_test", internal_file),
        ("B_external_test", external_file),
    ]:
        print(f"\n{cohort_name}: loading and predicting...", flush=True)

        df = pd.read_pickle(file, compression="gzip")
        y = df[TARGET].astype(int).to_numpy()
        raw_prob = model.predict_proba(df[features])[:, 1]
        cal_prob = apply_recalibrator(recal, raw_prob)

        raw_metrics, raw_bins = summarize(y, raw_prob)
        cal_metrics, cal_bins = summarize(y, cal_prob)

        for probability_type, metrics in [
            ("raw", raw_metrics),
            ("recalibrated", cal_metrics),
        ]:
            rows.append({
                "feature_set": feature_set,
                "cohort": cohort_name,
                "probability_type": probability_type,
                **metrics,
            })

        safe_model = feature_set.replace(" ", "_").replace("-", "")
        safe_cohort = cohort_name.replace(" ", "_")

        raw_bins.to_csv(
            OUTPUT_DIR /
            f"26_{safe_model}_{safe_cohort}_raw_bins.csv",
            index=False
        )
        cal_bins.to_csv(
            OUTPUT_DIR /
            f"26_{safe_model}_{safe_cohort}_recalibrated_bins.csv",
            index=False
        )

        plot_data.append(
            (cohort_name, raw_bins, cal_bins)
        )

        print(
            "  Raw: "
            f"Brier={raw_metrics['Brier_score']:.6f}, "
            f"Intercept={raw_metrics['calibration_intercept']:.4f}, "
            f"Slope={raw_metrics['calibration_slope']:.4f}, "
            f"ECE={raw_metrics['ECE_10_quantile_bins']:.4f}",
            flush=True
        )
        print(
            "  Recalibrated: "
            f"Brier={cal_metrics['Brier_score']:.6f}, "
            f"Intercept={cal_metrics['calibration_intercept']:.4f}, "
            f"Slope={cal_metrics['calibration_slope']:.4f}, "
            f"ECE={cal_metrics['ECE_10_quantile_bins']:.4f}",
            flush=True
        )

    # Plots only for test cohorts, not calibration-fit validation.
    for cohort_name, raw_bins, cal_bins in plot_data:
        if cohort_name == "A_validation_calibration_fit":
            continue

        plt.figure(figsize=(7.5, 7.0))
        plt.plot(
            [0, 1], [0, 1],
            linestyle="--",
            linewidth=1.2,
            label="Perfect calibration"
        )
        plt.plot(
            raw_bins["mean_predicted_probability"],
            raw_bins["observed_event_rate"],
            marker="o",
            linewidth=1.6,
            label="Raw"
        )
        plt.plot(
            cal_bins["mean_predicted_probability"],
            cal_bins["observed_event_rate"],
            marker="o",
            linewidth=1.6,
            label="Recalibrated"
        )

        max_axis = max(
            0.10,
            float(max(
                raw_bins["mean_predicted_probability"].max(),
                raw_bins["observed_event_rate"].max(),
                cal_bins["mean_predicted_probability"].max(),
                cal_bins["observed_event_rate"].max(),
            )) * 1.15
        )
        max_axis = min(max_axis, 1.0)

        plt.xlim(0, max_axis)
        plt.ylim(0, max_axis)
        plt.xlabel("Mean predicted probability")
        plt.ylabel("Observed sepsis rate")
        plt.title(f"{feature_set}\n{cohort_name}: raw vs recalibrated")
        plt.legend()
        plt.tight_layout()

        safe_model = feature_set.replace(" ", "_").replace("-", "")
        plt.savefig(
            OUTPUT_DIR /
            f"26_{safe_model}_{cohort_name}_raw_vs_recalibrated.png",
            dpi=220,
            bbox_inches="tight"
        )
        plt.close()

    return rows, {
        "feature_set": feature_set,
        "validation_recalibration_intercept": cal_intercept,
        "validation_recalibration_slope": cal_slope,
        "original_frozen_threshold": frozen_threshold,
        "mapped_recalibrated_threshold": transformed_threshold,
    }

all_rows = []
mapping_rows = []

rows, mapping = process_model(
    "Model A - bedside",
    model_a,
    MODEL_A_FEATURES,
    MODEL_A_VAL,
    MODEL_A_INTERNAL,
    MODEL_A_EXTERNAL,
    THRESHOLD_A,
)
all_rows.extend(rows)
mapping_rows.append(mapping)

rows, mapping = process_model(
    "Model B - full clinical",
    model_b,
    features_b,
    MODEL_B_VAL,
    MODEL_B_INTERNAL,
    MODEL_B_EXTERNAL,
    THRESHOLD_B,
)
all_rows.extend(rows)
mapping_rows.append(mapping)

results = pd.DataFrame(all_rows)
mappings = pd.DataFrame(mapping_rows)

results.to_csv(
    OUTPUT_DIR / "26_recalibration_results.csv",
    index=False
)
mappings.to_csv(
    OUTPUT_DIR / "26_threshold_mapping.csv",
    index=False
)

# Test-cohort improvement table
test_rows = []

for feature_set in results["feature_set"].unique():
    for cohort in ["A_internal_test", "B_external_test"]:
        raw = results[
            (results["feature_set"] == feature_set) &
            (results["cohort"] == cohort) &
            (results["probability_type"] == "raw")
        ].iloc[0]

        cal = results[
            (results["feature_set"] == feature_set) &
            (results["cohort"] == cohort) &
            (results["probability_type"] == "recalibrated")
        ].iloc[0]

        test_rows.append({
            "feature_set": feature_set,
            "cohort": cohort,
            "raw_mean_probability": raw["mean_predicted_probability"],
            "recalibrated_mean_probability": cal["mean_predicted_probability"],
            "observed_prevalence": raw["observed_prevalence"],
            "raw_Brier": raw["Brier_score"],
            "recalibrated_Brier": cal["Brier_score"],
            "Brier_change": cal["Brier_score"] - raw["Brier_score"],
            "raw_calibration_intercept": raw["calibration_intercept"],
            "recalibrated_calibration_intercept": cal["calibration_intercept"],
            "raw_calibration_slope": raw["calibration_slope"],
            "recalibrated_calibration_slope": cal["calibration_slope"],
            "raw_ECE": raw["ECE_10_quantile_bins"],
            "recalibrated_ECE": cal["ECE_10_quantile_bins"],
            "ECE_change": cal["ECE_10_quantile_bins"] - raw["ECE_10_quantile_bins"],
        })

comparison = pd.DataFrame(test_rows)
comparison.to_csv(
    OUTPUT_DIR / "26_raw_vs_recalibrated_test_comparison.csv",
    index=False
)

metadata = {
    "phase": 26,
    "analysis": "Secondary validation-only probability recalibration",
    "recalibration_method":
        "Logistic recalibration: outcome ~ intercept + slope * logit(raw predicted probability)",
    "recalibration_fit_dataset": "A_validation only",
    "evaluation_datasets": [
        "A_internal_test",
        "B_external_test"
    ],
    "base_models_refitted": False,
    "primary_model_selection_changed": False,
    "primary_external_validation_changed": False,
    "external_B_used_to_fit_recalibration": False,
    "external_B_used_to_select_recalibration": False,
    "threshold_policy":
        "Original frozen thresholds are not retuned; their equivalent values under the monotonic recalibration mapping are reported only.",
    "interpretation":
        "Secondary calibration analysis. Primary discrimination and utility results remain those of the original frozen models.",
}

with open(
    OUTPUT_DIR / "26_recalibration_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 104, flush=True)
print("PHASE 26 RECALIBRATION SUMMARY", flush=True)
print("=" * 104, flush=True)

print(
    comparison.to_string(
        index=False,
        formatters={
            "raw_mean_probability": "{:.6f}".format,
            "recalibrated_mean_probability": "{:.6f}".format,
            "observed_prevalence": "{:.6f}".format,
            "raw_Brier": "{:.6f}".format,
            "recalibrated_Brier": "{:.6f}".format,
            "Brier_change": "{:.6f}".format,
            "raw_calibration_intercept": "{:.6f}".format,
            "recalibrated_calibration_intercept": "{:.6f}".format,
            "raw_calibration_slope": "{:.6f}".format,
            "recalibrated_calibration_slope": "{:.6f}".format,
            "raw_ECE": "{:.6f}".format,
            "recalibrated_ECE": "{:.6f}".format,
            "ECE_change": "{:.6f}".format,
        }
    )
)

print("\nThreshold mapping under recalibration:", flush=True)
print(
    mappings.to_string(
        index=False,
        formatters={
            "validation_recalibration_intercept": "{:.6f}".format,
            "validation_recalibration_slope": "{:.6f}".format,
            "original_frozen_threshold": "{:.6f}".format,
            "mapped_recalibrated_threshold": "{:.6f}".format,
        }
    )
)

print("\nFiles saved to:", flush=True)
print(OUTPUT_DIR, flush=True)

print("\nIMPORTANT:", flush=True)
print("1. Recalibration was fitted on A_validation ONLY.", flush=True)
print("2. Neither base HGB model was retrained.", flush=True)
print("3. Hospital B was not used to fit the recalibration mapping.", flush=True)
print("4. Primary Model A/Model B external-validation results remain unchanged.", flush=True)
print("5. This phase asks whether absolute risk estimates can be improved without changing model ranking.", flush=True)
