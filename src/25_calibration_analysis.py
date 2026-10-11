from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "results" / "phase25_calibration_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_A_MODEL = (
    BASE_DIR / "results" / "phase11_tree_model_comparison" /
    "11_hist_gradient_boosting_model.joblib"
)
MODEL_A_INTERNAL = BASE_DIR / "model_data" / "09_A_internal_test_modelA.pkl.gz"
MODEL_A_EXTERNAL = BASE_DIR / "model_data" / "09_B_external_test_modelA.pkl.gz"
MODEL_A_FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing",
]

MODEL_B_MODEL = (
    BASE_DIR / "results" / "phase17_modelB_validation" /
    "17_hist_gradient_boosting_model.joblib"
)
MODEL_B_FEATURE_FILE = (
    BASE_DIR / "model_data_modelB" /
    "16_modelB_final_model_features.csv"
)
MODEL_B_INTERNAL = (
    BASE_DIR / "model_data_modelB" /
    "16_A_internal_test_modelB.pkl.gz"
)
MODEL_B_EXTERNAL = (
    BASE_DIR / "model_data_modelB" /
    "16_B_external_test_modelB.pkl.gz"
)

TARGET = "SepsisLabel"
N_BINS = 10
EPS = 1e-6

print("=" * 100, flush=True)
print("PHASE 25 - CALIBRATION ANALYSIS FOR FROZEN MODEL A AND MODEL B", flush=True)
print("=" * 100, flush=True)

required = [
    MODEL_A_MODEL, MODEL_A_INTERNAL, MODEL_A_EXTERNAL,
    MODEL_B_MODEL, MODEL_B_FEATURE_FILE,
    MODEL_B_INTERNAL, MODEL_B_EXTERNAL,
]
for p in required:
    if not p.exists():
        raise FileNotFoundError(p)

print("\nLoading frozen models...", flush=True)
model_a = joblib.load(MODEL_A_MODEL)
model_b = joblib.load(MODEL_B_MODEL)
model_b_features = pd.read_csv(MODEL_B_FEATURE_FILE)["feature"].tolist()
print("Frozen models loaded.", flush=True)

def calibration_intercept_slope(y_true, prob):
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)
    clipped = np.clip(prob, EPS, 1 - EPS)
    logit_prob = np.log(clipped / (1 - clipped)).reshape(-1, 1)

    recal = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000
    )
    recal.fit(logit_prob, y_true)
    return float(recal.intercept_[0]), float(recal.coef_[0][0])

def make_calibration_bins(y_true, prob, n_bins=N_BINS):
    df = pd.DataFrame({
        "y": np.asarray(y_true, dtype=int),
        "prob": np.asarray(prob, dtype=float),
    })
    df["bin"] = pd.qcut(
        df["prob"],
        q=n_bins,
        labels=False,
        duplicates="drop"
    )

    grouped = (
        df.groupby("bin", observed=True)
        .agg(
            observations=("y", "size"),
            mean_predicted_probability=("prob", "mean"),
            observed_event_rate=("y", "mean"),
            min_predicted_probability=("prob", "min"),
            max_predicted_probability=("prob", "max"),
        )
        .reset_index()
    )

    grouped["absolute_calibration_error"] = (
        grouped["mean_predicted_probability"] -
        grouped["observed_event_rate"]
    ).abs()

    grouped["bin_weight"] = (
        grouped["observations"] / grouped["observations"].sum()
    )
    return grouped

def expected_calibration_error(bin_table):
    return float(
        (
            bin_table["bin_weight"] *
            bin_table["absolute_calibration_error"]
        ).sum()
    )

def evaluate_calibration(feature_set_name, cohort_name, model, features, data_file):
    print(f"\n{feature_set_name} | {cohort_name}", flush=True)
    print("  Loading data...", flush=True)
    df = pd.read_pickle(data_file, compression="gzip")

    print(
        f"  Rows: {len(df):,} | Patients: {df['patient_id'].nunique():,}",
        flush=True
    )
    print("  Generating frozen-model probabilities...", flush=True)

    X = df[features]
    y = df[TARGET].astype(int).to_numpy()
    prob = model.predict_proba(X)[:, 1]

    print("  Calculating calibration statistics...", flush=True)

    prevalence = float(np.mean(y))
    mean_pred = float(np.mean(prob))
    brier = float(brier_score_loss(y, prob))
    intercept, slope = calibration_intercept_slope(y, prob)
    bins = make_calibration_bins(y, prob, N_BINS)
    ece = expected_calibration_error(bins)

    safe_model = feature_set_name.replace(" ", "_").replace("-", "")
    safe_cohort = cohort_name.replace(" ", "_")

    bins.insert(0, "feature_set", feature_set_name)
    bins.insert(1, "cohort", cohort_name)

    bins.to_csv(
        OUTPUT_DIR / f"25_{safe_model}_{safe_cohort}_calibration_bins.csv",
        index=False
    )

    plt.figure(figsize=(7.5, 7.0))
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, label="Perfect calibration")
    plt.plot(
        bins["mean_predicted_probability"],
        bins["observed_event_rate"],
        marker="o",
        linewidth=1.8,
        label=feature_set_name
    )

    max_axis = max(
        0.10,
        float(max(
            bins["mean_predicted_probability"].max(),
            bins["observed_event_rate"].max()
        )) * 1.15
    )
    max_axis = min(max_axis, 1.0)

    plt.xlim(0, max_axis)
    plt.ylim(0, max_axis)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed sepsis rate")
    plt.title(f"{feature_set_name}\n{cohort_name} calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"25_{safe_model}_{safe_cohort}_calibration_curve.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

    metrics = {
        "feature_set": feature_set_name,
        "cohort": cohort_name,
        "patients": int(df["patient_id"].nunique()),
        "rows": int(len(df)),
        "observed_prevalence": prevalence,
        "mean_predicted_probability": mean_pred,
        "prediction_minus_observed_prevalence": mean_pred - prevalence,
        "Brier_score": brier,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ECE_10_quantile_bins": ece,
        "number_of_calibration_bins": int(len(bins)),
    }

    print(f"  Observed prevalence: {prevalence:.6f}", flush=True)
    print(f"  Mean predicted probability: {mean_pred:.6f}", flush=True)
    print(f"  Brier score: {brier:.6f}", flush=True)
    print(f"  Calibration intercept: {intercept:.6f}", flush=True)
    print(f"  Calibration slope: {slope:.6f}", flush=True)
    print(f"  ECE: {ece:.6f}", flush=True)

    return metrics, bins

results = []
bin_tables = []

print("\nAnalyzing Model A...", flush=True)

m, b = evaluate_calibration(
    "Model A - bedside",
    "A_internal_test",
    model_a,
    MODEL_A_FEATURES,
    MODEL_A_INTERNAL,
)
results.append(m)
bin_tables.append(b)

m, b = evaluate_calibration(
    "Model A - bedside",
    "B_external_test",
    model_a,
    MODEL_A_FEATURES,
    MODEL_A_EXTERNAL,
)
results.append(m)
bin_tables.append(b)

print("\nAnalyzing Model B...", flush=True)

m, b = evaluate_calibration(
    "Model B - full clinical",
    "A_internal_test",
    model_b,
    model_b_features,
    MODEL_B_INTERNAL,
)
results.append(m)
bin_tables.append(b)

m, b = evaluate_calibration(
    "Model B - full clinical",
    "B_external_test",
    model_b,
    model_b_features,
    MODEL_B_EXTERNAL,
)
results.append(m)
bin_tables.append(b)

results_df = pd.DataFrame(results)
results_df.to_csv(
    OUTPUT_DIR / "25_calibration_summary.csv",
    index=False
)

pd.concat(bin_tables, ignore_index=True).to_csv(
    OUTPUT_DIR / "25_all_calibration_bins.csv",
    index=False
)

print("\nCreating combined calibration figures...", flush=True)

def plot_combined_for_cohort(cohort_name):
    subset_tables = [
        x for x in bin_tables
        if x["cohort"].iloc[0] == cohort_name
    ]

    plt.figure(figsize=(7.5, 7.0))
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, label="Perfect calibration")

    max_val = 0.10

    for table in subset_tables:
        label = table["feature_set"].iloc[0]
        plt.plot(
            table["mean_predicted_probability"],
            table["observed_event_rate"],
            marker="o",
            linewidth=1.8,
            label=label
        )
        max_val = max(
            max_val,
            float(table["mean_predicted_probability"].max()),
            float(table["observed_event_rate"].max()),
        )

    max_axis = min(max_val * 1.15, 1.0)
    plt.xlim(0, max_axis)
    plt.ylim(0, max_axis)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed sepsis rate")
    plt.title(f"Model A vs Model B calibration\n{cohort_name}")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"25_combined_{cohort_name}_calibration.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

plot_combined_for_cohort("A_internal_test")
plot_combined_for_cohort("B_external_test")

cross_rows = []

for feature_set in ["Model A - bedside", "Model B - full clinical"]:
    a_row = results_df[
        (results_df["feature_set"] == feature_set) &
        (results_df["cohort"] == "A_internal_test")
    ].iloc[0]

    b_row = results_df[
        (results_df["feature_set"] == feature_set) &
        (results_df["cohort"] == "B_external_test")
    ].iloc[0]

    for metric in [
        "observed_prevalence",
        "mean_predicted_probability",
        "Brier_score",
        "calibration_intercept",
        "calibration_slope",
        "ECE_10_quantile_bins",
    ]:
        cross_rows.append({
            "feature_set": feature_set,
            "metric": metric,
            "A_internal_test": float(a_row[metric]),
            "B_external_test": float(b_row[metric]),
            "B_minus_A_internal": float(b_row[metric] - a_row[metric]),
        })

cross_df = pd.DataFrame(cross_rows)

cross_df.to_csv(
    OUTPUT_DIR / "25_cross_hospital_calibration_change.csv",
    index=False
)

metadata = {
    "phase": 25,
    "analysis": "Calibration assessment",
    "models_refitted": False,
    "thresholds_used": False,
    "probability_recalibration_performed": False,
    "calibration_bins": "10 quantile-based bins",
    "calibration_intercept_slope":
        "Logistic recalibration model of outcome on logit(predicted probability)",
    "ideal_intercept": 0,
    "ideal_slope": 1,
    "purpose":
        "Post-development calibration assessment only; no model modification",
}

with open(
    OUTPUT_DIR / "25_calibration_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 100, flush=True)
print("PHASE 25 CALIBRATION SUMMARY", flush=True)
print("=" * 100, flush=True)

print(
    results_df[
        [
            "feature_set",
            "cohort",
            "observed_prevalence",
            "mean_predicted_probability",
            "Brier_score",
            "calibration_intercept",
            "calibration_slope",
            "ECE_10_quantile_bins",
        ]
    ].to_string(
        index=False,
        formatters={
            "observed_prevalence": "{:.6f}".format,
            "mean_predicted_probability": "{:.6f}".format,
            "Brier_score": "{:.6f}".format,
            "calibration_intercept": "{:.6f}".format,
            "calibration_slope": "{:.6f}".format,
            "ECE_10_quantile_bins": "{:.6f}".format,
        }
    )
)

print("\nCross-hospital calibration change:", flush=True)
print(
    cross_df.to_string(
        index=False,
        formatters={
            "A_internal_test": "{:.6f}".format,
            "B_external_test": "{:.6f}".format,
            "B_minus_A_internal": "{:.6f}".format,
        }
    )
)

print("\nFiles saved to:", flush=True)
print(OUTPUT_DIR, flush=True)

print("\nIMPORTANT:", flush=True)
print("1. No model was retrained.", flush=True)
print("2. No threshold was optimized or changed.", flush=True)
print("3. No probability recalibration was applied.", flush=True)
print("4. Calibration intercept 0 and slope 1 represent ideal calibration.", flush=True)
print("5. These results describe the calibration of the original frozen models.", flush=True)
