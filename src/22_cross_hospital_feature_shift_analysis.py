from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
SHAP_DIR = BASE_DIR / "results" / "phase21_shap_explainability"
OUTPUT_DIR = BASE_DIR / "results" / "phase22_cross_hospital_feature_shift"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_A_A = BASE_DIR / "model_data" / "09_A_internal_test_modelA.pkl.gz"
MODEL_A_B = BASE_DIR / "model_data" / "09_B_external_test_modelA.pkl.gz"

MODEL_B_A = BASE_DIR / "model_data_modelB" / "16_A_internal_test_modelB.pkl.gz"
MODEL_B_B = BASE_DIR / "model_data_modelB" / "16_B_external_test_modelB.pkl.gz"

MODEL_B_FEATURE_FILE = (
    BASE_DIR / "model_data_modelB" /
    "16_modelB_final_model_features.csv"
)

SHAP_FILE = SHAP_DIR / "21_all_global_SHAP_importance.csv"

MODEL_A_FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing"
]

print("=" * 100)
print("PHASE 22 - CROSS-HOSPITAL INPUT DISTRIBUTION SHIFT + SHAP CONTEXT")
print("=" * 100)

for p in [
    MODEL_A_A, MODEL_A_B,
    MODEL_B_A, MODEL_B_B,
    MODEL_B_FEATURE_FILE,
    SHAP_FILE
]:
    if not p.exists():
        raise FileNotFoundError(p)

MODEL_B_FEATURES = pd.read_csv(
    MODEL_B_FEATURE_FILE
)["feature"].tolist()

shap_all = pd.read_csv(SHAP_FILE)

def pooled_smd(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    mean_a = np.mean(a)
    mean_b = np.mean(b)

    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)

    pooled_sd = np.sqrt((var_a + var_b) / 2.0)

    if pooled_sd == 0 or np.isnan(pooled_sd):
        return np.nan

    return (mean_b - mean_a) / pooled_sd

def summarize_feature_shift(feature_set, features, file_a, file_b):
    print("\n" + "-" * 100)
    print(feature_set)
    print("-" * 100)

    A = pd.read_pickle(file_a, compression="gzip")
    B = pd.read_pickle(file_b, compression="gzip")

    rows = []

    for feature in features:
        x_a = pd.to_numeric(A[feature], errors="coerce").to_numpy(dtype=float)
        x_b = pd.to_numeric(B[feature], errors="coerce").to_numpy(dtype=float)

        is_binary = (
            feature == "Gender" or
            feature.endswith("_missing")
        )

        row = {
            "feature_set": feature_set,
            "feature": feature,
            "feature_type": "binary" if is_binary else "continuous",
            "A_mean": float(np.mean(x_a)),
            "B_mean": float(np.mean(x_b)),
            "B_minus_A_mean": float(np.mean(x_b) - np.mean(x_a)),
            "A_median": float(np.median(x_a)),
            "B_median": float(np.median(x_b)),
            "A_p25": float(np.quantile(x_a, 0.25)),
            "A_p75": float(np.quantile(x_a, 0.75)),
            "B_p25": float(np.quantile(x_b, 0.25)),
            "B_p75": float(np.quantile(x_b, 0.75)),
            "standardized_mean_difference_B_minus_A":
                float(pooled_smd(x_a, x_b)),
        }

        if is_binary:
            row["A_prevalence"] = float(np.mean(x_a))
            row["B_prevalence"] = float(np.mean(x_b))
            row["prevalence_difference_B_minus_A"] = float(
                np.mean(x_b) - np.mean(x_a)
            )
        else:
            row["A_prevalence"] = np.nan
            row["B_prevalence"] = np.nan
            row["prevalence_difference_B_minus_A"] = np.nan

        rows.append(row)

    out = pd.DataFrame(rows)

    shap_subset = shap_all[
        shap_all["feature_set"] == feature_set
    ].copy()

    shap_a = shap_subset[
        shap_subset["cohort"] == "A_internal_test"
    ][
        ["feature", "mean_abs_SHAP", "mean_signed_SHAP"]
    ].rename(columns={
        "mean_abs_SHAP": "A_mean_abs_SHAP",
        "mean_signed_SHAP": "A_mean_signed_SHAP",
    })

    shap_b = shap_subset[
        shap_subset["cohort"] == "B_external_test"
    ][
        ["feature", "mean_abs_SHAP", "mean_signed_SHAP"]
    ].rename(columns={
        "mean_abs_SHAP": "B_mean_abs_SHAP",
        "mean_signed_SHAP": "B_mean_signed_SHAP",
    })

    out = out.merge(shap_a, on="feature", how="left")
    out = out.merge(shap_b, on="feature", how="left")

    out["abs_SMD"] = out[
        "standardized_mean_difference_B_minus_A"
    ].abs()

    out["SHAP_abs_change_B_minus_A"] = (
        out["B_mean_abs_SHAP"] -
        out["A_mean_abs_SHAP"]
    )

    out["SHAP_signed_change_B_minus_A"] = (
        out["B_mean_signed_SHAP"] -
        out["A_mean_signed_SHAP"]
    )

    out["SHAP_rank_A"] = (
        out["A_mean_abs_SHAP"]
        .rank(ascending=False, method="min")
    )
    out["SHAP_rank_B"] = (
        out["B_mean_abs_SHAP"]
        .rank(ascending=False, method="min")
    )
    out["SHAP_rank_change_B_minus_A"] = (
        out["SHAP_rank_B"] -
        out["SHAP_rank_A"]
    )

    safe = (
        feature_set
        .replace(" ", "_")
        .replace("-", "")
    )

    out.to_csv(
        OUTPUT_DIR / f"22_{safe}_feature_shift.csv",
        index=False
    )

    print("\nTop 15 features by absolute standardized mean difference:")
    print(
        out.sort_values("abs_SMD", ascending=False)[
            [
                "feature",
                "feature_type",
                "A_mean",
                "B_mean",
                "standardized_mean_difference_B_minus_A",
                "A_mean_abs_SHAP",
                "B_mean_abs_SHAP",
                "SHAP_signed_change_B_minus_A",
            ]
        ].head(15).to_string(
            index=False,
            formatters={
                "A_mean": "{:.4f}".format,
                "B_mean": "{:.4f}".format,
                "standardized_mean_difference_B_minus_A": "{:.4f}".format,
                "A_mean_abs_SHAP": "{:.4f}".format,
                "B_mean_abs_SHAP": "{:.4f}".format,
                "SHAP_signed_change_B_minus_A": "{:.4f}".format,
            }
        )
    )

    print("\nTop 15 features by Hospital B SHAP importance:")
    print(
        out.sort_values(
            "B_mean_abs_SHAP",
            ascending=False
        )[
            [
                "feature",
                "A_mean",
                "B_mean",
                "standardized_mean_difference_B_minus_A",
                "A_mean_abs_SHAP",
                "B_mean_abs_SHAP",
                "A_mean_signed_SHAP",
                "B_mean_signed_SHAP",
            ]
        ].head(15).to_string(
            index=False,
            formatters={
                "A_mean": "{:.4f}".format,
                "B_mean": "{:.4f}".format,
                "standardized_mean_difference_B_minus_A": "{:.4f}".format,
                "A_mean_abs_SHAP": "{:.4f}".format,
                "B_mean_abs_SHAP": "{:.4f}".format,
                "A_mean_signed_SHAP": "{:.4f}".format,
                "B_mean_signed_SHAP": "{:.4f}".format,
            }
        )
    )

    return out


model_a_shift = summarize_feature_shift(
    "Model A - bedside",
    MODEL_A_FEATURES,
    MODEL_A_A,
    MODEL_A_B,
)

model_b_shift = summarize_feature_shift(
    "Model B - full clinical",
    MODEL_B_FEATURES,
    MODEL_B_A,
    MODEL_B_B,
)

all_shift = pd.concat(
    [model_a_shift, model_b_shift],
    ignore_index=True
)

all_shift.to_csv(
    OUTPUT_DIR / "22_all_feature_shift_with_SHAP.csv",
    index=False
)

model_b_focus = (
    model_b_shift
    .sort_values("B_mean_abs_SHAP", ascending=False)
    .head(15)
    .copy()
)

model_b_focus.to_csv(
    OUTPUT_DIR / "22_modelB_top_external_SHAP_feature_shift_focus.csv",
    index=False
)

print("\n" + "=" * 100)
print("PHASE 22 CROSS-HOSPITAL FEATURE SHIFT COMPLETE")
print("=" * 100)

print("\nModel B: top external SHAP features with input shift:")
print(
    model_b_focus[
        [
            "feature",
            "A_mean",
            "B_mean",
            "standardized_mean_difference_B_minus_A",
            "A_mean_abs_SHAP",
            "B_mean_abs_SHAP",
            "A_mean_signed_SHAP",
            "B_mean_signed_SHAP",
        ]
    ].to_string(
        index=False,
        formatters={
            "A_mean": "{:.4f}".format,
            "B_mean": "{:.4f}".format,
            "standardized_mean_difference_B_minus_A": "{:.4f}".format,
            "A_mean_abs_SHAP": "{:.4f}".format,
            "B_mean_abs_SHAP": "{:.4f}".format,
            "A_mean_signed_SHAP": "{:.4f}".format,
            "B_mean_signed_SHAP": "{:.4f}".format,
        }
    )
)

metadata = {
    "phase": 22,
    "purpose":
        "Post hoc descriptive analysis of cross-hospital input distribution shift and SHAP context",
    "development_comparison":
        "Hospital A internal test versus Hospital B external test",
    "models_refitted": False,
    "thresholds_retuned": False,
    "primary_shift_measure":
        "Standardized mean difference (B minus A)",
    "SHAP_values":
        "Imported from frozen-model Phase 21 analysis",
    "interpretation":
        "Descriptive association only; no causal claims and no model tuning",
}

with open(
    OUTPUT_DIR / "22_feature_shift_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. This is a POST HOC transportability analysis; it does not alter either frozen model.")
print("2. Hospital B is used descriptively only, not for tuning.")
print("3. Large feature shifts alongside large SHAP contributions can suggest mechanisms of transportability loss, but do not prove causality.")
