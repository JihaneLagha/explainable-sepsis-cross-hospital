from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    print("\nERROR: The 'shap' package is not installed.")
    print("Install it with:")
    print("  python -m pip install shap")
    print("\nThen run this script again.")
    sys.exit(1)

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "results" / "phase21_shap_explainability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLE_ROWS = 2000

# ----------------------------------------------------------------------
# Frozen Model A
# ----------------------------------------------------------------------
MODEL_A_MODEL_FILE = (
    BASE_DIR / "results" / "phase11_tree_model_comparison" /
    "11_hist_gradient_boosting_model.joblib"
)

MODEL_A_FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing"
]

MODEL_A_COHORTS = {
    "A_internal_test":
        BASE_DIR / "model_data" / "09_A_internal_test_modelA.pkl.gz",
    "B_external_test":
        BASE_DIR / "model_data" / "09_B_external_test_modelA.pkl.gz",
}

# ----------------------------------------------------------------------
# Frozen Model B
# ----------------------------------------------------------------------
MODEL_B_MODEL_FILE = (
    BASE_DIR / "results" / "phase17_modelB_validation" /
    "17_hist_gradient_boosting_model.joblib"
)

MODEL_B_FEATURE_FILE = (
    BASE_DIR / "model_data_modelB" /
    "16_modelB_final_model_features.csv"
)

MODEL_B_COHORTS = {
    "A_internal_test":
        BASE_DIR / "model_data_modelB" / "16_A_internal_test_modelB.pkl.gz",
    "B_external_test":
        BASE_DIR / "model_data_modelB" / "16_B_external_test_modelB.pkl.gz",
}

print("=" * 100)
print("PHASE 21 - SHAP EXPLAINABILITY FOR FROZEN MODEL A AND MODEL B")
print("=" * 100)

for p in [
    MODEL_A_MODEL_FILE,
    MODEL_B_MODEL_FILE,
    MODEL_B_FEATURE_FILE,
    *MODEL_A_COHORTS.values(),
    *MODEL_B_COHORTS.values(),
]:
    if not p.exists():
        raise FileNotFoundError(p)

model_a = joblib.load(MODEL_A_MODEL_FILE)
model_b = joblib.load(MODEL_B_MODEL_FILE)
model_b_features = pd.read_csv(MODEL_B_FEATURE_FILE)["feature"].tolist()

rng = np.random.default_rng(SEED)

def sample_rows(df, n_rows):
    if len(df) <= n_rows:
        return df.copy().reset_index(drop=True)

    idx = rng.choice(
        len(df),
        size=n_rows,
        replace=False
    )
    return df.iloc[np.sort(idx)].reset_index(drop=True)

def normalize_shap_values(values):
    # SHAP versions can return:
    # - ndarray (n_samples, n_features)
    # - list [class0, class1]
    # - ndarray (n_samples, n_features, n_outputs)
    if isinstance(values, list):
        if len(values) == 2:
            return np.asarray(values[1])
        return np.asarray(values[0])

    arr = np.asarray(values)

    if arr.ndim == 3:
        # For binary classification prefer positive-class output.
        if arr.shape[2] == 2:
            return arr[:, :, 1]
        return arr[:, :, 0]

    return arr

def explain_one(feature_set, cohort_name, model, features, data_file):
    print("\n" + "-" * 100)
    print(f"{feature_set} | {cohort_name}")
    print("-" * 100)

    df = pd.read_pickle(data_file, compression="gzip")
    sample = sample_rows(df, SAMPLE_ROWS)

    X = sample[features].copy()

    print(f"Rows in cohort: {len(df):,}")
    print(f"Rows sampled for SHAP: {len(X):,}")
    print(f"Features: {len(features)}")

    try:
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation="tree_path_dependent",
            model_output="raw"
        )
        raw_values = explainer.shap_values(X)
    except Exception as e:
        print("\nTreeExplainer failed.")
        print(f"Error: {e}")
        print(
            "\nPlease send this exact error back before changing "
            "the model or installing another package."
        )
        raise

    shap_values = normalize_shap_values(raw_values)

    if shap_values.shape != X.shape:
        raise ValueError(
            f"Unexpected SHAP shape {shap_values.shape}; "
            f"expected {X.shape}"
        )

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)

    importance = pd.DataFrame({
        "feature_set": feature_set,
        "cohort": cohort_name,
        "feature": features,
        "mean_abs_SHAP": mean_abs,
        "mean_signed_SHAP": mean_signed,
    }).sort_values(
        "mean_abs_SHAP",
        ascending=False
    ).reset_index(drop=True)

    safe_feature_set = feature_set.replace(" ", "_").replace("-", "")
    prefix = f"21_{safe_feature_set}_{cohort_name}"

    importance.to_csv(
        OUTPUT_DIR / f"{prefix}_global_SHAP_importance.csv",
        index=False
    )

    # Save sampled rows and SHAP values for reproducibility.
    sample_meta = sample[
        ["patient_id", "source_set", "SepsisLabel"]
    ].copy()

    shap_df = pd.DataFrame(
        shap_values,
        columns=features
    )

    pd.concat(
        [sample_meta, shap_df],
        axis=1
    ).to_pickle(
        OUTPUT_DIR / f"{prefix}_SHAP_values.pkl.gz",
        compression="gzip"
    )

    # Global bar plot
    plt.figure(figsize=(9, 7))
    shap.summary_plot(
        shap_values,
        X,
        plot_type="bar",
        max_display=min(20, len(features)),
        show=False
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"{prefix}_SHAP_bar.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close()

    # Beeswarm summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X,
        max_display=min(20, len(features)),
        show=False
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"{prefix}_SHAP_beeswarm.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close()

    print("\nTop 15 features by mean |SHAP|:")
    print(
        importance[
            ["feature", "mean_abs_SHAP", "mean_signed_SHAP"]
        ].head(15).to_string(
            index=False,
            formatters={
                "mean_abs_SHAP": "{:.6f}".format,
                "mean_signed_SHAP": "{:.6f}".format,
            }
        )
    )

    return importance

all_importance = []

for cohort_name, data_file in MODEL_A_COHORTS.items():
    all_importance.append(
        explain_one(
            "Model A - bedside",
            cohort_name,
            model_a,
            MODEL_A_FEATURES,
            data_file,
        )
    )

for cohort_name, data_file in MODEL_B_COHORTS.items():
    all_importance.append(
        explain_one(
            "Model B - full clinical",
            cohort_name,
            model_b,
            model_b_features,
            data_file,
        )
    )

importance_all = pd.concat(
    all_importance,
    ignore_index=True
)

importance_all.to_csv(
    OUTPUT_DIR / "21_all_global_SHAP_importance.csv",
    index=False
)

# ----------------------------------------------------------------------
# Rank-shift summary between Hospital A internal and Hospital B external
# ----------------------------------------------------------------------
rank_rows = []

for feature_set in [
    "Model A - bedside",
    "Model B - full clinical",
]:
    subset = importance_all[
        importance_all["feature_set"] == feature_set
    ].copy()

    a_imp = subset[
        subset["cohort"] == "A_internal_test"
    ][["feature", "mean_abs_SHAP"]].copy()

    b_imp = subset[
        subset["cohort"] == "B_external_test"
    ][["feature", "mean_abs_SHAP"]].copy()

    a_imp["rank_A"] = (
        a_imp["mean_abs_SHAP"]
        .rank(ascending=False, method="min")
    )
    b_imp["rank_B"] = (
        b_imp["mean_abs_SHAP"]
        .rank(ascending=False, method="min")
    )

    merged = a_imp.merge(
        b_imp,
        on="feature",
        suffixes=("_A", "_B")
    )

    merged["feature_set"] = feature_set
    merged["rank_change_B_minus_A"] = (
        merged["rank_B"] - merged["rank_A"]
    )
    merged["abs_SHAP_ratio_B_over_A"] = np.where(
        merged["mean_abs_SHAP_A"] > 0,
        merged["mean_abs_SHAP_B"] /
        merged["mean_abs_SHAP_A"],
        np.nan
    )

    rank_rows.append(merged)

rank_shift = pd.concat(
    rank_rows,
    ignore_index=True
)

rank_shift.to_csv(
    OUTPUT_DIR / "21_SHAP_rank_shift_A_to_B.csv",
    index=False
)

print("\n" + "=" * 100)
print("PHASE 21 SHAP EXPLAINABILITY COMPLETE")
print("=" * 100)

for feature_set in [
    "Model A - bedside",
    "Model B - full clinical",
]:
    print(f"\n{feature_set} - top 10 on Hospital A internal test:")
    temp = importance_all[
        (importance_all["feature_set"] == feature_set) &
        (importance_all["cohort"] == "A_internal_test")
    ].head(10)
    print(
        temp[["feature", "mean_abs_SHAP"]].to_string(
            index=False,
            formatters={"mean_abs_SHAP": "{:.6f}".format}
        )
    )

    print(f"\n{feature_set} - top 10 on Hospital B external test:")
    temp = importance_all[
        (importance_all["feature_set"] == feature_set) &
        (importance_all["cohort"] == "B_external_test")
    ].head(10)
    print(
        temp[["feature", "mean_abs_SHAP"]].to_string(
            index=False,
            formatters={"mean_abs_SHAP": "{:.6f}".format}
        )
    )

metadata = {
    "phase": 21,
    "method": "SHAP TreeExplainer",
    "model_output": "raw",
    "feature_perturbation": "tree_path_dependent",
    "sample_rows_per_cohort_per_model": SAMPLE_ROWS,
    "random_seed": SEED,
    "model_A_frozen": True,
    "model_B_frozen": True,
    "models_refitted": False,
    "thresholds_retuned": False,
    "purpose":
        "Post hoc explainability and cross-hospital feature-importance comparison",
}

with open(
    OUTPUT_DIR / "21_SHAP_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. SHAP is post hoc explanation only; no model was retrained.")
print("2. Hospital B was not used for tuning.")
print("3. SHAP values are on the model RAW output scale, not probability points.")
print("4. Differences in SHAP magnitude/ranking across hospitals are descriptive and not causal effects.")
