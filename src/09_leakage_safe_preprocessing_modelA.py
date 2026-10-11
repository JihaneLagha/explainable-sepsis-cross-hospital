from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = BASE_DIR / "interim"
SPLIT_DIR = BASE_DIR / "splits"
OUTPUT_DIR = BASE_DIR / "model_data"
OUTPUT_DIR.mkdir(exist_ok=True)

# Frozen primary Model A features from Phase 8
BEDSIDE_VARS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
STATIC_VARS = ["Age", "Gender"]
TIME_VARS = ["ICULOS"]

BASE_FEATURES = BEDSIDE_VARS + STATIC_VARS + TIME_VARS

# Missingness indicators are added only for variables that are genuinely missing
MISSING_INDICATOR_VARS = BEDSIDE_VARS

# Carry the last observed bedside value forward for at most 6 hourly rows.
# Because the source data are hourly, this corresponds to at most ~6 hours.
FORWARD_FILL_LIMIT = 6

FILES = {
    "A": INTERIM_DIR / "setA_hourly_raw.pkl.gz",
    "B": INTERIM_DIR / "setB_hourly_raw.pkl.gz",
}

SPLIT_FILES = {
    "A_train": SPLIT_DIR / "08_setA_train_patients.csv",
    "A_validation": SPLIT_DIR / "08_setA_validation_patients.csv",
    "A_internal_test": SPLIT_DIR / "08_setA_internal_test_patients.csv",
    "B_external_test": SPLIT_DIR / "08_setB_external_test_patients.csv",
}

print("=" * 82)
print("PHASE 9 - LEAKAGE-SAFE PREPROCESSING FOR MODEL A")
print("=" * 82)

# ----------------------------------------------------------------------
# Load raw hourly sets and patient IDs
# ----------------------------------------------------------------------
A = pd.read_pickle(FILES["A"], compression="gzip")
B = pd.read_pickle(FILES["B"], compression="gzip")

split_patients = {}
for name, path in SPLIT_FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)
    split_patients[name] = pd.read_csv(path)

def subset_by_patients(df, patient_df):
    ids = set(patient_df["patient_id"])
    out = df[df["patient_id"].isin(ids)].copy()
    out = out.sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)
    return out

partitions = {
    "A_train": subset_by_patients(A, split_patients["A_train"]),
    "A_validation": subset_by_patients(A, split_patients["A_validation"]),
    "A_internal_test": subset_by_patients(A, split_patients["A_internal_test"]),
    "B_external_test": subset_by_patients(B, split_patients["B_external_test"]),
}

# ----------------------------------------------------------------------
# Preprocessing helpers
# ----------------------------------------------------------------------
def add_missing_indicators(df):
    out = df.copy()
    for var in MISSING_INDICATOR_VARS:
        out[f"{var}_missing"] = out[var].isna().astype("int8")
    return out

def past_only_forward_fill(df):
    out = df.copy()

    # Ensure temporal order before forward filling
    out = out.sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)

    # Forward-fill uses only previously observed values from the SAME patient.
    # limit=6 prevents very old measurements from being carried indefinitely.
    out[BEDSIDE_VARS] = (
        out.groupby("patient_id", sort=False)[BEDSIDE_VARS]
        .ffill(limit=FORWARD_FILL_LIMIT)
    )

    return out

# ----------------------------------------------------------------------
# Step 1: add missingness indicators BEFORE any filling
# Step 2: past-only forward fill within each patient
# ----------------------------------------------------------------------
processed = {}

for name, df in partitions.items():
    temp = add_missing_indicators(df)
    temp = past_only_forward_fill(temp)
    processed[name] = temp

# ----------------------------------------------------------------------
# Learn median imputation values from A_train ONLY
# ----------------------------------------------------------------------
train = processed["A_train"]

training_medians = {}

for var in BASE_FEATURES:
    median_value = pd.to_numeric(train[var], errors="coerce").median()

    if pd.isna(median_value):
        raise ValueError(f"Training median for {var} is NaN")

    training_medians[var] = float(median_value)

# ----------------------------------------------------------------------
# Apply TRAINING medians to every partition
# ----------------------------------------------------------------------
for name, df in processed.items():
    for var, median_value in training_medians.items():
        df[var] = pd.to_numeric(df[var], errors="coerce").fillna(median_value)

    processed[name] = df

# ----------------------------------------------------------------------
# Final model columns
# ----------------------------------------------------------------------
INDICATOR_FEATURES = [f"{v}_missing" for v in MISSING_INDICATOR_VARS]
MODEL_FEATURES = BASE_FEATURES + INDICATOR_FEATURES

KEEP_COLUMNS = (
    ["patient_id", "source_set"]
    + MODEL_FEATURES
    + ["SepsisLabel"]
)

# ----------------------------------------------------------------------
# Save model-ready partitions and summaries
# ----------------------------------------------------------------------
summary_rows = []

for name, df in processed.items():
    final_df = df[KEEP_COLUMNS].copy()

    # Integrity checks
    remaining_missing = int(final_df[MODEL_FEATURES].isna().sum().sum())

    if remaining_missing != 0:
        raise ValueError(
            f"{name} still contains {remaining_missing} missing feature values"
        )

    if not final_df["SepsisLabel"].isin([0, 1]).all():
        raise ValueError(f"{name} contains invalid SepsisLabel values")

    output_path = OUTPUT_DIR / f"09_{name}_modelA.pkl.gz"
    final_df.to_pickle(output_path, compression="gzip")

    summary_rows.append({
        "partition": name,
        "patients": int(final_df["patient_id"].nunique()),
        "rows": int(len(final_df)),
        "positive_rows": int((final_df["SepsisLabel"] == 1).sum()),
        "positive_row_percent":
            float((final_df["SepsisLabel"] == 1).mean() * 100),
        "remaining_missing_feature_cells": remaining_missing,
        "output_file": str(output_path),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(
    OUTPUT_DIR / "09_preprocessing_summary.csv",
    index=False
)

median_df = pd.DataFrame({
    "variable": list(training_medians.keys()),
    "A_train_median_used_for_all_partitions":
        list(training_medians.values()),
})
median_df.to_csv(
    OUTPUT_DIR / "09_training_medians.csv",
    index=False
)

feature_df = pd.DataFrame({
    "feature": MODEL_FEATURES,
    "feature_type": (
        ["bedside"] * len(BEDSIDE_VARS)
        + ["static"] * len(STATIC_VARS)
        + ["time"] * len(TIME_VARS)
        + ["missingness_indicator"] * len(INDICATOR_FEATURES)
    )
})
feature_df.to_csv(
    OUTPUT_DIR / "09_modelA_final_features.csv",
    index=False
)

metadata = {
    "model": "Model A - nursing-observable bedside model",
    "base_features": BASE_FEATURES,
    "missingness_indicators": INDICATOR_FEATURES,
    "forward_fill_variables": BEDSIDE_VARS,
    "forward_fill_limit_hours": FORWARD_FILL_LIMIT,
    "remaining_missing_strategy": "Median imputation learned from A_train only",
    "outlier_strategy_primary_analysis":
        "Retain observed values; no clipping or deletion in primary analysis",
    "scaling":
        "Not performed in Phase 9. Scaling, where required, must be fit on A_train only during modeling.",
    "external_test_policy":
        "Hospital B never used to learn preprocessing parameters",
    "random_split_seed": 42,
}

with open(
    OUTPUT_DIR / "09_preprocessing_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

# ----------------------------------------------------------------------
# Print results
# ----------------------------------------------------------------------
print("\nTraining-only medians:")
print(median_df.to_string(index=False))

print("\nFinal Model A features:")
for feature in MODEL_FEATURES:
    print(f"  - {feature}")

print("\nPreprocessing summary:")
print(summary_df.to_string(index=False))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Missingness indicators were created BEFORE imputation.")
print("2. Forward filling was within the same patient and only toward the future.")
print(f"3. Forward filling was limited to {FORWARD_FILL_LIMIT} hours.")
print("4. Remaining missing values were filled using A_train medians ONLY.")
print("5. No scaling was fitted yet.")
print("6. No outlier was clipped or deleted.")
print("7. Hospital B did not contribute to any learned preprocessing value.")
