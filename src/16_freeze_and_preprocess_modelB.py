from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = BASE_DIR / "interim"
SPLIT_DIR = BASE_DIR / "splits"
AUDIT_DIR = BASE_DIR / "results" / "phase15_modelB_feature_audit"
OUTPUT_DIR = BASE_DIR / "model_data_modelB"
OUTPUT_DIR.mkdir(exist_ok=True)

A_FILE = INTERIM_DIR / "setA_hourly_raw.pkl.gz"
B_FILE = INTERIM_DIR / "setB_hourly_raw.pkl.gz"

SPLIT_FILES = {
    "A_train": SPLIT_DIR / "08_setA_train_patients.csv",
    "A_validation": SPLIT_DIR / "08_setA_validation_patients.csv",
    "A_internal_test": SPLIT_DIR / "08_setA_internal_test_patients.csv",
    "B_external_test": SPLIT_DIR / "08_setB_external_test_patients.csv",
}

AUDIT_FILE = AUDIT_DIR / "15_modelB_candidate_feature_availability_A_train.csv"

PRIMARY_BEDSIDE = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
ADDITIONAL_PHYSIO = ["DBP"]
CONTEXT_VARS = ["Age", "Gender", "HospAdmTime", "ICULOS"]

LAB_VARS_ALL = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT",
    "WBC", "Fibrinogen", "Platelets"
]

# Frozen BEFORE Model B fitting:
# Exclude laboratory variables observed in <1% of A_train hourly rows.
MAX_MISSING_PERCENT_FOR_LAB = 99.0
FORWARD_FILL_LIMIT = 6

print("=" * 94)
print("PHASE 16 - FREEZE AND PREPROCESS FULL CLINICAL MODEL B")
print("=" * 94)

if not AUDIT_FILE.exists():
    raise FileNotFoundError(AUDIT_FILE)

audit = pd.read_csv(AUDIT_FILE)

lab_audit = audit[audit["variable"].isin(LAB_VARS_ALL)].copy()

SELECTED_LABS = (
    lab_audit.loc[
        lab_audit["missing_percent_before_ffill"] <= MAX_MISSING_PERCENT_FOR_LAB,
        "variable"
    ]
    .tolist()
)

EXCLUDED_SPARSE_LABS = (
    lab_audit.loc[
        lab_audit["missing_percent_before_ffill"] > MAX_MISSING_PERCENT_FOR_LAB,
        "variable"
    ]
    .tolist()
)

# Keep original LAB_VARS_ALL order.
SELECTED_LABS = [v for v in LAB_VARS_ALL if v in SELECTED_LABS]
EXCLUDED_SPARSE_LABS = [v for v in LAB_VARS_ALL if v in EXCLUDED_SPARSE_LABS]

BASE_FEATURES = (
    PRIMARY_BEDSIDE
    + ADDITIONAL_PHYSIO
    + SELECTED_LABS
    + CONTEXT_VARS
)

DYNAMIC_FEATURES = (
    PRIMARY_BEDSIDE
    + ADDITIONAL_PHYSIO
    + SELECTED_LABS
)

MISSING_INDICATOR_FEATURES = [
    f"{v}_missing" for v in DYNAMIC_FEATURES
]

MODEL_FEATURES = BASE_FEATURES + MISSING_INDICATOR_FEATURES

print("\nFrozen Model B selected laboratory variables:")
for var in SELECTED_LABS:
    print(f"  - {var}")

print("\nExcluded laboratory variables (<1% observed A_train hours):")
for var in EXCLUDED_SPARSE_LABS:
    print(f"  - {var}")

# ----------------------------------------------------------------------
# Load source data and patient partitions
# ----------------------------------------------------------------------
A = pd.read_pickle(A_FILE, compression="gzip")
B = pd.read_pickle(B_FILE, compression="gzip")

split_patients = {}
for name, path in SPLIT_FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)
    split_patients[name] = pd.read_csv(path)

def subset_by_patients(df, patient_df):
    ids = set(patient_df["patient_id"])
    out = df[df["patient_id"].isin(ids)].copy()
    return out.sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)

raw_partitions = {
    "A_train": subset_by_patients(A, split_patients["A_train"]),
    "A_validation": subset_by_patients(A, split_patients["A_validation"]),
    "A_internal_test": subset_by_patients(A, split_patients["A_internal_test"]),
    "B_external_test": subset_by_patients(B, split_patients["B_external_test"]),
}

for name, df in raw_partitions.items():
    missing_cols = [c for c in BASE_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name} missing columns: {missing_cols}")

# ----------------------------------------------------------------------
# Leakage-safe preprocessing
# ----------------------------------------------------------------------
def preprocess_before_median(df):
    out = df.copy()
    out = out.sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)

    # Missingness indicator records whether the ORIGINAL hourly value was absent.
    for var in DYNAMIC_FEATURES:
        out[f"{var}_missing"] = out[var].isna().astype("int8")

    # Past-only forward fill within patient, limited to 6 hours.
    out[DYNAMIC_FEATURES] = (
        out.groupby("patient_id", sort=False)[DYNAMIC_FEATURES]
        .ffill(limit=FORWARD_FILL_LIMIT)
    )

    return out

processed = {
    name: preprocess_before_median(df)
    for name, df in raw_partitions.items()
}

# Learn all remaining-value medians from A_train only.
train = processed["A_train"]

training_medians = {}
for var in BASE_FEATURES:
    med = pd.to_numeric(train[var], errors="coerce").median()
    if pd.isna(med):
        raise ValueError(f"A_train median is NaN for {var}")
    training_medians[var] = float(med)

# Apply identical training-derived medians everywhere.
for name, df in processed.items():
    for var, med in training_medians.items():
        df[var] = pd.to_numeric(df[var], errors="coerce").fillna(med)
    processed[name] = df

KEEP_COLUMNS = (
    ["patient_id", "source_set"]
    + MODEL_FEATURES
    + ["SepsisLabel"]
)

summary_rows = []

for name, df in processed.items():
    final = df[KEEP_COLUMNS].copy()

    remaining_missing = int(
        final[MODEL_FEATURES].isna().sum().sum()
    )
    if remaining_missing != 0:
        raise ValueError(
            f"{name}: {remaining_missing} missing model feature cells remain"
        )

    path = OUTPUT_DIR / f"16_{name}_modelB.pkl.gz"
    final.to_pickle(path, compression="gzip")

    summary_rows.append({
        "partition": name,
        "patients": int(final["patient_id"].nunique()),
        "rows": int(len(final)),
        "positive_rows": int(final["SepsisLabel"].sum()),
        "positive_row_percent":
            float(final["SepsisLabel"].mean() * 100),
        "base_feature_count": len(BASE_FEATURES),
        "missing_indicator_count": len(MISSING_INDICATOR_FEATURES),
        "total_model_feature_count": len(MODEL_FEATURES),
        "remaining_missing_feature_cells": remaining_missing,
        "output_file": str(path),
    })

summary = pd.DataFrame(summary_rows)
summary.to_csv(
    OUTPUT_DIR / "16_modelB_preprocessing_summary.csv",
    index=False
)

feature_rows = []

for var in PRIMARY_BEDSIDE:
    feature_rows.append({
        "feature": var,
        "group": "bedside",
        "decision": "include"
    })

for var in ADDITIONAL_PHYSIO:
    feature_rows.append({
        "feature": var,
        "group": "additional_physiology",
        "decision": "include"
    })

for var in LAB_VARS_ALL:
    feature_rows.append({
        "feature": var,
        "group": "laboratory",
        "decision": (
            "include"
            if var in SELECTED_LABS
            else "exclude_<1pct_observed_A_train"
        )
    })

for var in CONTEXT_VARS:
    feature_rows.append({
        "feature": var,
        "group": "context",
        "decision": "include"
    })

for var in ["EtCO2", "Unit1", "Unit2"]:
    feature_rows.append({
        "feature": var,
        "group": "a_priori_exclusion",
        "decision": "exclude"
    })

pd.DataFrame(feature_rows).to_csv(
    OUTPUT_DIR / "16_modelB_feature_definition.csv",
    index=False
)

pd.DataFrame({
    "variable": list(training_medians.keys()),
    "A_train_median_used_for_all_partitions":
        list(training_medians.values()),
}).to_csv(
    OUTPUT_DIR / "16_modelB_training_medians.csv",
    index=False
)

pd.DataFrame({
    "feature": MODEL_FEATURES
}).to_csv(
    OUTPUT_DIR / "16_modelB_final_model_features.csv",
    index=False
)

metadata = {
    "model": "Model B - full clinical model",
    "lab_selection_rule":
        "Retain laboratory variables with <=99% missingness in A_train hourly records (>=1% observed).",
    "lab_selection_dataset": "A_train only",
    "selected_labs": SELECTED_LABS,
    "excluded_sparse_labs": EXCLUDED_SPARSE_LABS,
    "bedside_features": PRIMARY_BEDSIDE,
    "additional_physiology": ADDITIONAL_PHYSIO,
    "context_features": CONTEXT_VARS,
    "a_priori_exclusions": ["EtCO2", "Unit1", "Unit2"],
    "dynamic_features_forward_filled": DYNAMIC_FEATURES,
    "forward_fill_limit_hours": FORWARD_FILL_LIMIT,
    "missingness_indicators_created_before_imputation": True,
    "remaining_missing_strategy":
        "Median imputation using A_train medians only",
    "outlier_strategy":
        "No clipping or deletion in primary analysis",
    "A_validation_used_for_feature_selection": False,
    "A_internal_test_used_for_feature_selection": False,
    "B_external_test_used_for_feature_selection": False,
}

with open(
    OUTPUT_DIR / "16_modelB_preprocessing_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\nModel B feature counts:")
print(f"  Base features: {len(BASE_FEATURES)}")
print(f"  Missingness indicators: {len(MISSING_INDICATOR_FEATURES)}")
print(f"  Total model features: {len(MODEL_FEATURES)}")

print("\nPreprocessing summary:")
print(summary.to_string(index=False))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Laboratory feature selection used A_train only.")
print("2. Missingness indicators were created before filling.")
print("3. Forward filling was past-only, within patient, and limited to 6 hours.")
print("4. Remaining missing values used A_train medians only.")
print("5. No model has been trained in this phase.")
print("6. A_validation, A_internal_test, and B_external_test were not used to select features.")
