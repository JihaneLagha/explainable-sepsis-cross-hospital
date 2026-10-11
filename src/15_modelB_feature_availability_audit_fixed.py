from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = BASE_DIR / "interim"
SPLIT_DIR = BASE_DIR / "splits"
OUTPUT_DIR = BASE_DIR / "results" / "phase15_modelB_feature_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

A_FILE = INTERIM_DIR / "setA_hourly_raw.pkl.gz"
TRAIN_PATIENTS_FILE = SPLIT_DIR / "08_setA_train_patients.csv"

# Model A bedside variables
PRIMARY_BEDSIDE = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]

# Additional physiological variable for the expanded/full clinical model
ADDITIONAL_PHYSIO = ["DBP"]

LAB_VARS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT",
    "WBC", "Fibrinogen", "Platelets"
]

CONTEXT_VARS = ["Age", "Gender", "HospAdmTime", "ICULOS"]

EXCLUDED_A_PRIORI = {
    "EtCO2": "Completely unavailable in Hospital A development data",
    "Unit1": "High missingness and possible unit/workflow encoding",
    "Unit2": "High missingness and possible unit/workflow encoding",
}

CANDIDATE_VARS = (
    PRIMARY_BEDSIDE
    + ADDITIONAL_PHYSIO
    + LAB_VARS
    + CONTEXT_VARS
)

DYNAMIC_VARS = (
    PRIMARY_BEDSIDE
    + ADDITIONAL_PHYSIO
    + LAB_VARS
)

FORWARD_FILL_LIMIT = 6

print("=" * 92)
print("PHASE 15 - MODEL B FEATURE AVAILABILITY AUDIT (A_TRAIN ONLY)")
print("=" * 92)

A = pd.read_pickle(A_FILE, compression="gzip")
train_patients = pd.read_csv(TRAIN_PATIENTS_FILE)

train_ids = set(train_patients["patient_id"])
train = (
    A[A["patient_id"].isin(train_ids)]
    .sort_values(["patient_id", "ICULOS"])
    .reset_index(drop=True)
)

print(f"\nA_train patients: {train['patient_id'].nunique():,}")
print(f"A_train hourly rows: {len(train):,}")

missing_columns = [c for c in CANDIDATE_VARS if c not in train.columns]
if missing_columns:
    raise ValueError(f"Missing expected candidate variables: {missing_columns}")

rows = []

for var in CANDIDATE_VARS:
    s = train[var]
    missing_before = float(s.isna().mean() * 100)

    patient_any = (
        train.groupby("patient_id")[var]
        .apply(lambda x: x.notna().any())
    )
    patient_coverage = float(patient_any.mean() * 100)

    rows.append({
        "variable": var,
        "category": (
            "primary_bedside" if var in PRIMARY_BEDSIDE
            else "additional_physiology" if var in ADDITIONAL_PHYSIO
            else "laboratory" if var in LAB_VARS
            else "context"
        ),
        "missing_percent_before_ffill": missing_before,
        "patient_coverage_percent": patient_coverage,
        "patients_with_no_observation": int((~patient_any).sum()),
    })

availability = pd.DataFrame(rows)

# IMPORTANT FIX:
# Build a unique list of columns so ICULOS is not included twice.
audit_columns = ["patient_id"] + CANDIDATE_VARS
audit_columns = list(dict.fromkeys(audit_columns))

ffill = train[audit_columns].copy()

# Apply past-only 6-hour forward fill only to dynamic clinical variables.
ffill[DYNAMIC_VARS] = (
    ffill.groupby("patient_id", sort=False)[DYNAMIC_VARS]
    .ffill(limit=FORWARD_FILL_LIMIT)
)

after_rows = []
for var in CANDIDATE_VARS:
    after_rows.append({
        "variable": var,
        "missing_percent_after_6h_ffill":
            float(ffill[var].isna().mean() * 100)
    })

after = pd.DataFrame(after_rows)
availability = availability.merge(after, on="variable", how="left")

availability["less_than_1pct_observed_before_ffill"] = (
    availability["missing_percent_before_ffill"] > 99.0
)
availability["less_than_5pct_observed_before_ffill"] = (
    availability["missing_percent_before_ffill"] > 95.0
)
availability["less_than_10pct_observed_before_ffill"] = (
    availability["missing_percent_before_ffill"] > 90.0
)

availability = availability.sort_values(
    ["category", "missing_percent_before_ffill"],
    ascending=[True, True]
).reset_index(drop=True)

availability.to_csv(
    OUTPUT_DIR / "15_modelB_candidate_feature_availability_A_train.csv",
    index=False
)

excluded_df = pd.DataFrame([
    {"variable": var, "reason": reason}
    for var, reason in EXCLUDED_A_PRIORI.items()
])
excluded_df.to_csv(
    OUTPUT_DIR / "15_a_priori_excluded_features.csv",
    index=False
)

print("\nCandidate feature availability in A_train:")
print(
    availability[
        [
            "variable",
            "category",
            "missing_percent_before_ffill",
            "missing_percent_after_6h_ffill",
            "patient_coverage_percent",
            "less_than_1pct_observed_before_ffill",
        ]
    ].to_string(
        index=False,
        formatters={
            "missing_percent_before_ffill": "{:.2f}".format,
            "missing_percent_after_6h_ffill": "{:.2f}".format,
            "patient_coverage_percent": "{:.2f}".format,
        }
    )
)

print("\nFeatures with <1% observed values before forward fill:")
very_sparse = availability[
    availability["less_than_1pct_observed_before_ffill"]
]
if very_sparse.empty:
    print("  None")
else:
    print(
        very_sparse[
            [
                "variable",
                "missing_percent_before_ffill",
                "patient_coverage_percent"
            ]
        ].to_string(
            index=False,
            formatters={
                "missing_percent_before_ffill": "{:.2f}".format,
                "patient_coverage_percent": "{:.2f}".format,
            }
        )
    )

print("\nA-priori exclusions:")
print(excluded_df.to_string(index=False))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. This audit used A_train ONLY.")
print("2. A_validation, A_internal_test, and Hospital B were not used.")
print("3. No feature was removed by this script.")
print("4. No clinical value was changed in the saved source/interim data.")
print("5. The 6-hour forward fill here is descriptive only, to estimate usable coverage.")
