from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = BASE_DIR / "interim"
OUTPUT_DIR = BASE_DIR / "splits"
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 42

# Frozen primary bedside model definition after Phases 1-7
PRIMARY_FEATURES = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "Resp",
    "Age",
    "Gender",
    "ICULOS",
]

FEATURE_DECISIONS = [
    ("HR", "include_primary", "Bedside vital sign; high coverage in both hospitals"),
    ("O2Sat", "include_primary", "Bedside vital sign; high coverage in both hospitals"),
    ("Temp", "include_primary", "Clinically relevant; measured intermittently but available for nearly all patients"),
    ("SBP", "include_primary", "Bedside vital sign; similar coverage across hospitals"),
    ("MAP", "include_primary", "Bedside vital sign; good patient coverage across hospitals"),
    ("Resp", "include_primary", "Bedside vital sign; retained despite higher missingness in Set B"),
    ("Age", "include_primary", "Complete and static within patient in both hospitals"),
    ("Gender", "include_primary", "Complete and static within patient in both hospitals"),
    ("ICULOS", "include_primary", "Current ICU hour; complete and available at prediction time"),
    ("DBP", "exclude_primary_sensitivity_only", "Large hospital-specific missingness difference (Set A vs Set B)"),
    ("EtCO2", "exclude_primary", "Completely missing in Set A and mostly missing in Set B"),
    ("Unit1", "exclude_primary_sensitivity_only", "High and hospital-dependent missingness; may encode site/workflow"),
    ("Unit2", "exclude_primary_sensitivity_only", "High and hospital-dependent missingness; may encode site/workflow"),
    ("HospAdmTime", "exclude_primary_context_model", "Administrative/context variable rather than bedside observation"),
]

feature_def = pd.DataFrame(
    FEATURE_DECISIONS,
    columns=["variable", "decision", "reason"]
)
feature_def.to_csv(
    OUTPUT_DIR / "08_modelA_feature_definition.csv",
    index=False
)

print("=" * 78)
print("PHASE 8 - FREEZE MODEL A FEATURES AND CREATE PATIENT-LEVEL SPLITS")
print("=" * 78)

setA_path = INTERIM_DIR / "setA_hourly_raw.pkl.gz"
setB_path = INTERIM_DIR / "setB_hourly_raw.pkl.gz"

if not setA_path.exists():
    raise FileNotFoundError(setA_path)
if not setB_path.exists():
    raise FileNotFoundError(setB_path)

A = pd.read_pickle(setA_path, compression="gzip")
B = pd.read_pickle(setB_path, compression="gzip")

# Confirm frozen features exist.
missing_features_A = [c for c in PRIMARY_FEATURES if c not in A.columns]
missing_features_B = [c for c in PRIMARY_FEATURES if c not in B.columns]

if missing_features_A or missing_features_B:
    raise ValueError(
        f"Missing frozen features. Set A: {missing_features_A}; Set B: {missing_features_B}"
    )

# Patient-level outcome for stratification only.
# It is NOT a model input.
A_patient = (
    A.groupby("patient_id")["SepsisLabel"]
    .max()
    .astype(int)
    .rename("eventual_sepsis")
    .reset_index()
)

B_patient = (
    B.groupby("patient_id")["SepsisLabel"]
    .max()
    .astype(int)
    .rename("eventual_sepsis")
    .reset_index()
)

# 70% train, 15% validation, 15% internal test, all at PATIENT level.
train_patients, temp_patients = train_test_split(
    A_patient,
    test_size=0.30,
    random_state=SEED,
    stratify=A_patient["eventual_sepsis"],
)

val_patients, internal_test_patients = train_test_split(
    temp_patients,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_patients["eventual_sepsis"],
)

train_patients = train_patients.sort_values("patient_id").reset_index(drop=True)
val_patients = val_patients.sort_values("patient_id").reset_index(drop=True)
internal_test_patients = internal_test_patients.sort_values("patient_id").reset_index(drop=True)
external_test_patients = B_patient.sort_values("patient_id").reset_index(drop=True)

train_patients.to_csv(OUTPUT_DIR / "08_setA_train_patients.csv", index=False)
val_patients.to_csv(OUTPUT_DIR / "08_setA_validation_patients.csv", index=False)
internal_test_patients.to_csv(OUTPUT_DIR / "08_setA_internal_test_patients.csv", index=False)
external_test_patients.to_csv(OUTPUT_DIR / "08_setB_external_test_patients.csv", index=False)

# Leakage checks: no patient can appear in more than one Set A partition.
train_ids = set(train_patients["patient_id"])
val_ids = set(val_patients["patient_id"])
test_ids = set(internal_test_patients["patient_id"])
external_ids = set(external_test_patients["patient_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)
assert train_ids.isdisjoint(external_ids)
assert val_ids.isdisjoint(external_ids)
assert test_ids.isdisjoint(external_ids)

def split_summary(name, patient_df, hourly_df):
    ids = set(patient_df["patient_id"])
    subset = hourly_df[hourly_df["patient_id"].isin(ids)]

    n_patients = len(patient_df)
    septic = int(patient_df["eventual_sepsis"].sum())
    non_septic = n_patients - septic

    return {
        "partition": name,
        "patients": n_patients,
        "septic_patients": septic,
        "non_septic_patients": non_septic,
        "septic_patient_percent": septic / n_patients * 100,
        "hourly_rows": len(subset),
        "positive_hourly_rows": int((subset["SepsisLabel"] == 1).sum()),
        "positive_hourly_percent": float((subset["SepsisLabel"] == 1).mean() * 100),
    }

summary = pd.DataFrame([
    split_summary("A_train", train_patients, A),
    split_summary("A_validation", val_patients, A),
    split_summary("A_internal_test", internal_test_patients, A),
    split_summary("B_external_test", external_test_patients, B),
])

summary.to_csv(OUTPUT_DIR / "08_split_summary.csv", index=False)

print("\nFrozen primary Model A features:")
for feature in PRIMARY_FEATURES:
    print(f"  - {feature}")

print("\nPatient-level split summary:")
print(summary.to_string(index=False))

print("\nLeakage checks:")
print("  Train vs validation overlap: 0")
print("  Train vs internal test overlap: 0")
print("  Validation vs internal test overlap: 0")
print("  Set A vs Set B patient overlap: 0")

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("No clinical value was imputed, scaled, clipped, or deleted.")
print("The split is at patient level, not row level.")
print("Set B remains completely untouched as the external test cohort.")
print(f"Random seed: {SEED}")
