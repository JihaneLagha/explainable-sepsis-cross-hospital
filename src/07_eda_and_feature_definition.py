from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = BASE_DIR / "interim"
OUTPUT_DIR = BASE_DIR / "eda_output"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = {
    "A": INTERIM_DIR / "setA_hourly_raw.pkl.gz",
    "B": INTERIM_DIR / "setB_hourly_raw.pkl.gz",
}

PRIMARY_BEDSIDE = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
CONTEXT_CANDIDATES = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
STATIC_CANDIDATES = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]

all_feature_summaries = []
all_static_checks = []
all_first_positive = []
all_set_summaries = []

for set_name, file_path in FILES.items():
    print("\n" + "=" * 78)
    print(f"PHASE 7 - EDA AND FEATURE DEFINITION - SET {set_name}")
    print("=" * 78)

    if not file_path.exists():
        raise FileNotFoundError(f"Missing interim file: {file_path}")

    df = pd.read_pickle(file_path, compression="gzip")

    print(f"Rows loaded: {len(df):,}")
    print(f"Patients loaded: {df['patient_id'].nunique():,}")

    # --------------------------------------------------------
    # Patient-level outcome (descriptive only; never a feature)
    # --------------------------------------------------------
    patient_outcome = (
        df.groupby("patient_id")["SepsisLabel"]
        .max()
        .rename("eventual_sepsis")
    )

    septic_patients = int((patient_outcome == 1).sum())
    non_septic_patients = int((patient_outcome == 0).sum())

    # --------------------------------------------------------
    # Candidate feature completeness
    # --------------------------------------------------------
    candidate_features = PRIMARY_BEDSIDE + CONTEXT_CANDIDATES
    feature_rows = []

    for var in candidate_features:
        if var not in df.columns:
            continue

        overall_missing = float(df[var].isna().mean() * 100)

        # Map patient-level eventual outcome back to hourly rows for descriptive EDA only
        tmp = df[["patient_id", var]].copy()
        tmp = tmp.join(patient_outcome, on="patient_id")

        missing_nonseptic = float(
            tmp.loc[tmp["eventual_sepsis"] == 0, var].isna().mean() * 100
        )
        missing_septic = float(
            tmp.loc[tmp["eventual_sepsis"] == 1, var].isna().mean() * 100
        )

        feature_rows.append({
            "set": set_name,
            "variable": var,
            "overall_missing_percent": overall_missing,
            "missing_percent_nonseptic_rows": missing_nonseptic,
            "missing_percent_septic_rows": missing_septic,
            "missingness_difference_septic_minus_nonseptic_pp":
                missing_septic - missing_nonseptic,
        })

    feature_summary = pd.DataFrame(feature_rows)
    feature_summary.to_csv(
        OUTPUT_DIR / f"07_candidate_feature_missingness_set{set_name}.csv",
        index=False
    )
    all_feature_summaries.append(feature_summary)

    print("\nCandidate feature missingness:")
    print(
        feature_summary[
            [
                "variable",
                "overall_missing_percent",
                "missing_percent_nonseptic_rows",
                "missing_percent_septic_rows",
            ]
        ].to_string(
            index=False,
            formatters={
                "overall_missing_percent": "{:.2f}".format,
                "missing_percent_nonseptic_rows": "{:.2f}".format,
                "missing_percent_septic_rows": "{:.2f}".format,
            }
        )
    )

    # --------------------------------------------------------
    # Static-variable consistency within each patient
    # --------------------------------------------------------
    static_rows = []
    for var in STATIC_CANDIDATES:
        if var not in df.columns:
            continue

        nunique = df.groupby("patient_id")[var].nunique(dropna=True)
        patients_with_multiple_values = int((nunique > 1).sum())
        patients_with_no_value = int((nunique == 0).sum())

        static_rows.append({
            "set": set_name,
            "variable": var,
            "patients": int(nunique.size),
            "patients_with_multiple_nonmissing_values":
                patients_with_multiple_values,
            "patients_with_no_nonmissing_value":
                patients_with_no_value,
            "stable_among_patients_with_values":
                patients_with_multiple_values == 0,
        })

    static_check = pd.DataFrame(static_rows)
    static_check.to_csv(
        OUTPUT_DIR / f"07_static_variable_consistency_set{set_name}.csv",
        index=False
    )
    all_static_checks.append(static_check)

    print("\nStatic/context variable consistency:")
    print(static_check.to_string(index=False))

    # --------------------------------------------------------
    # First positive label hour among septic patients
    # --------------------------------------------------------
    positive = df.loc[df["SepsisLabel"] == 1, ["patient_id", "ICULOS"]].copy()

    if not positive.empty:
        first_positive = (
            positive.groupby("patient_id")["ICULOS"]
            .min()
            .rename("first_positive_ICULOS")
            .reset_index()
        )
        first_positive.insert(0, "set", set_name)
        first_positive.to_csv(
            OUTPUT_DIR / f"07_first_positive_hour_set{set_name}.csv",
            index=False
        )
        all_first_positive.append(first_positive)

        print("\nFirst positive SepsisLabel hour among septic patients:")
        print(first_positive["first_positive_ICULOS"].describe().to_string())

        fig = plt.figure(figsize=(8, 5))
        plt.hist(
            first_positive["first_positive_ICULOS"].dropna(),
            bins=30
        )
        plt.xlabel("ICULOS at first positive SepsisLabel")
        plt.ylabel("Number of septic patients")
        plt.title(f"Set {set_name}: First Positive SepsisLabel Hour")
        plt.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"07_first_positive_hour_distribution_set{set_name}.png",
            dpi=180
        )
        plt.close(fig)

    # --------------------------------------------------------
    # Descriptive distributions for bedside variables
    # --------------------------------------------------------
    bedside_desc_rows = []
    for var in PRIMARY_BEDSIDE:
        if var not in df.columns:
            continue

        for outcome_value, outcome_name in [(0, "nonseptic_patient"), (1, "septic_patient")]:
            ids = patient_outcome[patient_outcome == outcome_value].index
            s = pd.to_numeric(
                df.loc[df["patient_id"].isin(ids), var],
                errors="coerce"
            ).dropna()

            bedside_desc_rows.append({
                "set": set_name,
                "variable": var,
                "patient_group": outcome_name,
                "observations": int(len(s)),
                "mean": float(s.mean()) if len(s) else np.nan,
                "std": float(s.std()) if len(s) else np.nan,
                "median": float(s.median()) if len(s) else np.nan,
                "p25": float(s.quantile(0.25)) if len(s) else np.nan,
                "p75": float(s.quantile(0.75)) if len(s) else np.nan,
            })

    bedside_desc = pd.DataFrame(bedside_desc_rows)
    bedside_desc.to_csv(
        OUTPUT_DIR / f"07_bedside_descriptives_by_patient_outcome_set{set_name}.csv",
        index=False
    )

    set_summary = {
        "set": set_name,
        "patients": int(patient_outcome.size),
        "septic_patients": septic_patients,
        "non_septic_patients": non_septic_patients,
        "septic_patient_percent":
            septic_patients / patient_outcome.size * 100,
        "hourly_rows": int(len(df)),
        "positive_hourly_rows": int((df["SepsisLabel"] == 1).sum()),
        "positive_hourly_percent":
            float((df["SepsisLabel"] == 1).mean() * 100),
    }
    all_set_summaries.append(set_summary)

# ------------------------------------------------------------
# Cross-hospital outputs
# ------------------------------------------------------------
feature_all = pd.concat(all_feature_summaries, ignore_index=True)
feature_all.to_csv(
    OUTPUT_DIR / "07_candidate_feature_missingness_A_vs_B.csv",
    index=False
)

static_all = pd.concat(all_static_checks, ignore_index=True)
static_all.to_csv(
    OUTPUT_DIR / "07_static_variable_consistency_A_vs_B.csv",
    index=False
)

set_summary_df = pd.DataFrame(all_set_summaries)
set_summary_df.to_csv(
    OUTPUT_DIR / "07_set_summary.csv",
    index=False
)

# Bedside missingness comparison plot
bedside_missing = feature_all[
    feature_all["variable"].isin(PRIMARY_BEDSIDE)
].pivot(
    index="variable",
    columns="set",
    values="overall_missing_percent"
).reindex(PRIMARY_BEDSIDE)

fig = plt.figure(figsize=(9, 5))
x = np.arange(len(bedside_missing.index))
width = 0.35

if "A" in bedside_missing.columns:
    plt.bar(
        x - width / 2,
        bedside_missing["A"].values,
        width,
        label="Set A"
    )

if "B" in bedside_missing.columns:
    plt.bar(
        x + width / 2,
        bedside_missing["B"].values,
        width,
        label="Set B"
    )

plt.xticks(x, bedside_missing.index)
plt.ylabel("Missing values (%)")
plt.xlabel("Bedside variable")
plt.title("Primary Bedside Variable Missingness by Hospital System")
plt.legend()
plt.tight_layout()
fig.savefig(
    OUTPUT_DIR / "07_primary_bedside_missingness_A_vs_B.png",
    dpi=180
)
plt.close(fig)

# Patient-level class balance plot
fig = plt.figure(figsize=(7, 5))
plt.bar(
    set_summary_df["set"],
    set_summary_df["septic_patient_percent"]
)
plt.ylabel("Septic patients (%)")
plt.xlabel("Hospital system")
plt.title("Patient-Level Sepsis Prevalence")
plt.tight_layout()
fig.savefig(
    OUTPUT_DIR / "07_patient_level_sepsis_prevalence.png",
    dpi=180
)
plt.close(fig)

print("\n" + "=" * 78)
print("PHASE 7 CROSS-HOSPITAL SUMMARY")
print("=" * 78)
print(set_summary_df.to_string(index=False))

print("\nOutputs saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("This phase is descriptive only.")
print("No variable was imputed, deleted, clipped, scaled, or transformed.")
print("Eventual patient sepsis status was used only for EDA summaries and will NOT be used as a predictive feature.")
