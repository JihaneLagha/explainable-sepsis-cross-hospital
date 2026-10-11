from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
SETS = {
    "A": BASE_DIR / "training_setA",
    "B": BASE_DIR / "training_setB",
}
OUTPUT_DIR = BASE_DIR / "audit_output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Broad screening ranges only.
# Values outside these ranges are FLAGGED for review, not deleted.
SCREENING_RANGES = {
    "HR": (20, 250),
    "O2Sat": (50, 100),
    "Temp": (25, 45),
    "SBP": (40, 300),
    "MAP": (20, 200),
    "DBP": (20, 180),
    "Resp": (2, 80),
    "EtCO2": (5, 100),
    "pH": (6.5, 8.0),
    "PaCO2": (10, 150),
    "SaO2": (20, 100),
    "Glucose": (10, 1000),
    "Lactate": (0, 30),
    "Creatinine": (0, 25),
    "WBC": (0, 200),
    "Platelets": (0, 1500),
}

def load_set(folder):
    frames = []
    for i, fp in enumerate(sorted(folder.glob("*.psv")), start=1):
        if i == 1 or i % 2000 == 0:
            print(f"  Reading {i:,} files...")
        df = pd.read_csv(fp, sep="|")
        df["PatientFile"] = fp.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

all_summaries = []
all_flags = []

for set_name, folder in SETS.items():
    print("\n" + "=" * 70)
    print(f"SET {set_name}: MISSINGNESS AND CLINICAL CONSISTENCY")
    print("=" * 70)

    df = load_set(folder)
    n_rows = len(df)

    # Missingness
    feature_cols = [c for c in df.columns if c not in ["PatientFile"]]
    missing = pd.DataFrame({
        "set": set_name,
        "variable": feature_cols,
        "missing_count": [int(df[c].isna().sum()) for c in feature_cols],
        "missing_percent": [float(df[c].isna().mean() * 100) for c in feature_cols],
        "non_missing_count": [int(df[c].notna().sum()) for c in feature_cols],
    })
    missing.to_csv(OUTPUT_DIR / f"02_missingness_detailed_set{set_name}.csv", index=False)

    # Numeric summaries
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    desc = df[numeric_cols].describe(
        percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    ).T.reset_index().rename(columns={"index": "variable"})
    desc.insert(0, "set", set_name)
    desc.to_csv(OUTPUT_DIR / f"02_numeric_summary_set{set_name}.csv", index=False)

    # Broad plausibility flags
    flag_rows = []
    for var, (low, high) in SCREENING_RANGES.items():
        if var not in df.columns:
            continue

        s = pd.to_numeric(df[var], errors="coerce")
        non_missing = s.notna().sum()
        below = int((s < low).sum())
        above = int((s > high).sum())
        flagged = below + above

        flag_rows.append({
            "set": set_name,
            "variable": var,
            "screen_low": low,
            "screen_high": high,
            "non_missing_values": int(non_missing),
            "below_range": below,
            "above_range": above,
            "flagged_total": flagged,
            "flagged_percent_of_non_missing":
                (flagged / non_missing * 100) if non_missing else np.nan
        })

    flags = pd.DataFrame(flag_rows)
    flags.to_csv(OUTPUT_DIR / f"02_plausibility_flags_set{set_name}.csv", index=False)
    all_flags.append(flags)

    # Patient stay length summary
    patient_lengths = df.groupby("PatientFile").size()
    stay_summary = {
        "set": set_name,
        "patients": int(patient_lengths.size),
        "min_hours": int(patient_lengths.min()),
        "median_hours": float(patient_lengths.median()),
        "mean_hours": float(patient_lengths.mean()),
        "max_hours": int(patient_lengths.max()),
    }

    # Row-level label imbalance
    labels = pd.to_numeric(df["SepsisLabel"], errors="coerce")
    positive_rows = int((labels == 1).sum())
    negative_rows = int((labels == 0).sum())

    # Patient-level class counts
    patient_sepsis = df.groupby("PatientFile")["SepsisLabel"].max()
    septic_patients = int((patient_sepsis == 1).sum())
    non_septic_patients = int((patient_sepsis == 0).sum())

    overall = {
        **stay_summary,
        "total_hourly_rows": n_rows,
        "positive_label_rows": positive_rows,
        "negative_label_rows": negative_rows,
        "positive_row_percent": positive_rows / n_rows * 100,
        "septic_patients": septic_patients,
        "non_septic_patients": non_septic_patients,
        "septic_patient_percent":
            septic_patients / len(patient_sepsis) * 100
    }
    all_summaries.append(overall)

    print("\nTop 15 variables by missingness:")
    print(
        missing.sort_values("missing_percent", ascending=False)
        .head(15)[["variable", "missing_percent"]]
        .to_string(index=False, formatters={"missing_percent": "{:.2f}".format})
    )

    print("\nBroad plausibility screening flags:")
    if flags.empty:
        print("No screened variables found.")
    else:
        print(
            flags[["variable", "flagged_total", "flagged_percent_of_non_missing"]]
            .to_string(
                index=False,
                formatters={"flagged_percent_of_non_missing": "{:.4f}".format}
            )
        )

summary_df = pd.DataFrame(all_summaries)
summary_df.to_csv(OUTPUT_DIR / "02_set_level_summary.csv", index=False)

flags_combined = pd.concat(all_flags, ignore_index=True)
flags_combined.to_csv(OUTPUT_DIR / "02_plausibility_flags_A_vs_B.csv", index=False)

print("\n" + "=" * 70)
print("SET-LEVEL SUMMARY")
print("=" * 70)
print(summary_df.to_string(index=False))

print("\nFiles created in:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("This script is read-only. No source .psv file is modified.")
print("The plausibility ranges are screening thresholds only; flagged values are NOT removed.")
