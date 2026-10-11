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

BEDSIDE_VARS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"
]

# Broad review thresholds only.
# Nothing outside these ranges is automatically deleted.
REVIEW_RANGES = {
    "HR": (20, 250),
    "O2Sat": (50, 100),
    "Temp": (25, 45),
    "SBP": (40, 300),
    "MAP": (20, 200),
    "DBP": (20, 180),
    "Resp": (2, 80),
    "EtCO2": (5, 100),
}

def load_patient_files(folder):
    for fp in sorted(folder.glob("*.psv")):
        df = pd.read_csv(fp, sep="|")
        df["PatientFile"] = fp.name
        yield fp.name, df

all_set_summaries = []
all_coverage = []
all_extremes = []

for set_name, folder in SETS.items():
    print("\n" + "=" * 78)
    print(f"BEDSide VARIABLE AUDIT - SET {set_name}")
    print("=" * 78)

    total_rows = 0
    total_patients = 0

    non_missing_counts = {v: 0 for v in BEDSIDE_VARS}
    patient_has_value = {v: 0 for v in BEDSIDE_VARS}
    patient_all_missing = {v: 0 for v in BEDSIDE_VARS}
    patient_measurement_fractions = {v: [] for v in BEDSIDE_VARS}
    extreme_rows = []

    for i, (patient_file, df) in enumerate(load_patient_files(folder), start=1):
        if i == 1 or i % 2000 == 0:
            print(f"  Processed {i:,} patient files")

        total_patients += 1
        total_rows += len(df)

        for var in BEDSIDE_VARS:
            if var not in df.columns:
                patient_all_missing[var] += 1
                patient_measurement_fractions[var].append(0.0)
                continue

            s = pd.to_numeric(df[var], errors="coerce")
            n_non_missing = int(s.notna().sum())
            non_missing_counts[var] += n_non_missing

            if n_non_missing > 0:
                patient_has_value[var] += 1
            else:
                patient_all_missing[var] += 1

            patient_measurement_fractions[var].append(
                n_non_missing / len(df) if len(df) else np.nan
            )

            low, high = REVIEW_RANGES[var]
            bad_mask = s.notna() & ((s < low) | (s > high))

            if bad_mask.any():
                for idx in df.index[bad_mask]:
                    extreme_rows.append({
                        "set": set_name,
                        "patient_file": patient_file,
                        "row_number_1_based": int(idx + 1),
                        "ICULOS": df.loc[idx, "ICULOS"] if "ICULOS" in df.columns else np.nan,
                        "variable": var,
                        "value": df.loc[idx, var],
                        "review_low": low,
                        "review_high": high,
                    })

    coverage_rows = []
    for var in BEDSIDE_VARS:
        fractions = pd.Series(patient_measurement_fractions[var], dtype="float64")
        n_non_missing = non_missing_counts[var]
        missing_pct = (
            (1 - n_non_missing / total_rows) * 100
            if total_rows else np.nan
        )

        coverage_rows.append({
            "set": set_name,
            "variable": var,
            "total_rows": total_rows,
            "non_missing_rows": n_non_missing,
            "missing_percent": missing_pct,
            "patients_with_at_least_one_value": patient_has_value[var],
            "patients_with_no_values": patient_all_missing[var],
            "patient_coverage_percent":
                patient_has_value[var] / total_patients * 100 if total_patients else np.nan,
            "median_fraction_of_hours_measured":
                fractions.median() * 100 if len(fractions) else np.nan,
            "mean_fraction_of_hours_measured":
                fractions.mean() * 100 if len(fractions) else np.nan,
        })

    coverage_df = pd.DataFrame(coverage_rows)
    extremes_df = pd.DataFrame(extreme_rows)

    coverage_df.to_csv(
        OUTPUT_DIR / f"03_bedside_coverage_set{set_name}.csv",
        index=False
    )
    extremes_df.to_csv(
        OUTPUT_DIR / f"03_bedside_extreme_values_set{set_name}.csv",
        index=False
    )

    all_coverage.append(coverage_df)
    all_extremes.append(extremes_df)

    summary = {
        "set": set_name,
        "patients": total_patients,
        "hourly_rows": total_rows,
        "extreme_values_flagged": len(extreme_rows),
    }
    all_set_summaries.append(summary)

    print("\nBedside variable coverage:")
    print(
        coverage_df[
            [
                "variable",
                "missing_percent",
                "patient_coverage_percent",
                "median_fraction_of_hours_measured"
            ]
        ].to_string(
            index=False,
            formatters={
                "missing_percent": "{:.2f}".format,
                "patient_coverage_percent": "{:.2f}".format,
                "median_fraction_of_hours_measured": "{:.2f}".format,
            }
        )
    )

    print(f"\nFlagged extreme bedside values: {len(extreme_rows):,}")

combined_coverage = pd.concat(all_coverage, ignore_index=True)
combined_coverage.to_csv(
    OUTPUT_DIR / "03_bedside_coverage_A_vs_B.csv",
    index=False
)

nonempty_extremes = [df for df in all_extremes if not df.empty]
if nonempty_extremes:
    combined_extremes = pd.concat(nonempty_extremes, ignore_index=True)
else:
    combined_extremes = pd.DataFrame(
        columns=[
            "set", "patient_file", "row_number_1_based", "ICULOS",
            "variable", "value", "review_low", "review_high"
        ]
    )

combined_extremes.to_csv(
    OUTPUT_DIR / "03_bedside_extreme_values_A_vs_B.csv",
    index=False
)

summary_df = pd.DataFrame(all_set_summaries)
summary_df.to_csv(
    OUTPUT_DIR / "03_bedside_audit_summary.csv",
    index=False
)

print("\n" + "=" * 78)
print("CROSS-HOSPITAL BEDSIDE COVERAGE COMPARISON")
print("=" * 78)

pivot = combined_coverage.pivot(
    index="variable",
    columns="set",
    values="missing_percent"
).reset_index()

pivot.columns = ["variable", "missing_percent_A", "missing_percent_B"]
pivot["absolute_difference_percentage_points"] = (
    pivot["missing_percent_A"] - pivot["missing_percent_B"]
).abs()

print(
    pivot.sort_values(
        "absolute_difference_percentage_points",
        ascending=False
    ).to_string(
        index=False,
        formatters={
            "missing_percent_A": "{:.2f}".format,
            "missing_percent_B": "{:.2f}".format,
            "absolute_difference_percentage_points": "{:.2f}".format,
        }
    )
)

print("\nOutputs saved to:")
print(OUTPUT_DIR)
print("\nIMPORTANT:")
print("No values were deleted, changed, clipped, or imputed.")
print("All ranges are review thresholds only.")
