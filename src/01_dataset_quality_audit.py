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

EXPECTED_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT",
    "WBC", "Fibrinogen", "Platelets", "Age", "Gender", "Unit1", "Unit2",
    "HospAdmTime", "ICULOS", "SepsisLabel"
]

def audit_set(set_name, folder):
    print(f"\n{'='*70}")
    print(f"Auditing Set {set_name}: {folder}")
    print(f"{'='*70}")

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(folder.glob("*.psv"))
    print(f"Files found: {len(files):,}")

    patient_rows = []
    schema_issues = []
    read_errors = []

    missing_counts = pd.Series(0, index=EXPECTED_COLUMNS, dtype="int64")
    total_rows = 0
    total_duplicate_rows = 0
    total_non_numeric_cells = 0
    septic_patients = 0

    for idx, file_path in enumerate(files, start=1):
        if idx == 1 or idx % 1000 == 0 or idx == len(files):
            print(f"  Processed {idx:,} / {len(files):,} files")

        try:
            df = pd.read_csv(file_path, sep="|")
        except Exception as e:
            read_errors.append({
                "set": set_name,
                "file": file_path.name,
                "error": str(e)
            })
            continue

        if df.empty:
            patient_rows.append({
                "set": set_name,
                "file": file_path.name,
                "rows": 0,
                "columns": len(df.columns),
                "schema_ok": list(df.columns) == EXPECTED_COLUMNS,
                "duplicate_rows": 0,
                "septic_patient": np.nan,
                "first_positive_row": np.nan,
                "label_missing": np.nan,
                "label_invalid": np.nan,
                "iculos_monotonic": np.nan,
                "iculos_duplicate_values": np.nan,
                "non_numeric_cells": np.nan,
                "empty_file": True
            })
            continue

        schema_ok = list(df.columns) == EXPECTED_COLUMNS
        if not schema_ok:
            schema_issues.append({
                "set": set_name,
                "file": file_path.name,
                "actual_columns": "|".join(map(str, df.columns)),
                "expected_columns": "|".join(EXPECTED_COLUMNS)
            })

        present_expected = [c for c in EXPECTED_COLUMNS if c in df.columns]
        total_rows += len(df)
        missing_counts.loc[present_expected] += df[present_expected].isna().sum().astype("int64")

        duplicate_rows = int(df.duplicated().sum())
        total_duplicate_rows += duplicate_rows

        non_numeric_cells = 0
        for col in present_expected:
            original_non_null = df[col].notna()
            numeric = pd.to_numeric(df[col], errors="coerce")
            bad = original_non_null & numeric.isna()
            non_numeric_cells += int(bad.sum())
        total_non_numeric_cells += non_numeric_cells

        if "SepsisLabel" in df.columns:
            labels = pd.to_numeric(df["SepsisLabel"], errors="coerce")
            label_missing = int(labels.isna().sum())
            label_invalid = int((~labels.dropna().isin([0, 1])).sum())
            septic_patient = int((labels == 1).any())
            positive_indices = np.where(labels.to_numpy() == 1)[0]
            first_positive_row = int(positive_indices[0] + 1) if len(positive_indices) else np.nan
            septic_patients += septic_patient
        else:
            label_missing = np.nan
            label_invalid = np.nan
            septic_patient = np.nan
            first_positive_row = np.nan

        if "ICULOS" in df.columns:
            iculos = pd.to_numeric(df["ICULOS"], errors="coerce")
            clean_iculos = iculos.dropna()
            iculos_monotonic = bool(clean_iculos.is_monotonic_increasing)
            iculos_duplicate_values = int(clean_iculos.duplicated().sum())
        else:
            iculos_monotonic = np.nan
            iculos_duplicate_values = np.nan

        patient_rows.append({
            "set": set_name,
            "file": file_path.name,
            "rows": len(df),
            "columns": len(df.columns),
            "schema_ok": schema_ok,
            "duplicate_rows": duplicate_rows,
            "septic_patient": septic_patient,
            "first_positive_row": first_positive_row,
            "label_missing": label_missing,
            "label_invalid": label_invalid,
            "iculos_monotonic": iculos_monotonic,
            "iculos_duplicate_values": iculos_duplicate_values,
            "non_numeric_cells": non_numeric_cells,
            "empty_file": False
        })

    patient_audit = pd.DataFrame(patient_rows)
    schema_df = pd.DataFrame(schema_issues)
    errors_df = pd.DataFrame(read_errors)

    missingness = pd.DataFrame({
        "variable": EXPECTED_COLUMNS,
        "missing_cells": [int(missing_counts[c]) for c in EXPECTED_COLUMNS],
    })
    missingness["total_rows"] = total_rows
    missingness["missing_percent"] = np.where(
        total_rows > 0,
        missingness["missing_cells"] / total_rows * 100,
        np.nan
    )
    missingness["set"] = set_name

    non_septic_patients = (
        int((patient_audit["septic_patient"] == 0).sum())
        if not patient_audit.empty else 0
    )

    summary = {
        "set": set_name,
        "files_found": len(files),
        "files_read_successfully": len(files) - len(read_errors),
        "read_errors": len(read_errors),
        "empty_files": int(patient_audit["empty_file"].sum()) if not patient_audit.empty else 0,
        "schema_mismatch_files": int((patient_audit["schema_ok"] == False).sum()) if not patient_audit.empty else 0,
        "total_hourly_rows": total_rows,
        "septic_patients": int(septic_patients),
        "non_septic_patients": non_septic_patients,
        "duplicate_rows_total": int(total_duplicate_rows),
        "non_numeric_cells_total": int(total_non_numeric_cells),
        "files_with_invalid_labels": int((patient_audit["label_invalid"].fillna(0) > 0).sum()) if not patient_audit.empty else 0,
        "files_with_nonmonotonic_ICULOS": int((patient_audit["iculos_monotonic"] == False).sum()) if not patient_audit.empty else 0,
        "files_with_duplicate_ICULOS": int((patient_audit["iculos_duplicate_values"].fillna(0) > 0).sum()) if not patient_audit.empty else 0,
    }

    patient_audit.to_csv(OUTPUT_DIR / f"patient_audit_set{set_name}.csv", index=False)
    missingness.to_csv(OUTPUT_DIR / f"missingness_set{set_name}.csv", index=False)
    schema_df.to_csv(OUTPUT_DIR / f"schema_issues_set{set_name}.csv", index=False)
    errors_df.to_csv(OUTPUT_DIR / f"read_errors_set{set_name}.csv", index=False)

    return summary, missingness

summaries = []
all_missingness = []

for set_name, folder in SETS.items():
    summary, missingness = audit_set(set_name, folder)
    summaries.append(summary)
    all_missingness.append(missingness)

summary_df = pd.DataFrame(summaries)
summary_df.to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)

missingness_df = pd.concat(all_missingness, ignore_index=True)
missingness_pivot = missingness_df.pivot(
    index="variable",
    columns="set",
    values="missing_percent"
).reset_index()
missingness_pivot.columns = [
    "variable",
    "missing_percent_A",
    "missing_percent_B"
]
missingness_pivot.to_csv(
    OUTPUT_DIR / "missingness_comparison_A_vs_B.csv",
    index=False
)

print("\n" + "="*70)
print("DATASET AUDIT SUMMARY")
print("="*70)
print(summary_df.to_string(index=False))

print("\nAudit files saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("No source .psv file was modified. This audit is read-only.")
