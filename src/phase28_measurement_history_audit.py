#!/usr/bin/env python3
"""
Phase 28: read-only audit of raw hourly measurement history for Sepsis2019.

Reads:
  interim/setA_hourly_raw.pkl.gz
  interim/setB_hourly_raw.pkl.gz

Writes aggregate audit files only:
  results/phase28_measurement_history_audit/
    phase28_cohort_summary.csv
    phase28_variable_missingness_and_dt.csv
    phase28_hourly_integrity.csv
    phase28_audit_metadata.json

No patient identifiers or patient-level records are written.
The source pickle files and existing project outputs are never modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
INTERIM = PROJECT / "interim"
OUTPUT = PROJECT / "results" / "phase28_measurement_history_audit"

DATASETS = {
    "Set A": INTERIM / "setA_hourly_raw.pkl.gz",
    "Set B": INTERIM / "setB_hourly_raw.pkl.gz",
}

VARIABLES = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
PATIENT_ID_CANDIDATES = [
    "patient_id", "Patient_ID", "patient", "patientid",
    "record_id", "RecordID", "stay_id", "subject_id", "id",
]
TIME_CANDIDATES = ["ICULOS", "iculos", "icu_hour", "hour", "Hour"]


def find_column(columns, candidates):
    lookup = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def load_dataframe(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required dataset not found: {path}")
    obj = pd.read_pickle(path, compression="infer")
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    if isinstance(obj, dict):
        frames = [v for v in obj.values() if isinstance(v, pd.DataFrame)]
        if len(frames) == 1:
            return frames[0].copy()
        raise TypeError(
            f"{path.name} contains a dict with {len(frames)} DataFrames. "
            "This audit expects one combined DataFrame; inspect the pickle structure first."
        )
    raise TypeError(
        f"{path.name} contains {type(obj).__name__}, not a pandas DataFrame."
    )


def prepare_frame(df: pd.DataFrame, dataset_name: str):
    # Support an identifier stored in the index, but do not assume its meaning.
    if not any(str(c).lower() in {x.lower() for x in PATIENT_ID_CANDIDATES} for c in df.columns):
        if df.index.name and df.index.name.lower() in {x.lower() for x in PATIENT_ID_CANDIDATES}:
            df = df.reset_index()

    patient_col = find_column(df.columns, PATIENT_ID_CANDIDATES)
    time_col = find_column(df.columns, TIME_CANDIDATES)

    required_missing = [v for v in VARIABLES if v not in df.columns]
    if patient_col is None or time_col is None or required_missing:
        print(f"\n[{dataset_name}] Column inspection required.")
        print("Available columns:")
        print(", ".join(map(str, df.columns)))
        problems = []
        if patient_col is None:
            problems.append("patient identifier column not detected")
        if time_col is None:
            problems.append("ICU-hour/time column not detected")
        if required_missing:
            problems.append("missing expected measurement columns: " + ", ".join(required_missing))
        raise ValueError("; ".join(problems))

    frame = df[[patient_col, time_col] + VARIABLES].copy()
    frame = frame.rename(columns={patient_col: "_patient", time_col: "_hour"})
    frame["_hour"] = pd.to_numeric(frame["_hour"], errors="coerce")

    if frame["_patient"].isna().any():
        raise ValueError(f"{dataset_name}: patient identifier contains missing values.")
    if frame["_hour"].isna().any():
        raise ValueError(f"{dataset_name}: ICU-hour column contains non-numeric/missing values.")

    frame = frame.sort_values(["_patient", "_hour"], kind="mergesort").reset_index(drop=True)
    return frame


def audit_cohort(name: str, path: Path):
    raw = load_dataframe(path)
    original_rows = len(raw)
    original_columns = list(map(str, raw.columns))
    frame = prepare_frame(raw, name)

    patient_count = int(frame["_patient"].nunique())
    duplicate_patient_hours = int(frame.duplicated(["_patient", "_hour"]).sum())

    # Continuity is evaluated on unique hour values per patient, so duplicate
    # rows are reported separately and do not masquerade as gaps.
    gaps = []
    non_integer_hour_patients = 0
    for _, group in frame[["_patient", "_hour"]].drop_duplicates().groupby("_patient", sort=False):
        hours = np.sort(group["_hour"].to_numpy(dtype=float))
        if len(hours) > 1:
            diffs = np.diff(hours)
            if not np.allclose(diffs, np.round(diffs)):
                non_integer_hour_patients += 1
            gaps.append(int(np.sum(diffs > 1)))
    patients_with_gaps = int(sum(x > 0 for x in gaps))

    cohort_row = {
        "cohort": name,
        "source_file": path.name,
        "rows": int(original_rows),
        "patients": patient_count,
        "columns_in_source": len(original_columns),
        "duplicate_patient_hour_rows": duplicate_patient_hours,
        "patients_with_hour_gaps": patients_with_gaps,
        "total_hour_gaps": int(sum(gaps)),
        "patients_with_non_integer_hour_steps": non_integer_hour_patients,
        "minimum_icu_hour": float(frame["_hour"].min()),
        "maximum_icu_hour": float(frame["_hour"].max()),
    }

    variable_rows = []
    for variable in VARIABLES:
        observed = frame[variable].notna()
        last_observed_hour = (
            frame["_hour"].where(observed)
            .groupby(frame["_patient"], sort=False)
            .ffill()
        )
        elapsed = frame["_hour"] - last_observed_hour
        never_seen = last_observed_hour.isna()
        valid_elapsed = elapsed[~never_seen]

        variable_rows.append({
            "cohort": name,
            "variable": variable,
            "missing_rows": int((~observed).sum()),
            "observed_rows": int(observed.sum()),
            "missing_percent": float((~observed).mean() * 100.0),
            "patients_with_at_least_one_observation": int(
                frame.loc[observed, "_patient"].nunique()
            ),
            "patients_never_observed": int(
                patient_count - frame.loc[observed, "_patient"].nunique()
            ),
            "rows_before_first_observation_or_never_observed": int(never_seen.sum()),
            "elapsed_hours_count": int(valid_elapsed.notna().sum()),
            "elapsed_hours_median": (
                float(valid_elapsed.median()) if len(valid_elapsed) else None
            ),
            "elapsed_hours_p95": (
                float(valid_elapsed.quantile(0.95)) if len(valid_elapsed) else None
            ),
            "elapsed_hours_max": (
                float(valid_elapsed.max()) if len(valid_elapsed) else None
            ),
            "elapsed_hours_gt_6_percent": (
                float((valid_elapsed > 6).mean() * 100.0)
                if len(valid_elapsed) else None
            ),
        })

    integrity_row = {
        "cohort": name,
        "duplicate_patient_hour_rows": duplicate_patient_hours,
        "patients_with_hour_gaps": patients_with_gaps,
        "total_hour_gaps": int(sum(gaps)),
        "patients_with_non_integer_hour_steps": non_integer_hour_patients,
        "patient_hour_key_unique_after_deduplication": bool(
            not frame.drop_duplicates(["_patient", "_hour"]).duplicated(
                ["_patient", "_hour"]
            ).any()
        ),
    }

    return cohort_row, variable_rows, integrity_row, original_columns


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cohort_rows = []
    variable_rows = []
    integrity_rows = []
    metadata = {
        "phase": 28,
        "purpose": "Read-only audit of raw hourly observation history for A0/A1/A2 experiment planning",
        "source_files": {},
        "measurement_variables": VARIABLES,
        "patient_level_records_exported": False,
        "source_datasets_modified": False,
        "existing_results_modified": False,
        "notes": [
            "Elapsed time is computed from non-missing raw measurements within each patient.",
            "At a measured hour, elapsed time is zero.",
            "Rows before a patient's first observation are counted separately as never previously observed.",
            "No imputation is performed.",
            "This audit does not establish clinical validity or justify a Δt cap."
        ],
    }

    for name, path in DATASETS.items():
        print(f"Auditing {name}: {path}")
        cohort, variables, integrity, columns = audit_cohort(name, path)
        cohort_rows.append(cohort)
        variable_rows.extend(variables)
        integrity_rows.append(integrity)
        metadata["source_files"][name] = {
            "file": path.name,
            "source_columns": columns,
        }

    pd.DataFrame(cohort_rows).to_csv(
        OUTPUT / "phase28_cohort_summary.csv", index=False
    )
    pd.DataFrame(variable_rows).to_csv(
        OUTPUT / "phase28_variable_missingness_and_dt.csv", index=False
    )
    pd.DataFrame(integrity_rows).to_csv(
        OUTPUT / "phase28_hourly_integrity.csv", index=False
    )
    with open(OUTPUT / "phase28_audit_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\nPHASE 28 AUDIT COMPLETED")
    print(f"Output directory: {OUTPUT}")
    print("Generated:")
    print("  phase28_cohort_summary.csv")
    print("  phase28_variable_missingness_and_dt.csv")
    print("  phase28_hourly_integrity.csv")
    print("  phase28_audit_metadata.json")
    print("\nOnly aggregate summaries were exported; patient identifiers were not written.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 28 AUDIT STOPPED: {exc}", file=sys.stderr)
        sys.exit(1)
