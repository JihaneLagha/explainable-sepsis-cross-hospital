#!/usr/bin/env python3
"""Read-only schema audit of the four existing Phase 09 Model A partitions."""

from __future__ import annotations
import json
import sys
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PARTITIONS = {
    "A_train": PROJECT / "model_data" / "09_A_train_modelA.pkl.gz",
    "A_validation": PROJECT / "model_data" / "09_A_validation_modelA.pkl.gz",
    "A_internal_test": PROJECT / "model_data" / "09_A_internal_test_modelA.pkl.gz",
    "B_external_test": PROJECT / "model_data" / "09_B_external_test_modelA.pkl.gz",
}
# Resolve by filename if this project's directory layout differs.
EXPECTED_FILES = {p.name: p for p in PARTITIONS.values()}
for p in PROJECT.rglob("09_*_modelA.pkl.gz"):
    if p.name in EXPECTED_FILES:
        EXPECTED_FILES[p.name] = p

ID_CANDIDATES = ["patient_id", "Patient_ID", "patient", "patientid", "record_id", "RecordID"]
TIME_CANDIDATES = ["ICULOS", "iculos", "icu_hour", "hour"]
TARGET_CANDIDATES = ["SepsisLabel", "sepsislabel", "target", "label", "y"]


def pick_column(columns, candidates):
    lookup = {str(c).lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lookup:
            return lookup[c.lower()]
    return None


def inspect_partition(name, path):
    if not path.exists():
        raise FileNotFoundError(f"{name}: cannot find {path}")
    df = pd.read_pickle(path, compression="infer")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name}: expected DataFrame, got {type(df).__name__}")

    id_col = pick_column(df.columns, ID_CANDIDATES)
    time_col = pick_column(df.columns, TIME_CANDIDATES)
    target_col = pick_column(df.columns, TARGET_CANDIDATES)

    key_duplicate_count = None
    patient_count = None
    target_counts = None
    if id_col:
        patient_count = int(df[id_col].nunique(dropna=True))
    if id_col and time_col:
        key_duplicate_count = int(df.duplicated([id_col, time_col]).sum())
    if target_col:
        target_counts = {
            str(k): int(v) for k, v in
            df[target_col].value_counts(dropna=False).items()
        }

    columns = []
    for c in df.columns:
        s = df[c]
        columns.append({
            "column": str(c),
            "dtype": str(s.dtype),
            "missing_rows": int(s.isna().sum()),
            "missing_percent": round(float(s.isna().mean() * 100), 6),
            "unique_values": int(s.nunique(dropna=True)),
        })

    return {
        "partition": name,
        "file": str(path),
        "rows": int(len(df)),
        "columns_count": int(len(df.columns)),
        "patient_id_column": str(id_col) if id_col else None,
        "time_column": str(time_col) if time_col else None,
        "target_column": str(target_col) if target_col else None,
        "patients": patient_count,
        "duplicate_patient_hour_rows": key_duplicate_count,
        "target_counts": target_counts,
        "columns": columns,
    }


def main():
    results = []
    for name, filename in [
        ("A_train", "09_A_train_modelA.pkl.gz"),
        ("A_validation", "09_A_validation_modelA.pkl.gz"),
        ("A_internal_test", "09_A_internal_test_modelA.pkl.gz"),
        ("B_external_test", "09_B_external_test_modelA.pkl.gz"),
    ]:
        path = EXPECTED_FILES[filename]
        print(f"Inspecting {name}: {path}")
        result = inspect_partition(name, path)
        results.append(result)
        print(
            f"  rows={result['rows']:,}; patients={result['patients']}; "
            f"columns={result['columns_count']}; "
            f"duplicate patient-hours={result['duplicate_patient_hour_rows']}"
        )

    outdir = PROJECT / "results" / "phase29_measurement_pattern_experiment" / "schema_audit"
    outdir.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": "29.2 schema inspection",
        "purpose": "Read-only schema and key audit of existing Model A partitions",
        "source_files_modified": False,
        "partitions": results,
    }
    json_path = outdir / "phase29_modelA_partition_schema.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact, human-readable CSV for easy review.
    rows = []
    for part in results:
        for col in part["columns"]:
            rows.append({
                "partition": part["partition"],
                "rows": part["rows"],
                "patients": part["patients"],
                "duplicate_patient_hour_rows": part["duplicate_patient_hour_rows"],
                **col,
            })
    csv_path = outdir / "phase29_modelA_partition_columns.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print("\nSCHEMA AUDIT COMPLETED")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("No patient-level records were exported; source files were not modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSCHEMA AUDIT STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
