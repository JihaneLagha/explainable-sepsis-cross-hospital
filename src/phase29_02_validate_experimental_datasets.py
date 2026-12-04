#!/usr/bin/env python3
"""Read-only integrity audit for Phase 29.2 A0/A1/A2 datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT / "model_data"
DATASET_DIR = (
    PROJECT / "results"
    / "phase29_measurement_pattern_experiment"
    / "datasets"
)
FEATURE_DIR = (
    PROJECT / "results"
    / "phase29_measurement_pattern_experiment"
    / "features"
)

ID = "patient_id"
TIME = "ICULOS"
TARGET = "SepsisLabel"
SOURCE = "source_set"

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
STATIC = ["Age", "Gender"]
MISSING = [f"{v}_missing" for v in VITALS]
DELTA = [f"{v}_delta_t" for v in VITALS]
NEVER = [f"{v}_never_observed" for v in VITALS]

PARTITIONS = [
    ("A_train", "09_A_train_modelA.pkl.gz", "A"),
    ("A_validation", "09_A_validation_modelA.pkl.gz", "A"),
    ("A_internal_test", "09_A_internal_test_modelA.pkl.gz", "A"),
    ("B_external_test", "09_B_external_test_modelA.pkl.gz", "B"),
]

FEATURES = {
    "A0": VITALS + STATIC + [TIME],
    "A1": VITALS + STATIC + [TIME] + MISSING,
    "A2": VITALS + STATIC + [TIME] + MISSING + DELTA + NEVER,
}
META = [ID, SOURCE, TARGET]


def load_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_pickle(path, compression="infer")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{path}: expected DataFrame")
    return df


def assert_same_series(left, right, message):
    left = left.reset_index(drop=True)
    right = right.reset_index(drop=True)
    if not left.equals(right):
        raise AssertionError(message)


def main():
    report = {
        "phase": "29.2 integrity audit",
        "read_only": True,
        "partitions": [],
        "cross_partition_patient_overlap": {},
        "overall_status": "PASS",
    }
    patient_sets = {}
    expected_rows = {}

    for part, original_filename, expected_source in PARTITIONS:
        print(f"Auditing {part}...")
        original = load_df(MODEL_DIR / original_filename)
        frames = {}

        for variant, feature_cols in FEATURES.items():
            path = DATASET_DIR / variant / f"phase29_{variant}_{part}.pkl.gz"
            df = load_df(path)
            frames[variant] = df

            expected_columns = META + feature_cols
            if list(df.columns) != expected_columns:
                raise AssertionError(
                    f"{part}/{variant}: unexpected columns/order.\n"
                    f"Expected: {expected_columns}\nFound: {list(df.columns)}"
                )
            if len(df) != len(original):
                raise AssertionError(f"{part}/{variant}: row count changed")
            if df.duplicated([ID, TIME]).any():
                raise AssertionError(f"{part}/{variant}: duplicate patient-hour keys")
            if df[[ID, TIME, TARGET, SOURCE]].isna().any().any():
                raise AssertionError(f"{part}/{variant}: null key/target/source")
            if set(df[SOURCE].astype(str).unique()) != {expected_source}:
                raise AssertionError(f"{part}/{variant}: incorrect source_set")

            for col in META + VITALS + STATIC + [TIME] + MISSING:
                if col in df.columns:
                    assert_same_series(
                        df[col], original[col],
                        f"{part}/{variant}: original column changed: {col}"
                    )

        # Exact nesting checks: A0 is the common core; A1 adds only masks;
        # A2 adds only the twelve history columns.
        a0, a1, a2 = frames["A0"], frames["A1"], frames["A2"]
        assert_same_series(a0[ID], a1[ID], f"{part}: A0/A1 patient order differs")
        assert_same_series(a0[TIME], a1[TIME], f"{part}: A0/A1 hour order differs")
        assert_same_series(a0[TARGET], a2[TARGET], f"{part}: A0/A2 labels differ")

        for col in META + FEATURES["A0"]:
            assert_same_series(a0[col], a1[col], f"{part}: A0/A1 differ in {col}")
            assert_same_series(a0[col], a2[col], f"{part}: A0/A2 differ in {col}")

        for col in MISSING:
            assert_same_series(a1[col], a2[col], f"{part}: A1/A2 differ in {col}")

        for col in NEVER:
            values = set(a2[col].dropna().unique().tolist())
            if not values.issubset({0, 1}) or a2[col].isna().any():
                raise AssertionError(f"{part}: invalid binary feature {col}")

        for col in DELTA:
            values = a2[col].dropna().to_numpy(dtype=float)
            if values.size and np.any(values < 0):
                raise AssertionError(f"{part}: negative elapsed time in {col}")

        # Check that A2 history columns match the already independently
        # validated, cohort-wide history features at the same patient-hour keys.
        history_file = (
            "phase29_setA_measurement_history_features.pkl.gz"
            if expected_source == "A"
            else "phase29_setB_measurement_history_features.pkl.gz"
        )
        history = load_df(FEATURE_DIR / history_file)
        merged = a2[[ID, TIME, *DELTA, *NEVER]].merge(
            history[[ID, TIME, *DELTA, *NEVER]],
            on=[ID, TIME],
            how="left",
            suffixes=("_dataset", "_history"),
            validate="one_to_one",
            indicator=True,
            sort=False,
        )
        if not (merged["_merge"] == "both").all():
            raise AssertionError(f"{part}: missing matching history rows")
        for col in DELTA + NEVER:
            if not np.allclose(
                merged[f"{col}_dataset"].to_numpy(dtype=float),
                merged[f"{col}_history"].to_numpy(dtype=float),
                rtol=0, atol=0, equal_nan=True,
            ):
                raise AssertionError(f"{part}: {col} differs from history source")

        patients = set(original[ID].unique().tolist())
        patient_sets[part] = patients
        expected_rows[part] = len(original)
        report["partitions"].append({
            "partition": part,
            "rows": int(len(original)),
            "patients": int(len(patients)),
            "A0_feature_count": len(FEATURES["A0"]),
            "A1_feature_count": len(FEATURES["A1"]),
            "A2_feature_count": len(FEATURES["A2"]),
            "original_columns_preserved": True,
            "A0_A1_A2_nesting_verified": True,
            "history_features_match_validated_source": True,
            "duplicate_patient_hour_keys": 0,
            "status": "PASS",
        })
        print(
            f"  PASS: {len(original):,} rows, {len(patients):,} patients; "
            "A0/A1/A2 nesting and history joins verified."
        )

    # Confirm the three Set A splits are patient-disjoint.
    set_a_parts = ["A_train", "A_validation", "A_internal_test"]
    for i, left in enumerate(set_a_parts):
        for right in set_a_parts[i + 1:]:
            overlap = patient_sets[left] & patient_sets[right]
            report["cross_partition_patient_overlap"][f"{left} vs {right}"] = len(overlap)
            if overlap:
                raise AssertionError(
                    f"Patient leakage between {left} and {right}: {len(overlap)} patients"
                )

    out_path = DATASET_DIR / "phase29_dataset_integrity_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nPHASE 29.2 INTEGRITY AUDIT PASSED")
    print(f"Report: {out_path}")
    print("No original or generated dataset files were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nINTEGRITY AUDIT FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
