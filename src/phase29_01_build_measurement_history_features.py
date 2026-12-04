#!/usr/bin/env python3
"""
Sepsis2019 Phase 29.1
Build leakage-safe elapsed-time-since-last-observation (Delta-t) features.

Inputs (read-only):
  interim/setA_hourly_raw.pkl.gz
  interim/setB_hourly_raw.pkl.gz

Outputs:
  results/phase29_measurement_pattern_experiment/features/
    phase29_setA_measurement_history_features.pkl.gz
    phase29_setB_measurement_history_features.pkl.gz
    phase29_feature_builder_metadata.json

For every patient and bedside variable:
  - At an hour with a raw observation: delta_t = 0, never_observed = 0.
  - At a missing hour after a previous raw observation:
        delta_t = current_ICULOS - last_observed_ICULOS
        never_observed = 0.
  - Before the first raw observation:
        delta_t = NaN
        never_observed = 1.

NaN is intentional. Do not replace it here: any imputation must be learned
from A_train only in the subsequent experiment script.

The builder does not cap Delta-t. Candidate caps/transformations must be
selected using A_validation only and frozen before test evaluation.

This script writes only derived feature tables and metadata. It does not
modify source data or any Phase 1-28 output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = PROJECT_DIR / "interim"
OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "phase29_measurement_pattern_experiment"
    / "features"
)

DATASETS = {
    "Set A": INTERIM_DIR / "setA_hourly_raw.pkl.gz",
    "Set B": INTERIM_DIR / "setB_hourly_raw.pkl.gz",
}

PATIENT_COL = "patient_id"
TIME_COL = "ICULOS"
VARIABLES = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]


def build_measurement_history_features(
    raw: pd.DataFrame,
    patient_col: str = PATIENT_COL,
    time_col: str = TIME_COL,
    variables: list[str] | None = None,
) -> pd.DataFrame:
    """
    Return patient_id, ICULOS, and Delta-t/never-observed features.

    Output row order follows the input dataframe. The calculation itself is
    chronological within each patient and uses only current/past raw values.
    """
    if variables is None:
        variables = VARIABLES

    required = [patient_col, time_col, *variables]
    missing_columns = [c for c in required if c not in raw.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if raw[patient_col].isna().any():
        raise ValueError(f"{patient_col} contains missing values.")

    work = raw[required].copy()
    work["_original_row_order"] = np.arange(len(work))
    work[time_col] = pd.to_numeric(work[time_col], errors="coerce")

    if work[time_col].isna().any():
        raise ValueError(f"{time_col} contains missing or non-numeric values.")

    if work.duplicated([patient_col, time_col]).any():
        ndup = int(work.duplicated([patient_col, time_col]).sum())
        raise ValueError(
            f"Found {ndup} duplicate patient-hour rows. "
            "Resolve source integrity before feature construction."
        )

    # Ensure the time axis is numeric and the source values are interpreted
    # as observed only when non-missing. Do not use imputed/forward-filled data.
    for variable in variables:
        work[variable] = pd.to_numeric(work[variable], errors="coerce")

    chronological = work.sort_values(
        [patient_col, time_col], kind="mergesort"
    ).copy()

    result = chronological[[patient_col, time_col]].copy()

    for variable in variables:
        observed_hour = chronological[time_col].where(
            chronological[variable].notna()
        )
        last_observed_hour = observed_hour.groupby(
            chronological[patient_col], sort=False
        ).ffill()

        never_observed = last_observed_hour.isna()
        delta_t = chronological[time_col] - last_observed_hour

        # Keep "not yet observed" distinct from a long elapsed interval.
        delta_t = delta_t.mask(never_observed, np.nan)

        result[f"{variable}_delta_t"] = delta_t.astype(float).to_numpy()
        result[f"{variable}_never_observed"] = (
            never_observed.astype("int8").to_numpy()
        )

    # Restore original input row order for safe key-based joining and auditing.
    result["_original_row_order"] = chronological[
        "_original_row_order"
    ].to_numpy()
    result = result.sort_values("_original_row_order", kind="mergesort")
    result = result.drop(columns="_original_row_order").reset_index(drop=True)

    # Defensive checks for the output contract.
    if len(result) != len(raw):
        raise AssertionError("Output row count differs from source row count.")
    if result.duplicated([patient_col, time_col]).any():
        raise AssertionError("Output contains duplicate patient-hour keys.")

    for variable in variables:
        dt_col = f"{variable}_delta_t"
        never_col = f"{variable}_never_observed"

        observed = raw[variable].notna().to_numpy()
        dt_values = result[dt_col].to_numpy()
        never_values = result[never_col].to_numpy()

        if not np.allclose(dt_values[observed], 0.0, equal_nan=False):
            raise AssertionError(
                f"{variable}: observed hours must have Delta-t equal to zero."
            )
        if not np.all(never_values[~observed] <= 1):
            raise AssertionError(f"{variable}: invalid never-observed indicator.")
        if not set(np.unique(never_values)).issubset({0, 1}):
            raise AssertionError(f"{variable}: never-observed must be binary.")

    return result


def run_self_tests() -> None:
    """Small synthetic tests; no project patient data is read."""
    toy = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p1", "p1", "p2", "p2"],
            "ICULOS": [1, 2, 3, 4, 1, 2],
            "HR": [90.0, np.nan, np.nan, 95.0, np.nan, np.nan],
            "O2Sat": [np.nan, 97.0, np.nan, np.nan, np.nan, 98.0],
        }
    )

    got = build_measurement_history_features(
        toy, variables=["HR", "O2Sat"]
    )

    # p1 HR: observed at 1 -> 0; missing at 2 -> 1; at 3 -> 2;
    # observed at 4 -> 0.
    expected_hr = [0.0, 1.0, 2.0, 0.0, np.nan, np.nan]
    np.testing.assert_allclose(
        got["HR_delta_t"].to_numpy(),
        np.array(expected_hr, dtype=float),
        equal_nan=True,
    )

    # p1 O2Sat: never observed at hour 1; observed at hour 2;
    # missing at hour 3 and 4 -> 1 and 2.
    expected_o2 = [np.nan, 0.0, 1.0, 2.0, np.nan, 0.0]
    np.testing.assert_allclose(
        got["O2Sat_delta_t"].to_numpy(),
        np.array(expected_o2, dtype=float),
        equal_nan=True,
    )

    expected_never_o2 = [1, 0, 0, 0, 1, 0]
    np.testing.assert_array_equal(
        got["O2Sat_never_observed"].to_numpy(),
        np.array(expected_never_o2, dtype=np.int8),
    )

    # Patient boundary: p2's first HR row must not inherit p1's history.
    assert got.loc[4, "HR_never_observed"] == 1
    assert np.isnan(got.loc[4, "HR_delta_t"])

    # Input row order is retained, including when source rows are shuffled.
    shuffled = toy.iloc[[3, 0, 5, 2, 1, 4]].reset_index(drop=True)
    shuffled_result = build_measurement_history_features(
        shuffled, variables=["HR", "O2Sat"]
    )
    assert shuffled_result["patient_id"].equals(shuffled["patient_id"])
    assert shuffled_result["ICULOS"].equals(shuffled["ICULOS"])

    # Duplicate patient-hour keys must fail closed.
    duplicate = pd.concat([toy, toy.iloc[[0]]], ignore_index=True)
    try:
        build_measurement_history_features(
            duplicate, variables=["HR", "O2Sat"]
        )
    except ValueError as exc:
        assert "duplicate patient-hour" in str(exc).lower()
    else:
        raise AssertionError("Duplicate patient-hour test did not raise.")

    print("SELF-TESTS PASSED:")
    print("  - first observed hour gives Delta-t = 0")
    print("  - elapsed hours increase across missing observations")
    print("  - never-observed state is represented separately")
    print("  - patient histories do not cross patient boundaries")
    print("  - shuffled input order is restored")
    print("  - duplicate patient-hour rows are rejected")


def load_raw_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    data = pd.read_pickle(path, compression="infer")
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame in {path.name}; "
            f"found {type(data).__name__}."
        )
    return data


def build_cohort(name: str, input_path: Path, output_path: Path) -> dict:
    print(f"\nBuilding measurement-history features for {name}")
    raw = load_raw_dataset(input_path)
    features = build_measurement_history_features(raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_pickle(output_path, compression="gzip")

    summary = {
        "cohort": name,
        "source_file": input_path.name,
        "output_file": output_path.name,
        "rows": int(len(features)),
        "patients": int(features[PATIENT_COL].nunique()),
        "feature_columns": [
            c for c in features.columns if c not in [PATIENT_COL, TIME_COL]
        ],
    }

    print(f"  Rows: {summary['rows']:,}")
    print(f"  Patients: {summary['patients']:,}")
    print(f"  Saved: {output_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe Phase 29 Delta-t features."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic unit tests only; do not read project datasets.",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build derived feature tables for Set A and Set B.",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        if not args.build:
            return 0

    if not args.build:
        parser.error("Specify --self-test and/or --build.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []

    for name, input_path in DATASETS.items():
        output_name = (
            "phase29_setA_measurement_history_features.pkl.gz"
            if name == "Set A"
            else "phase29_setB_measurement_history_features.pkl.gz"
        )
        summaries.append(
            build_cohort(name, input_path, OUTPUT_DIR / output_name)
        )

    metadata = {
        "phase": "29.1",
        "purpose": "Build raw-observation-history Delta-t features",
        "variables": VARIABLES,
        "delta_t_definition": (
            "Current ICULOS minus most recent non-missing raw observation "
            "hour for the same patient, using current and past observations only."
        ),
        "observed_hour_delta_t": 0,
        "before_first_observation_delta_t": None,
        "before_first_observation_never_observed": 1,
        "delta_t_capped": False,
        "imputation_performed": False,
        "future_observations_used": False,
        "source_datasets_modified": False,
        "existing_phase_outputs_modified": False,
        "cohorts": summaries,
        "notes": [
            "Delta-t is calculated before any forward filling or imputation.",
            "NaN for Delta-t before the first observation is intentional.",
            "Never-observed indicators distinguish not-yet-observed from long elapsed intervals.",
            "No cap or transformation is selected in this script.",
            "Any learned imputation or cap selection must use A_train/A_validation only, as specified."
        ],
    }

    metadata_path = OUTPUT_DIR / "phase29_feature_builder_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\nPHASE 29.1 FEATURE BUILD COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Metadata: {metadata_path}")
    print("No source datasets or previous phase outputs were modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nPHASE 29.1 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
