#!/usr/bin/env python3
"""Independent, read-only validation of Phase 29.1 measurement-history outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
INTERIM = PROJECT / "interim"
FEATURE_DIR = PROJECT / "results" / "phase29_measurement_pattern_experiment" / "features"

COHORTS = {
    "Set A": (
        INTERIM / "setA_hourly_raw.pkl.gz",
        FEATURE_DIR / "phase29_setA_measurement_history_features.pkl.gz",
    ),
    "Set B": (
        INTERIM / "setB_hourly_raw.pkl.gz",
        FEATURE_DIR / "phase29_setB_measurement_history_features.pkl.gz",
    ),
}
ID = "patient_id"
TIME = "ICULOS"
VARIABLES = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]


def validate_one(name: str, raw_path: Path, feature_path: Path) -> dict:
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)
    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    raw = pd.read_pickle(raw_path, compression="infer")
    feat = pd.read_pickle(feature_path, compression="infer")
    if not isinstance(raw, pd.DataFrame) or not isinstance(feat, pd.DataFrame):
        raise TypeError(f"{name}: expected both files to contain DataFrames")

    required_raw = [ID, TIME, *VARIABLES]
    missing = [c for c in required_raw if c not in raw.columns]
    if missing:
        raise ValueError(f"{name}: raw data missing columns {missing}")

    expected_feature_cols = [f"{v}_delta_t" for v in VARIABLES] + [
        f"{v}_never_observed" for v in VARIABLES
    ]
    required_feat = [ID, TIME, *expected_feature_cols]
    missing = [c for c in required_feat if c not in feat.columns]
    if missing:
        raise ValueError(f"{name}: feature data missing columns {missing}")

    if len(raw) != len(feat):
        raise AssertionError(f"{name}: row-count mismatch {len(raw)} != {len(feat)}")

    # The builder promises to preserve original row order. Check exact keys.
    if not raw[ID].reset_index(drop=True).equals(feat[ID].reset_index(drop=True)):
        raise AssertionError(f"{name}: patient_id row alignment mismatch")
    raw_time = pd.to_numeric(raw[TIME], errors="coerce").reset_index(drop=True)
    feat_time = pd.to_numeric(feat[TIME], errors="coerce").reset_index(drop=True)
    if not np.array_equal(raw_time.to_numpy(), feat_time.to_numpy()):
        raise AssertionError(f"{name}: ICULOS row alignment mismatch")

    if feat.duplicated([ID, TIME]).any():
        raise AssertionError(f"{name}: duplicate patient-hour keys in feature output")

    work = raw[[ID, TIME, *VARIABLES]].copy()
    work[TIME] = pd.to_numeric(work[TIME], errors="coerce")
    for v in VARIABLES:
        work[v] = pd.to_numeric(work[v], errors="coerce")
    work["_row"] = np.arange(len(work))
    work = work.sort_values([ID, TIME], kind="mergesort")

    checks = []
    for v in VARIABLES:
        observed = work[v].notna()
        last_hour = work[TIME].where(observed).groupby(work[ID], sort=False).ffill()
        never = last_hour.isna()
        expected_dt = (work[TIME] - last_hour).mask(never, np.nan)

        expected = pd.DataFrame({
            "_row": work["_row"].to_numpy(),
            "dt": expected_dt.to_numpy(dtype=float),
            "never": never.astype("int8").to_numpy(),
        }).sort_values("_row")

        actual_dt = feat[f"{v}_delta_t"].to_numpy(dtype=float)
        actual_never = feat[f"{v}_never_observed"].to_numpy(dtype=np.int8)

        if not np.allclose(
            actual_dt, expected["dt"].to_numpy(dtype=float),
            rtol=0, atol=0, equal_nan=True
        ):
            raise AssertionError(f"{name}: {v} Delta-t differs from independent recomputation")
        if not np.array_equal(actual_never, expected["never"].to_numpy(dtype=np.int8)):
            raise AssertionError(f"{name}: {v} never-observed indicator mismatch")

        if np.any(actual_dt[np.isfinite(actual_dt)] < 0):
            raise AssertionError(f"{name}: {v} has negative Delta-t")
        if not set(np.unique(actual_never)).issubset({0, 1}):
            raise AssertionError(f"{name}: {v} never-observed indicator is not binary")

        checks.append({
            "variable": v,
            "finite_delta_t_rows": int(np.isfinite(actual_dt).sum()),
            "never_observed_rows": int(actual_never.sum()),
            "max_delta_t": (
                float(np.nanmax(actual_dt)) if np.isfinite(actual_dt).any() else None
            ),
        })

    return {
        "cohort": name,
        "rows": int(len(raw)),
        "patients": int(raw[ID].nunique()),
        "row_order_and_keys_match": True,
        "duplicate_patient_hour_keys": int(feat.duplicated([ID, TIME]).sum()),
        "all_six_delta_t_columns_match_independent_recomputation": True,
        "all_six_never_observed_columns_match_independent_recomputation": True,
        "variable_checks": checks,
    }


def main():
    results = []
    for name, (raw_path, feature_path) in COHORTS.items():
        print(f"Validating {name}...")
        result = validate_one(name, raw_path, feature_path)
        results.append(result)
        print(
            f"  PASS: {result['rows']:,} rows, {result['patients']:,} patients; "
            "keys and all 12 derived columns verified."
        )

    report = {
        "phase": "29.1 independent validation",
        "validation_method": "Recompute Delta-t and never-observed indicators independently from raw observations",
        "source_and_feature_files_modified": False,
        "results": results,
        "overall_status": "PASS",
    }
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    report_path = FEATURE_DIR / "phase29_feature_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nPHASE 29.1 INDEPENDENT VALIDATION PASSED")
    print(f"Report: {report_path}")
    print("No source data or generated feature files were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nVALIDATION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
