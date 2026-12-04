#!/usr/bin/env python3
"""
Phase 29.7 — Compare measurement/observation density between Set A and Set B.

Uses the independently validated Phase 29 measurement-history feature files.
Only aggregate cohort/variable summaries are exported; no patient identifiers
or patient-level records are written.

Definitions:
- New measurement event: delta_t == 0 at the current patient-hour.
- Never-observed hour: never_observed == 1 at the current patient-hour.
- Elapsed-time summaries: delta_t distribution over finite values, including
  repeated patient-hours between measurements.
- Patient-level summaries are calculated internally, then aggregated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
FEATURE_DIR = (
    PROJECT / "results"
    / "phase29_measurement_pattern_experiment"
    / "features"
)
OUT_DIR = (
    PROJECT / "results"
    / "phase29_measurement_pattern_experiment"
    / "observation_density"
)

ID = "patient_id"
TIME = "ICULOS"
VARIABLES = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]

COHORTS = {
    "Set_A": "phase29_setA_measurement_history_features.pkl.gz",
    "Set_B": "phase29_setB_measurement_history_features.pkl.gz",
}


def load_features(path: Path, cohort: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_pickle(path, compression="infer")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{cohort}: expected DataFrame")
    required = [ID, TIME]
    for var in VARIABLES:
        required.extend([f"{var}_delta_t", f"{var}_never_observed"])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{cohort}: missing columns: {missing}")
    if df[[ID, TIME]].isna().any().any():
        raise ValueError(f"{cohort}: null patient-hour keys")
    if df.duplicated([ID, TIME]).any():
        raise ValueError(f"{cohort}: duplicate patient-hour keys")
    return df


def summarize_cohort(df: pd.DataFrame, cohort: str):
    cohort_rows = []
    patient_rows = []

    n_rows = len(df)
    n_patients = int(df[ID].nunique())
    total_patient_days = float(n_rows / 24.0)

    for var in VARIABLES:
        dt_col = f"{var}_delta_t"
        never_col = f"{var}_never_observed"

        dt = pd.to_numeric(df[dt_col], errors="coerce")
        never = pd.to_numeric(df[never_col], errors="coerce")

        if never.isna().any():
            raise ValueError(f"{cohort}/{var}: unexpected null never_observed")
        if not set(never.unique()).issubset({0, 1}):
            raise ValueError(f"{cohort}/{var}: never_observed is not binary")
        finite_dt = dt.dropna()
        if (finite_dt < 0).any():
            raise ValueError(f"{cohort}/{var}: negative delta_t")

        # By construction, delta_t=0 identifies an observation at this hour.
        observed_event = dt.eq(0)
        never_hour = never.eq(1)
        if (observed_event & never_hour).any():
            raise ValueError(
                f"{cohort}/{var}: observation event conflicts with never_observed"
            )

        cohort_rows.append({
            "cohort": cohort,
            "variable": var,
            "patients": n_patients,
            "patient_hour_rows": n_rows,
            "patient_days_24h_equivalent": total_patient_days,
            "measurement_events": int(observed_event.sum()),
            "measurement_events_per_patient_day": (
                float(observed_event.sum() / total_patient_days)
                if total_patient_days else np.nan
            ),
            "patient_hours_with_new_measurement_rate": float(observed_event.mean()),
            "patient_hours_never_observed_rate": float(never_hour.mean()),
            "patient_hours_with_prior_observation_rate": float((~never_hour).mean()),
            "delta_t_finite_rate": float(dt.notna().mean()),
            "delta_t_median_hours": float(finite_dt.median()) if len(finite_dt) else np.nan,
            "delta_t_p75_hours": float(finite_dt.quantile(0.75)) if len(finite_dt) else np.nan,
            "delta_t_p90_hours": float(finite_dt.quantile(0.90)) if len(finite_dt) else np.nan,
            "delta_t_p95_hours": float(finite_dt.quantile(0.95)) if len(finite_dt) else np.nan,
            "delta_t_max_hours": float(finite_dt.max()) if len(finite_dt) else np.nan,
        })

        # Compute per-patient observation density, then summarize across patients.
        grouped = df[[ID, dt_col, never_col]].copy()
        grouped["_event"] = observed_event.to_numpy(dtype=np.int8)
        grouped["_never"] = never_hour.to_numpy(dtype=np.int8)
        per_patient = grouped.groupby(ID, sort=False).agg(
            rows=("_event", "size"),
            measurement_events=("_event", "sum"),
            never_hours=("_never", "sum"),
        )
        per_patient["events_per_24h"] = (
            per_patient["measurement_events"] / per_patient["rows"] * 24.0
        )
        per_patient["never_hour_rate"] = (
            per_patient["never_hours"] / per_patient["rows"]
        )
        patient_rows.append({
            "cohort": cohort,
            "variable": var,
            "patients": n_patients,
            "median_patient_measurements_per_24h": float(
                per_patient["events_per_24h"].median()
            ),
            "p25_patient_measurements_per_24h": float(
                per_patient["events_per_24h"].quantile(0.25)
            ),
            "p75_patient_measurements_per_24h": float(
                per_patient["events_per_24h"].quantile(0.75)
            ),
            "median_patient_never_observed_hour_rate": float(
                per_patient["never_hour_rate"].median()
            ),
        })

    return cohort_rows, patient_rows, {
        "cohort": cohort,
        "rows": int(n_rows),
        "patients": n_patients,
        "duplicate_patient_hour_keys": 0,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aggregate_rows = []
    patient_summary_rows = []
    cohort_metadata = []

    for cohort, filename in COHORTS.items():
        print(f"Analysing {cohort}...")
        df = load_features(FEATURE_DIR / filename, cohort)
        agg, patient, meta = summarize_cohort(df, cohort)
        aggregate_rows.extend(agg)
        patient_summary_rows.extend(patient)
        cohort_metadata.append(meta)
        print(
            f"  {meta['rows']:,} patient-hours; "
            f"{meta['patients']:,} patients; six variables checked."
        )

    aggregate = pd.DataFrame(aggregate_rows)
    patient_summary = pd.DataFrame(patient_summary_rows)

    # Wide comparison table: Set B minus Set A for comparable metrics.
    metrics = [
        "measurement_events_per_patient_day",
        "patient_hours_with_new_measurement_rate",
        "patient_hours_never_observed_rate",
        "delta_t_median_hours",
        "delta_t_p90_hours",
    ]
    comparison_rows = []
    for var in VARIABLES:
        a = aggregate[
            (aggregate["cohort"] == "Set_A") &
            (aggregate["variable"] == var)
        ].iloc[0]
        b = aggregate[
            (aggregate["cohort"] == "Set_B") &
            (aggregate["variable"] == var)
        ].iloc[0]
        row = {"variable": var, "comparison": "Set_B minus Set_A"}
        for metric in metrics:
            row[f"Set_A_{metric}"] = float(a[metric])
            row[f"Set_B_{metric}"] = float(b[metric])
            row[f"difference_{metric}"] = float(b[metric] - a[metric])
        comparison_rows.append(row)

    aggregate_path = OUT_DIR / "phase29_observation_density_by_cohort.csv"
    patient_path = OUT_DIR / "phase29_observation_density_patient_summary.csv"
    comparison_path = OUT_DIR / "phase29_observation_density_comparison.csv"
    metadata_path = OUT_DIR / "phase29_observation_density_metadata.json"

    aggregate.to_csv(aggregate_path, index=False)
    patient_summary.to_csv(patient_path, index=False)
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)

    metadata = {
        "phase": "29.7",
        "purpose": "Aggregate observation-density comparison between Set A and Set B",
        "input_feature_files": COHORTS,
        "variables": VARIABLES,
        "measurement_event_definition": "delta_t == 0 at current patient-hour",
        "never_observed_definition": "never_observed == 1 at current patient-hour",
        "elapsed_time_unit": "hours",
        "patient_days_definition": "patient-hour rows divided by 24",
        "patient_identifiers_exported": False,
        "patient_level_records_exported": False,
        "source_files_modified": False,
        "cohorts": cohort_metadata,
        "outputs": [
            aggregate_path.name,
            patient_path.name,
            comparison_path.name,
        ],
        "interpretation_note": (
            "These are descriptive observation-process comparisons. "
            "They do not establish that observation density caused model "
            "performance differences."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nPHASE 29.7 OBSERVATION-DENSITY ANALYSIS COMPLETED")
    print(f"Output directory: {OUT_DIR}")
    print(f"Aggregate summary: {aggregate_path}")
    print(f"Patient-level aggregate summary: {patient_path}")
    print(f"Set B vs Set A comparison: {comparison_path}")
    print(f"Metadata: {metadata_path}")
    print("Only aggregate summaries were exported; no patient IDs were written.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.7 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
