#!/usr/bin/env python3
"""
Phase 29.2: Construct A0/A1/A2 datasets from the existing Model A partitions.

Read-only inputs:
  model_data/09_{partition}_modelA.pkl.gz
  results/phase29_measurement_pattern_experiment/features/
      phase29_{set}_measurement_history_features.pkl.gz

Outputs:
  results/phase29_measurement_pattern_experiment/datasets/
      A0/*.pkl.gz
      A1/*.pkl.gz
      A2/*.pkl.gz
      phase29_dataset_build_metadata.json

Each output preserves patient_id, source_set, SepsisLabel and the selected
feature columns. Original input partitions and Phase 1-28 outputs are untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
MODEL_DATA = PROJECT / "model_data"
FEATURE_DIR = (
    PROJECT / "results"
    / "phase29_measurement_pattern_experiment"
    / "features"
)
OUTPUT_DIR = (
    PROJECT / "results"
    / "phase29_measurement_pattern_experiment"
    / "datasets"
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
    ("A_train", "09_A_train_modelA.pkl.gz", "Set A",
     "phase29_setA_measurement_history_features.pkl.gz"),
    ("A_validation", "09_A_validation_modelA.pkl.gz", "Set A",
     "phase29_setA_measurement_history_features.pkl.gz"),
    ("A_internal_test", "09_A_internal_test_modelA.pkl.gz", "Set A",
     "phase29_setA_measurement_history_features.pkl.gz"),
    ("B_external_test", "09_B_external_test_modelA.pkl.gz", "Set B",
     "phase29_setB_measurement_history_features.pkl.gz"),
]

FEATURE_SETS = {
    "A0": VITALS + STATIC + [TIME],
    "A1": VITALS + STATIC + [TIME] + MISSING,
    "A2": VITALS + STATIC + [TIME] + MISSING + DELTA + NEVER,
}
METADATA_COLUMNS = [ID, SOURCE, TARGET]


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing required columns: {missing}")


def load_frame(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{label}: file not found: {path}")
    obj = pd.read_pickle(path, compression="infer")
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"{label}: expected DataFrame, got {type(obj).__name__}")
    return obj


def build_partition(
    partition_name: str,
    model_path: Path,
    raw_set_name: str,
    history_path: Path,
) -> dict:
    print(f"\nBuilding {partition_name}")
    model_df = load_frame(model_path, f"{partition_name} Model A partition")
    history_df = load_frame(history_path, f"{partition_name} history features")

    require_columns(
        model_df,
        [ID, SOURCE, TARGET, TIME, *VITALS, *STATIC, *MISSING],
        f"{partition_name} Model A partition",
    )
    require_columns(
        history_df, [ID, TIME, *DELTA, *NEVER],
        f"{partition_name} history features",
    )

    if model_df[[ID, TIME]].isna().any().any():
        raise ValueError(f"{partition_name}: null patient-hour key in Model A data")
    if history_df[[ID, TIME]].isna().any().any():
        raise ValueError(f"{partition_name}: null patient-hour key in history data")

    if model_df.duplicated([ID, TIME]).any():
        raise ValueError(f"{partition_name}: duplicate patient-hour keys in Model A data")
    if history_df.duplicated([ID, TIME]).any():
        raise ValueError(f"{partition_name}: duplicate patient-hour keys in history data")

    # The Set A history file intentionally covers the complete Set A cohort,
    # while each Model A partition contains only one patient-level split.
    # Do not require equal row counts here. The one-to-one left join below
    # selects exactly the history rows belonging to this partition and then
    # verifies that every Model A patient-hour has a matching history row.

    # Explicitly restrict history rows to the correct source cohort.
    expected_source = "A" if raw_set_name == "Set A" else "B"
    source_values = model_df[SOURCE].dropna().astype(str).unique().tolist()
    if source_values != [expected_source]:
        raise ValueError(
            f"{partition_name}: expected source_set={expected_source!r}; "
            f"found {source_values}"
        )

    # Keep the original row order and perform a validated one-to-one left join.
    left = model_df.copy()
    left["_phase29_original_order"] = np.arange(len(left), dtype=np.int64)
    merged = left.merge(
        history_df[[ID, TIME, *DELTA, *NEVER]],
        on=[ID, TIME],
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"{partition_name}: {unmatched} Model A rows did not match history features"
        )

    merged = merged.sort_values(
        "_phase29_original_order", kind="mergesort"
    ).reset_index(drop=True)

    if not np.array_equal(
        merged["_phase29_original_order"].to_numpy(),
        np.arange(len(model_df), dtype=np.int64),
    ):
        raise AssertionError(f"{partition_name}: original row order was not preserved")

    for key in [ID, TIME, TARGET, SOURCE]:
        if not merged[key].reset_index(drop=True).equals(
            model_df[key].reset_index(drop=True)
        ):
            raise AssertionError(f"{partition_name}: {key} changed during join")

    if merged[DELTA + NEVER].isna().all(axis=None):
        raise ValueError(f"{partition_name}: all history features are missing")

    # Validate indicator domains. Delta-t may be NaN before first observation.
    for col in NEVER:
        values = set(merged[col].dropna().unique().tolist())
        if not values.issubset({0, 1}):
            raise ValueError(f"{partition_name}: {col} is not binary: {values}")
        if merged[col].isna().any():
            raise ValueError(f"{partition_name}: {col} unexpectedly contains NaN")

    for col in DELTA:
        finite = merged[col].dropna().to_numpy(dtype=float)
        if finite.size and np.any(finite < 0):
            raise ValueError(f"{partition_name}: negative values found in {col}")

    outputs = {}
    for variant, feature_columns in FEATURE_SETS.items():
        out_dir = OUTPUT_DIR / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        out = merged[METADATA_COLUMNS + feature_columns].copy()

        if len(out) != len(model_df):
            raise AssertionError(f"{partition_name}/{variant}: row count changed")
        if out.duplicated([ID, TIME]).any():
            raise AssertionError(f"{partition_name}/{variant}: duplicate keys created")

        # Verify every column that originates in the original Model A
        # partition. A2 additionally contains 12 columns that do not exist
        # in model_df; those are validated against history_df by the join
        # and by the feature-builder's independent validation report.
        original_feature_columns = [
            c for c in feature_columns if c in model_df.columns
        ]
        original_cols = METADATA_COLUMNS + original_feature_columns
        if not out[original_cols].equals(model_df[original_cols]):
            raise AssertionError(
                f"{partition_name}/{variant}: original feature values changed"
            )

        # Confirm the A2-only columns are present and retain the expected
        # values from the matched measurement-history rows.
        if variant == "A2":
            expected_history = merged[DELTA + NEVER].reset_index(drop=True)
            actual_history = out[DELTA + NEVER].reset_index(drop=True)
            if not actual_history.equals(expected_history):
                raise AssertionError(
                    f"{partition_name}/A2: joined measurement-history values changed"
                )

        output_path = out_dir / f"phase29_{variant}_{partition_name}.pkl.gz"
        out.to_pickle(output_path, compression="gzip")
        outputs[variant] = {
            "file": str(output_path),
            "rows": int(len(out)),
            "patients": int(out[ID].nunique()),
            "feature_count": int(len(feature_columns)),
            "feature_columns": feature_columns,
        }
        print(
            f"  {variant}: {len(out):,} rows, "
            f"{len(feature_columns)} features -> {output_path.name}"
        )

    return {
        "partition": partition_name,
        "source_set": raw_set_name,
        "rows": int(len(model_df)),
        "patients": int(model_df[ID].nunique()),
        "history_join": "one_to_one",
        "unmatched_rows": unmatched,
        "original_row_order_preserved": True,
        "original_keys_target_and_source_preserved": True,
        "outputs": outputs,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for partition_name, model_filename, set_name, history_filename in PARTITIONS:
        results.append(
            build_partition(
                partition_name,
                MODEL_DATA / model_filename,
                set_name,
                FEATURE_DIR / history_filename,
            )
        )

    metadata = {
        "phase": "29.2",
        "purpose": "Construct controlled A0/A1/A2 datasets",
        "feature_definitions": {
            variant: columns for variant, columns in FEATURE_SETS.items()
        },
        "metadata_columns": METADATA_COLUMNS,
        "join_keys": [ID, TIME],
        "join_validation": "one_to_one",
        "original_model_data_modified": False,
        "measurement_history_features_modified": False,
        "previous_phase_outputs_modified": False,
        "imputation_or_scaling_performed": False,
        "partitions": results,
    }
    metadata_path = OUTPUT_DIR / "phase29_dataset_build_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nPHASE 29.2 DATASET CONSTRUCTION COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Metadata: {metadata_path}")
    print("No original data or previous phase outputs were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.2 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
