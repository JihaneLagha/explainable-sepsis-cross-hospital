#!/usr/bin/env python3
"""
Phase 29.8: finalize publication tables without changing original experiments.

Reads existing Phase 29 external evaluation and paired-bootstrap outputs.
Writes publication-only copies under:
results/phase29_measurement_pattern_experiment/publication/

No models are fitted, no thresholds are selected, and no bootstrap samples
are generated. Original source files are read-only inputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PHASE29_DIRNAME = "phase29_measurement_pattern_experiment"
EXPECTED_VARIANTS = ["A0", "A1", "A2"]
PAIR_DEFINITIONS = {
    "A1 minus A0": ("A1", "A0"),
    "A2 minus A0": ("A2", "A0"),
    "A2 minus A1": ("A2", "A1"),
}
EXPECTED_METRICS = [
    "AUROC",
    "AUPRC",
    "normalized_physionet_utility",
    "sensitivity",
    "specificity",
    "precision",
    "septic_patient_detection_rate",
    "nonseptic_patients_with_any_alert_rate",
    "false_alert_episodes_per_100_nonseptic_patient_days",
]
BOOTSTRAP_REPLICATES = 500
RANDOM_SEED = 42
ATOL = 1e-10


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_csv(path: Path, required_columns: list[str]) -> pd.DataFrame:
    require(path.is_file(), f"Required input file is missing: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(required_columns) - set(frame.columns))
    require(not missing, f"{path.name} is missing columns: {missing}")
    require(not frame.empty, f"{path.name} is empty")
    return frame


def load_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"Required input file is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    require(isinstance(data, dict), f"{path.name} must contain a JSON object")
    return data


def numeric(series: pd.Series, description: str) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    require(np.isfinite(values).all(), f"Non-finite values found in {description}")
    return values


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    phase29 = project_root / "results" / PHASE29_DIRNAME

    external_dir = phase29 / "external_evaluation"
    bootstrap_dir = phase29 / "external_bootstrap"
    publication_dir = phase29 / "publication"
    publication_dir.mkdir(parents=True, exist_ok=True)

    external_csv_path = external_dir / "phase29_external_test_model_comparison.csv"
    bootstrap_summary_path = bootstrap_dir / "phase29_external_bootstrap_95CI_summary.csv"
    bootstrap_replicates_path = bootstrap_dir / "phase29_external_bootstrap_replicates.csv"
    external_metadata_path = external_dir / "phase29_external_evaluation_metadata.json"
    bootstrap_metadata_path = bootstrap_dir / "phase29_external_bootstrap_metadata.json"

    print("Loading original Phase 29 outputs...")
    external = load_csv(
        external_csv_path,
        [
            "variant", "feature_count", "cohort", "patients", "rows",
            "frozen_validation_threshold", "AUROC", "AUPRC", "Brier",
            "normalized_physionet_utility", "sensitivity", "specificity",
            "precision", "F1",
        ],
    )
    summary = load_csv(
        bootstrap_summary_path,
        [
            "variant", "metric", "point_estimate", "bootstrap_mean",
            "ci_2_5_percent", "ci_97_5_percent", "bootstrap_replicates",
        ],
    )
    replicates = load_csv(
        bootstrap_replicates_path, ["replicate", "variant", "metric", "value"]
    )
    external_metadata = load_json(external_metadata_path)
    bootstrap_metadata = load_json(bootstrap_metadata_path)

    # Validate external model table.
    require(
        set(external["variant"].astype(str)) == set(EXPECTED_VARIANTS),
        "External evaluation CSV does not contain exactly A0, A1 and A2.",
    )
    require(len(external) == 3, "Expected exactly three external model rows.")
    require(
        external["cohort"].astype(str).eq("B_external_test").all(),
        "Unexpected cohort label in external evaluation CSV.",
    )
    require(
        pd.to_numeric(external["patients"], errors="coerce").eq(20000).all(),
        "Unexpected Hospital B patient count; expected 20,000.",
    )

    # Validate bootstrap metadata and long-form replicate structure.
    require(
        int(bootstrap_metadata.get("bootstrap_replicates_requested", -1))
        == BOOTSTRAP_REPLICATES,
        "Bootstrap metadata does not request 500 replicates.",
    )
    require(
        int(bootstrap_metadata.get("bootstrap_replicates_completed", -1))
        == BOOTSTRAP_REPLICATES,
        "Bootstrap metadata does not confirm 500 completed replicates.",
    )
    require(
        bootstrap_metadata.get("paired_model_comparison") is True,
        "Bootstrap metadata does not confirm paired model comparison.",
    )
    require(
        bootstrap_metadata.get("models_refitted") is False
        and bootstrap_metadata.get("thresholds_retuned") is False,
        "Bootstrap metadata indicates model refitting or threshold retuning.",
    )

    replicates["replicate"] = pd.to_numeric(replicates["replicate"], errors="raise").astype(int)
    replicates["value"] = pd.to_numeric(replicates["value"], errors="coerce")
    require(np.isfinite(replicates["value"].to_numpy(dtype=float)).all(),
            "Bootstrap replicate file contains non-finite values.")

    expected_rep_ids = set(range(1, BOOTSTRAP_REPLICATES + 1))
    observed_rep_ids = set(replicates["replicate"].unique().tolist())
    require(
        observed_rep_ids == expected_rep_ids,
        "Replicate IDs are not exactly 1 through 500.",
    )

    expected_boot_variants = set(EXPECTED_VARIANTS) | set(PAIR_DEFINITIONS)
    require(
        set(replicates["variant"].astype(str)) == expected_boot_variants,
        "Bootstrap replicate file has unexpected or missing variant groups.",
    )
    require(
        set(replicates["metric"].astype(str)) == set(EXPECTED_METRICS),
        "Bootstrap replicate file has unexpected or missing metrics.",
    )

    duplicate_keys = replicates.duplicated(["replicate", "variant", "metric"])
    require(not duplicate_keys.any(), "Duplicate replicate/variant/metric rows found.")

    counts = replicates.groupby(["variant", "metric"]).size()
    require(
        len(counts) == len(expected_boot_variants) * len(EXPECTED_METRICS)
        and counts.eq(BOOTSTRAP_REPLICATES).all(),
        "Each variant/metric group must contain exactly 500 replicates.",
    )

    # Pivot into replicate x metric matrices for direct paired validation.
    pivot = replicates.pivot(
        index="replicate", columns=["variant", "metric"], values="value"
    ).sort_index()

    # Validate the saved pairwise replicate values against paired model differences.
    pair_validation = []
    for pair_name, (left_variant, right_variant) in PAIR_DEFINITIONS.items():
        for metric in EXPECTED_METRICS:
            left = pivot[(left_variant, metric)].to_numpy(dtype=float)
            right = pivot[(right_variant, metric)].to_numpy(dtype=float)
            saved_pair = pivot[(pair_name, metric)].to_numpy(dtype=float)
            calculated_pair = left - right
            max_abs_error = float(np.max(np.abs(saved_pair - calculated_pair)))
            require(
                np.allclose(saved_pair, calculated_pair, rtol=0.0, atol=ATOL),
                f"Saved paired replicates do not equal {left_variant} - "
                f"{right_variant} for {metric}; max error={max_abs_error}.",
            )
            pair_validation.append({
                "comparison": pair_name,
                "metric": metric,
                "replicates_checked": BOOTSTRAP_REPLICATES,
                "max_absolute_difference_error": max_abs_error,
                "paired_replicates_verified": True,
            })

    # Validate the bootstrap summary structure.
    summary["bootstrap_replicates"] = pd.to_numeric(
        summary["bootstrap_replicates"], errors="raise"
    ).astype(int)
    require(
        summary["bootstrap_replicates"].eq(BOOTSTRAP_REPLICATES).all(),
        "Bootstrap summary has a replicate count other than 500.",
    )

    # Build a clean copy of the model-level external table.
    external_publication = external.copy()
    external_publication = external_publication.sort_values(
        "variant", key=lambda s: s.map({v: i for i, v in enumerate(EXPECTED_VARIANTS)})
    ).reset_index(drop=True)

    # Verify model-level point estimates for metrics common to both source tables.
    common_metrics = [
        "AUROC", "AUPRC", "normalized_physionet_utility",
        "sensitivity", "specificity", "precision",
    ]
    model_summary_rows = summary[summary["variant"].isin(EXPECTED_VARIANTS)]
    for variant in EXPECTED_VARIANTS:
        for metric in common_metrics:
            row = model_summary_rows[
                (model_summary_rows["variant"] == variant)
                & (model_summary_rows["metric"] == metric)
            ]
            require(len(row) == 1, f"Missing/duplicate bootstrap summary row: {variant}/{metric}")
            external_value = float(
                external.loc[external["variant"] == variant, metric].iloc[0]
            )
            summary_value = float(row["point_estimate"].iloc[0])
            require(
                np.isclose(external_value, summary_value, rtol=0.0, atol=1e-8),
                f"External point estimate mismatch for {variant}/{metric}: "
                f"external={external_value}, bootstrap summary={summary_value}.",
            )

    # Build paired comparison table from original full-cohort model point estimates
    # and independently verified paired bootstrap replicate distributions.
    paired_rows = []
    for pair_name, (left_variant, right_variant) in PAIR_DEFINITIONS.items():
        for metric in EXPECTED_METRICS:
            left_row = model_summary_rows[
                (model_summary_rows["variant"] == left_variant)
                & (model_summary_rows["metric"] == metric)
            ]
            right_row = model_summary_rows[
                (model_summary_rows["variant"] == right_variant)
                & (model_summary_rows["metric"] == metric)
            ]
            saved_pair_summary = summary[
                (summary["variant"] == pair_name) & (summary["metric"] == metric)
            ]
            require(
                len(left_row) == len(right_row) == len(saved_pair_summary) == 1,
                f"Missing/duplicate summary row for {pair_name}/{metric}.",
            )

            # Full-cohort point estimate comes from the original model-level
            # full-cohort point estimates, not from the bootstrap mean.
            point_difference = (
                float(left_row["point_estimate"].iloc[0])
                - float(right_row["point_estimate"].iloc[0])
            )

            # The original saved pairwise replicate vector is used after the
            # independent paired-difference equality check above.
            distribution = pivot[(pair_name, metric)].to_numpy(dtype=float)
            bootstrap_mean = float(np.mean(distribution))
            ci_low, ci_high = np.quantile(distribution, [0.025, 0.975], method="linear")

            saved = saved_pair_summary.iloc[0]
            saved_mean = float(saved["bootstrap_mean"])
            saved_low = float(saved["ci_2_5_percent"])
            saved_high = float(saved["ci_97_5_percent"])

            mean_match = bool(np.isclose(bootstrap_mean, saved_mean, rtol=0.0, atol=1e-10))
            low_match = bool(np.isclose(ci_low, saved_low, rtol=0.0, atol=1e-10))
            high_match = bool(np.isclose(ci_high, saved_high, rtol=0.0, atol=1e-10))
            require(
                mean_match and low_match and high_match,
                f"Recomputed bootstrap summary mismatch for {pair_name}/{metric}.",
            )

            paired_rows.append({
                "comparison": pair_name,
                "metric": metric,
                "point_estimate_difference": point_difference,
                "bootstrap_mean_difference": bootstrap_mean,
                "ci_2_5_percent": float(ci_low),
                "ci_97_5_percent": float(ci_high),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "paired_replicates_verified": True,
                "original_bootstrap_summary_matches": True,
            })

    paired_publication = pd.DataFrame(paired_rows)

    # Corrected publication-only external metadata; original JSON remains untouched.
    corrected_external_metadata = dict(external_metadata)
    corrected_external_metadata["phase"] = "29.5"
    corrected_external_metadata["hospital_B_loaded_or_evaluated"] = True
    corrected_external_metadata["models_loaded_from"] = (
        "results/phase29_measurement_pattern_experiment/training"
    )
    corrected_external_metadata["thresholds_loaded_from"] = (
        "results/phase29_measurement_pattern_experiment/training/"
        "phase29_validation_model_comparison.csv"
    )
    corrected_external_metadata["results_file"] = (
        "results/phase29_measurement_pattern_experiment/external_evaluation/"
        "phase29_external_test_model_comparison.csv"
    )
    corrected_external_metadata["metadata_correction_note"] = (
        "Publication copy corrected to Phase 29.5 and Hospital B evaluated=true. "
        "Original execution metadata was preserved unchanged."
    )

    publication_metadata = {
        "phase": "29.8",
        "purpose": "Publication table finalization and independent bootstrap verification",
        "source_cohort": "B_external_test",
        "variants": EXPECTED_VARIANTS,
        "paired_comparisons": list(PAIR_DEFINITIONS.keys()),
        "bootstrap_unit": bootstrap_metadata.get("bootstrap_unit"),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "random_seed": bootstrap_metadata.get("random_seed"),
        "confidence_interval": "percentile 95% CI; linear quantiles",
        "models_refitted": False,
        "thresholds_retuned": False,
        "new_bootstrap_sampling_performed": False,
        "original_experimental_outputs_modified": False,
        "delta_t_implementation": (
            "Uncapped elapsed time; pre-first-observation values remain NaN; "
            "separate never-observed indicators are included."
        ),
        "known_protocol_deviation": (
            "The originally proposed validation-selected delta-t cap was not implemented."
        ),
        "incomplete_analyses": [
            "Dedicated calibration plots/intercept/slope were not present in supplied Phase 29 outputs.",
            "Outcome-stratified monitoring-density performance analysis was not completed."
        ],
        "source_files": {
            "external_model_comparison": (
                "external_evaluation/phase29_external_test_model_comparison.csv"
            ),
            "bootstrap_summary": (
                "external_bootstrap/phase29_external_bootstrap_95CI_summary.csv"
            ),
            "bootstrap_replicates": (
                "external_bootstrap/phase29_external_bootstrap_replicates.csv"
            ),
            "external_evaluation_metadata": (
                "external_evaluation/phase29_external_evaluation_metadata.json"
            ),
        },
        "outputs": [
            "phase29_external_model_comparison.csv",
            "phase29_external_paired_comparison.csv",
            "phase29_external_evaluation_metadata.json",
            "phase29_publication_metadata.json",
            "phase29_08_validation_report.json",
        ],
    }

    validation_report = {
        "phase": "29.8",
        "status": "PASS",
        "checks": {
            "external_cohort_is_B_external_test": True,
            "external_patient_count_is_20000": True,
            "bootstrap_replicates_are_1_to_500": True,
            "all_variant_metric_groups_have_500_replicates": True,
            "all_pairwise_replicates_match_paired_model_differences": True,
            "model_point_estimates_match_external_evaluation_table": True,
            "pairwise_bootstrap_means_and_intervals_reproduced": True,
            "external_metadata_corrected_in_publication_copy": True,
            "original_inputs_modified": False,
        },
        "bootstrap_group_counts": {
            f"{variant} | {metric}": int(count)
            for (variant, metric), count in counts.items()
        },
        "pairwise_replicate_validation": pair_validation,
        "pairwise_comparisons_written": len(paired_publication),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "notes": [
            "Pairwise full-cohort point estimates are calculated as differences "
            "between the original model-level full-cohort point estimates.",
            "Pairwise confidence intervals are recomputed from the saved paired "
            "replicate differences.",
            "Original Phase 29 source files were read only and were not overwritten.",
        ],
    }

    # Write publication-only outputs.
    external_publication.to_csv(
        publication_dir / "phase29_external_model_comparison.csv", index=False
    )
    paired_publication.to_csv(
        publication_dir / "phase29_external_paired_comparison.csv", index=False
    )

    with (publication_dir / "phase29_external_evaluation_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(corrected_external_metadata, handle, indent=2, ensure_ascii=False)

    with (publication_dir / "phase29_publication_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(publication_metadata, handle, indent=2, ensure_ascii=False)

    with (publication_dir / "phase29_08_validation_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(validation_report, handle, indent=2, ensure_ascii=False)

    print("\nPHASE 29.8 PUBLICATION FINALIZATION PASSED")
    print(f"Output directory: {publication_dir}")
    print(f"Paired comparison rows: {len(paired_publication)}")
    print(f"Paired bootstrap replicates verified: {BOOTSTRAP_REPLICATES}")
    print("Original experimental inputs were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nPHASE 29.8 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
