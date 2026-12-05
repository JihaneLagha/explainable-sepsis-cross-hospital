#!/usr/bin/env python3
"""
Sepsis2019 Phase 29.13
5,000-replicate paired patient bootstrap robustness analysis for E0-E3.

This is a post-hoc uncertainty analysis only:
- loads the frozen Phase 29.11 prediction files;
- verifies their SHA256 hashes against Phase 29.12 metadata;
- preserves patient-level paired resampling across E0-E3;
- does not retrain models, refit calibration, retune thresholds, or modify predictions;
- reports full-cohort point estimates and bootstrap percentile intervals;
- applies Bonferroni simultaneous 95% intervals to the six prespecified
  primary AUPRC comparisons (3 candidates x 2 cohorts).

The Phase 29 experiment specification identifies AUPRC as the primary
discrimination outcome. Normalized PhysioNet utility is retained as a
secondary/optional clinical-utility outcome; it is not silently promoted
to the primary endpoint by this script.

Run from the project root:
    python .\\src\\phase29_13_bootstrap_robustness.py

Optional shorter smoke test:
    python .\\src\\phase29_13_bootstrap_robustness.py --reps 20

Default: 5,000 replicates, seed 42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------
# Project paths and frozen experiment definition
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
PHASE29_DIR = BASE_DIR / "results" / "phase29_measurement_pattern_experiment"
PREDICTION_DIR = PHASE29_DIR / "phase29_11_independent_evaluation"
REFERENCE_BOOTSTRAP_DIR = PHASE29_DIR / "phase29_12_paired_bootstrap"
OUTPUT_DIR = PHASE29_DIR / "phase29_13_bootstrap_robustness"

EXPERIMENTS = [
    "E0_original",
    "E1_cap_24h",
    "E2_cap_72h",
    "E3_cap_p99",
]
REFERENCE = "E0_original"
COMPARISONS = [
    ("E1_cap_24h", "E0_original"),
    ("E2_cap_72h", "E0_original"),
    ("E3_cap_p99", "E0_original"),
]
COHORTS = ["A_internal_test", "B_external_test"]

KEY_COLUMNS = ["patient_id", "ICULOS", "SepsisLabel"]
REQUIRED_COLUMNS = KEY_COLUMNS + [
    "raw_probability",
    "calibrated_probability",
    "raw_predicted_label_frozen_threshold",
    "calibrated_predicted_label_mapped_threshold",
]

METRICS = [
    "AUROC",
    "AUPRC",
    "Brier",
    "normalized_physionet_utility",
    "sensitivity",
    "specificity",
    "precision",
    "F1",
    "septic_patient_detection_rate",
    "nonseptic_patients_with_any_alert_rate",
    "false_alert_episodes_per_100_nonseptic_patient_days",
]

PRIMARY_METRIC = "AUPRC"
PRIMARY_FAMILY_SIZE = len(COMPARISONS) * len(COHORTS)  # six comparisons

# Phase 13 utility parameters, frozen in Phase 29.12 metadata.
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

# Phase 29.12 SHA256 manifest. The script checks all eight files against it.
EXPECTED_INPUT_HASHES = {
    "E0_original_A_internal_test_predictions.pkl.gz":
        "066e403bf976dfb414c546c1d0ebdde76ebfcc6399323cb254a047093c838e75",
    "E1_cap_24h_A_internal_test_predictions.pkl.gz":
        "803b865d15416e6530e6258c2b98a02e799c4b8885fdaa0aa59531daede225c1",
    "E2_cap_72h_A_internal_test_predictions.pkl.gz":
        "55601e1aa3713e46ab6fffa410c978722cbd6982abdf6908b7f9a1b37c43aaa5",
    "E3_cap_p99_A_internal_test_predictions.pkl.gz":
        "7e68ba168115fb1a4273b7e9b096874db2e113fae8389e2dd55f6d515a69f43d",
    "E0_original_B_external_test_predictions.pkl.gz":
        "a5e2583cb12420514e4aa13e0f7509ec8bdfe56e2988d380236ce987f646eaf1",
    "E1_cap_24h_B_external_test_predictions.pkl.gz":
        "bc1999de7441385b327f21867ace6cd3d460de399eac710f36becf153364054f",
    "E2_cap_72h_B_external_test_predictions.pkl.gz":
        "c906626c189201056ecef4e818b1ce282608a58adc5f589e9fe5ac12639dc03e",
    "E3_cap_p99_B_external_test_predictions.pkl.gz":
        "44d4ddc9b98700fad1647b9886f009438887b1277e2bdbb2fd6bf23225347074",
}


def configure_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase29_13")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )
    file_handler = logging.FileHandler(
        output_dir / "phase29_13_run_log.txt", mode="w", encoding="utf-8"
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utility_vectors(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the Phase 13 per-patient utility vectors."""
    labels = np.asarray(labels, dtype=int)
    is_septic = bool(np.any(labels))
    if is_septic:
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
    else:
        t_sepsis = np.inf

    n = len(labels)
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL

    u0 = np.zeros(n, dtype=float)
    u1 = np.zeros(n, dtype=float)

    for t in range(n):
        if t <= t_sepsis + DT_LATE:
            if is_septic:
                if t <= t_sepsis + DT_OPTIMAL:
                    u1[t] = max(m1 * (t - t_sepsis) + b1, U_FP)
                elif t <= t_sepsis + DT_LATE:
                    u1[t] = m2 * (t - t_sepsis) + b2

                if t <= t_sepsis + DT_OPTIMAL:
                    u0[t] = 0.0
                elif t <= t_sepsis + DT_LATE:
                    u0[t] = m3 * (t - t_sepsis) + b3
            else:
                u1[t] = U_FP
                u0[t] = U_TN

    return u0, u1


def count_alert_episodes(binary: np.ndarray) -> int:
    p = np.asarray(binary, dtype=int)
    if len(p) == 0:
        return 0
    return int(np.sum((p == 1) & np.r_[True, p[:-1] == 0]))


def load_cohort(
    cohort: str, logger: logging.Logger
) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, str]]:
    frames: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}

    reference_keys: pd.DataFrame | None = None
    for experiment in EXPERIMENTS:
        filename = f"{experiment}_{cohort}_predictions.pkl.gz"
        path = PREDICTION_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing prediction file: {path}")

        actual_hash = sha256_file(path)
        expected_hash = EXPECTED_INPUT_HASHES.get(filename)
        if expected_hash is None or actual_hash != expected_hash:
            raise ValueError(
                f"SHA256 mismatch for {filename}: "
                f"expected={expected_hash}, actual={actual_hash}. "
                "Do not continue with altered prediction files."
            )
        hashes[filename] = actual_hash

        df = pd.read_pickle(path, compression="gzip").reset_index(drop=True)
        missing = [column for column in REQUIRED_COLUMNS if column not in df]
        if missing:
            raise ValueError(f"{filename}: missing columns {missing}")
        if df[KEY_COLUMNS].isnull().any().any():
            raise ValueError(f"{filename}: null patient/hour/label keys")
        if df.duplicated(["patient_id", "ICULOS"]).any():
            raise ValueError(f"{filename}: duplicate patient-hour keys")
        if not df["SepsisLabel"].isin([0, 1]).all():
            raise ValueError(f"{filename}: SepsisLabel must be binary")

        for column in [
            "raw_probability",
            "calibrated_probability",
        ]:
            values = pd.to_numeric(df[column], errors="coerce").to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"{filename}: non-finite {column}")
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f"{filename}: {column} outside [0, 1]")

        for column in [
            "raw_predicted_label_frozen_threshold",
            "calibrated_predicted_label_mapped_threshold",
        ]:
            if not df[column].isin([0, 1]).all():
                raise ValueError(f"{filename}: {column} must be binary")

        df = df.sort_values(
            ["patient_id", "ICULOS"], kind="stable"
        ).reset_index(drop=True)

        keys = df[KEY_COLUMNS].reset_index(drop=True)
        if reference_keys is None:
            reference_keys = keys
        elif not keys.equals(reference_keys):
            raise ValueError(
                f"{cohort}/{experiment}: patient-hour keys or labels "
                "do not align exactly with E0_original"
            )

        frames[experiment] = df
        logger.info(
            "%s | %s: %d rows, %d patients, SHA256 verified",
            cohort, experiment, len(df), df["patient_id"].nunique()
        )

    assert reference_keys is not None
    patient_ids = reference_keys["patient_id"].drop_duplicates().tolist()

    # Build one cache entry per patient. Repeated sampled IDs are retained
    # during bootstrap resampling, representing multiplicity correctly.
    grouped = {
        experiment: {
            patient_id: group.reset_index(drop=True)
            for patient_id, group in frame.groupby("patient_id", sort=False)
        }
        for experiment, frame in frames.items()
    }

    cache: dict[str, dict[str, Any]] = {}
    for patient_id in patient_ids:
        ref = grouped[REFERENCE][patient_id]
        labels = ref["SepsisLabel"].to_numpy(dtype=int)
        u0, u1 = utility_vectors(labels)
        is_septic = bool(np.any(labels))

        best_prediction = np.zeros(len(labels), dtype=int)
        if is_septic:
            t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
            start = max(0, t_sepsis + DT_EARLY)
            end = min(t_sepsis + DT_LATE + 1, len(labels))
            best_prediction[start:end] = 1

        inaction = float(u0.sum())
        best = float(np.where(best_prediction == 1, u1, u0).sum())

        patient: dict[str, Any] = {
            "labels": labels,
            "u0": u0,
            "u1": u1,
            "inaction": inaction,
            "best": best,
            "hours": len(labels),
            "septic": is_septic,
            "experiments": {},
        }

        for experiment in EXPERIMENTS:
            group = grouped[experiment][patient_id]
            exp_labels = group["SepsisLabel"].to_numpy(dtype=int)
            if not np.array_equal(labels, exp_labels):
                raise ValueError(
                    f"{cohort}/{experiment}/{patient_id}: label mismatch"
                )

            raw = group["raw_probability"].to_numpy(dtype=float)
            calibrated = group["calibrated_probability"].to_numpy(dtype=float)
            binary = group[
                "raw_predicted_label_frozen_threshold"
            ].to_numpy(dtype=int)

            if not np.array_equal(
                binary,
                group["calibrated_predicted_label_mapped_threshold"].to_numpy(
                    dtype=int
                ),
            ):
                raise ValueError(
                    f"{cohort}/{experiment}/{patient_id}: raw and mapped "
                    "calibrated binary decisions are not preserved"
                )

            observed_patient_utility = float(
                np.where(binary == 1, u1, u0).sum()
            )
            utility_delta = observed_patient_utility - inaction

            if is_septic:
                detected = bool(np.any((labels == 1) & (binary == 1)))
                any_alert = False
                episodes = 0
            else:
                detected = False
                any_alert = bool(np.any(binary == 1))
                episodes = count_alert_episodes(binary)

            patient["experiments"][experiment] = {
                "raw_probability": raw,
                "calibrated_probability": calibrated,
                "binary": binary,
                "utility_delta": utility_delta,
                "detected": detected,
                "any_alert": any_alert,
                "episodes": episodes,
            }

        cache[patient_id] = patient

    if len(cache) != len(patient_ids):
        raise AssertionError("Patient cache count mismatch")

    logger.info(
        "%s: alignment PASS; %d patients; %d rows",
        cohort, len(patient_ids), len(reference_keys)
    )
    return cache, patient_ids, hashes


def calculate_metrics(
    sampled_ids: list[str],
    cache: dict[str, dict[str, Any]],
    experiment: str,
) -> dict[str, float]:
    labels_parts: list[np.ndarray] = []
    raw_parts: list[np.ndarray] = []
    calibrated_parts: list[np.ndarray] = []
    binary_parts: list[np.ndarray] = []

    tp = fp = tn = fn = 0
    inaction = best = observed = 0.0
    septic_detected: list[int] = []
    nonseptic_alerted: list[int] = []
    false_episodes = 0
    nonseptic_hours = 0

    for patient_id in sampled_ids:
        patient = cache[patient_id]
        result = patient["experiments"][experiment]

        labels_parts.append(patient["labels"])
        raw_parts.append(result["raw_probability"])
        calibrated_parts.append(result["calibrated_probability"])
        binary_parts.append(result["binary"])

        binary = result["binary"]
        y = patient["labels"]
        tp += int(np.sum((y == 1) & (binary == 1)))
        fp += int(np.sum((y == 0) & (binary == 1)))
        tn += int(np.sum((y == 0) & (binary == 0)))
        fn += int(np.sum((y == 1) & (binary == 0)))

        inaction += patient["inaction"]
        best += patient["best"]
        observed += patient["inaction"] + result["utility_delta"]

        if patient["septic"]:
            septic_detected.append(int(result["detected"]))
        else:
            nonseptic_alerted.append(int(result["any_alert"]))
            false_episodes += result["episodes"]
            nonseptic_hours += patient["hours"]

    labels = np.concatenate(labels_parts)
    raw = np.concatenate(raw_parts)
    calibrated = np.concatenate(calibrated_parts)

    if np.unique(labels).size != 2:
        raise ValueError("Bootstrap sample contains only one label class")

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = float(f1_score(labels, np.concatenate(binary_parts), zero_division=0))

    denominator = best - inaction
    if denominator <= 0:
        raise ValueError("Invalid bootstrap utility normalization denominator")

    nonseptic_days = nonseptic_hours / 24.0

    return {
        "AUROC": float(roc_auc_score(labels, raw)),
        "AUPRC": float(average_precision_score(labels, raw)),
        "Brier": float(np.mean((calibrated - labels) ** 2)),
        "normalized_physionet_utility": float(
            (observed - inaction) / denominator
        ),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "F1": float(f1),
        "septic_patient_detection_rate": float(np.mean(septic_detected)),
        "nonseptic_patients_with_any_alert_rate": float(
            np.mean(nonseptic_alerted)
        ),
        "false_alert_episodes_per_100_nonseptic_patient_days": float(
            false_episodes / nonseptic_days * 100.0
        ),
    }


def run_cohort(
    cohort: str,
    cache: dict[str, dict[str, Any]],
    patient_ids: list[str],
    reps: int,
    seed: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    logger.info("=" * 76)
    logger.info("BOOTSTRAP ROBUSTNESS: %s", cohort)
    logger.info("Patients: %d | Replicates: %d | Seed: %d", len(patient_ids), reps, seed)

    # Full-cohort point estimates; do not substitute bootstrap means.
    point_rows = []
    for experiment in EXPERIMENTS:
        metrics = calculate_metrics(patient_ids, cache, experiment)
        point_rows.append({
            "cohort": cohort,
            "experiment": experiment,
            "patient_count": len(patient_ids),
            "row_count": sum(cache[pid]["hours"] for pid in patient_ids),
            **metrics,
        })
        logger.info(
            "%s: AUROC=%.6f AUPRC=%.6f utility=%.6f",
            experiment,
            metrics["AUROC"],
            metrics["AUPRC"],
            metrics["normalized_physionet_utility"],
        )
    point_df = pd.DataFrame(point_rows).set_index("experiment", drop=False)

    rng = np.random.default_rng(seed)
    bootstrap_rows: list[dict[str, Any]] = []
    attempts = 0
    completed = 0
    max_attempts = int(np.ceil(reps * 1.10)) + 20

    while completed < reps:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"{cohort}: only completed {completed}/{reps} valid replicates"
            )

        sampled_ids = rng.choice(
            patient_ids, size=len(patient_ids), replace=True
        ).tolist()

        replicate_metrics: dict[str, dict[str, float]] = {}
        try:
            for experiment in EXPERIMENTS:
                replicate_metrics[experiment] = calculate_metrics(
                    sampled_ids, cache, experiment
                )
        except ValueError as exc:
            # As in Phase 29.12, reject a replicate if it has only one
            # outcome class or an invalid utility denominator.
            logger.warning("%s: rejected bootstrap attempt %d: %s", cohort, attempts, exc)
            continue

        row: dict[str, Any] = {
            "cohort": cohort,
            "bootstrap_rep": completed + 1,
            "attempt": attempts,
        }
        for experiment in EXPERIMENTS:
            for metric, value in replicate_metrics[experiment].items():
                row[f"{experiment}__{metric}"] = value

        for candidate, reference in COMPARISONS:
            for metric in METRICS:
                row[f"{candidate}_minus_{reference}__{metric}"] = (
                    replicate_metrics[candidate][metric]
                    - replicate_metrics[reference][metric]
                )

        bootstrap_rows.append(row)
        completed += 1
        if completed == 1 or completed % 100 == 0 or completed == reps:
            logger.info("%s: completed %d/%d replicates", cohort, completed, reps)

    bootstrap_df = pd.DataFrame(bootstrap_rows)

    # Per-experiment percentile 95% CIs for descriptive reporting.
    model_ci_rows = []
    for experiment in EXPERIMENTS:
        for metric in METRICS:
            values = bootstrap_df[f"{experiment}__{metric}"].to_numpy(dtype=float)
            point = float(point_df.loc[experiment, metric])
            model_ci_rows.append({
                "cohort": cohort,
                "experiment": experiment,
                "metric": metric,
                "point_estimate": point,
                "bootstrap_mean": float(np.mean(values)),
                "ci_2_5_percent": float(np.quantile(values, 0.025)),
                "ci_97_5_percent": float(np.quantile(values, 0.975)),
                "bootstrap_replicates": len(values),
                "interval_status": "nominal 95% percentile CI",
            })

    # Paired candidate-minus-E0 intervals. AUPRC gets simultaneous
    # Bonferroni intervals across the six prespecified cohort/comparison
    # tests; all other metrics retain nominal 95% exploratory intervals.
    paired_rows = []
    for candidate, reference in COMPARISONS:
        for metric in METRICS:
            column = f"{candidate}_minus_{reference}__{metric}"
            values = bootstrap_df[column].to_numpy(dtype=float)
            point_difference = float(
                point_df.loc[candidate, metric] - point_df.loc[reference, metric]
            )

            if metric == PRIMARY_METRIC:
                alpha_each = 0.05 / PRIMARY_FAMILY_SIZE
                low_q = alpha_each / 2.0
                high_q = 1.0 - alpha_each / 2.0
                low = float(np.quantile(values, low_q))
                high = float(np.quantile(values, high_q))
                interval_status = (
                    f"Bonferroni simultaneous 95% family-wise CI; "
                    f"family size={PRIMARY_FAMILY_SIZE}"
                )
                excludes_zero = bool(low > 0 or high < 0)
            else:
                low = float(np.quantile(values, 0.025))
                high = float(np.quantile(values, 0.975))
                interval_status = "nominal 95% percentile CI; exploratory"
                excludes_zero = bool(low > 0 or high < 0)

            paired_rows.append({
                "cohort": cohort,
                "comparison": f"{candidate} minus {reference}",
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "point_estimate_difference": point_difference,
                "bootstrap_mean_difference": float(np.mean(values)),
                "ci_lower": low,
                "ci_upper": high,
                "ci_excludes_zero": excludes_zero,
                "interval_status": interval_status,
                "bootstrap_replicates": len(values),
            })

    return (
        point_df.reset_index(drop=True),
        bootstrap_df,
        pd.DataFrame(model_ci_rows),
        pd.DataFrame(paired_rows),
        attempts,
    )


def compare_phase29_12(primary: pd.DataFrame, logger: logging.Logger) -> dict[str, Any]:
    """Check full-cohort point estimates against the previous Phase 29.12 run."""
    reference_file = REFERENCE_BOOTSTRAP_DIR / "phase29_12_primary_metrics.csv"
    if not reference_file.is_file():
        logger.warning("Phase 29.12 primary metrics file not found; skipped point-estimate check")
        return {"reference_file_found": False, "point_estimates_match": None}

    old = pd.read_csv(reference_file)
    required = {"cohort", "experiment"}
    if not required.issubset(old.columns):
        logger.warning("Phase 29.12 primary metrics schema unexpected; skipped point-estimate check")
        return {"reference_file_found": True, "point_estimates_match": None}

    merged = primary.merge(
        old,
        on=["cohort", "experiment"],
        suffixes=("_new", "_old"),
        how="inner",
    )
    checks: dict[str, bool] = {}
    for metric in ["AUROC", "AUPRC", "Brier", "normalized_physionet_utility"]:
        new_col = f"{metric}_new"
        old_col = f"{metric}_old"
        if new_col in merged.columns and old_col in merged.columns:
            checks[metric] = bool(
                np.allclose(
                    merged[new_col].to_numpy(dtype=float),
                    merged[old_col].to_numpy(dtype=float),
                    rtol=0.0,
                    atol=1e-10,
                    equal_nan=True,
                )
            )

    passed = bool(checks) and all(checks.values())
    if checks:
        logger.info("Phase 29.12 full-cohort point-estimate reproduction: %s", checks)
    return {
        "reference_file_found": True,
        "metric_checks": checks,
        "point_estimates_match": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.reps < 20:
        parser.error("--reps must be at least 20")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    start_time = time.time()
    logger = configure_logging(OUTPUT_DIR)
    logger.info("PHASE 29.13 — PAIRED PATIENT BOOTSTRAP ROBUSTNESS")
    logger.info("Replicates=%d | seed=%d", args.reps, args.seed)
    logger.info("Project root: %s", BASE_DIR)

    # Confirm the Phase 29.12 manifest exists and agrees with the frozen
    # hashes embedded in this script.
    metadata_path = REFERENCE_BOOTSTRAP_DIR / "phase29_12_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing Phase 29.12 metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        phase29_12_metadata = json.load(handle)

    manifest = phase29_12_metadata.get("input_sha256", {})
    if manifest != EXPECTED_INPUT_HASHES:
        raise ValueError(
            "The embedded Phase 29.12 input hash manifest does not match "
            "phase29_12_metadata.json. Review the inputs before proceeding."
        )

    all_points = []
    all_bootstraps = []
    all_model_ci = []
    all_paired = []
    cohort_metadata: dict[str, Any] = {}
    input_hashes: dict[str, str] = {}

    for cohort in COHORTS:
        logger.info("Loading %s", cohort)
        cache, patient_ids, hashes = load_cohort(cohort, logger)
        input_hashes.update(hashes)

        points, bootstrap, model_ci, paired, attempts = run_cohort(
            cohort, cache, patient_ids, args.reps, args.seed, logger
        )
        all_points.append(points)
        all_bootstraps.append(bootstrap)
        all_model_ci.append(model_ci)
        all_paired.append(paired)

        cohort_metadata[cohort] = {
            "patients": len(patient_ids),
            "rows": int(sum(cache[pid]["hours"] for pid in patient_ids)),
            "bootstrap_requested": args.reps,
            "bootstrap_completed": len(bootstrap),
            "bootstrap_attempts": attempts,
            "alignment_passed": True,
            "binary_decisions_preserved": True,
        }

    primary = pd.concat(all_points, ignore_index=True)
    bootstrap_all = pd.concat(all_bootstraps, ignore_index=True)
    model_ci_all = pd.concat(all_model_ci, ignore_index=True)
    paired_all = pd.concat(all_paired, ignore_index=True)

    # Output files are new Phase 29.13 artifacts; Phase 29.12 files remain untouched.
    primary.to_csv(OUTPUT_DIR / "phase29_13_primary_metrics.csv", index=False)
    bootstrap_all.to_csv(
        OUTPUT_DIR / "phase29_13_bootstrap_replicates.csv", index=False
    )
    model_ci_all.to_csv(OUTPUT_DIR / "phase29_13_model_ci.csv", index=False)
    paired_all.to_csv(
        OUTPUT_DIR / "phase29_13_paired_comparisons.csv", index=False
    )

    reproduction = compare_phase29_12(primary, logger)

    metadata = {
        "phase": "29.13",
        "purpose": "5,000-replicate paired patient-level bootstrap robustness analysis of frozen E0-E3 predictions",
        "bootstrap_unit": "patient",
        "paired_comparison": True,
        "bootstrap_replicates_requested": args.reps,
        "random_seed": args.seed,
        "confidence_interval": "Percentile intervals",
        "secondary_interval_quantiles": [0.025, 0.975],
        "primary_endpoint": PRIMARY_METRIC,
        "primary_comparisons": [
            f"{candidate} minus {reference}"
            for candidate, reference in COMPARISONS
        ],
        "primary_family_size": PRIMARY_FAMILY_SIZE,
        "primary_multiplicity_method": (
            "Bonferroni simultaneous 95% percentile confidence intervals; "
            "per-comparison alpha=0.05/6"
        ),
        "secondary_metrics": [metric for metric in METRICS if metric != PRIMARY_METRIC],
        "secondary_interval_policy": (
            "Nominal 95% percentile intervals; exploratory and not multiplicity-adjusted"
        ),
        "comparisons": [
            f"{candidate} minus {reference}"
            for candidate, reference in COMPARISONS
        ],
        "metrics": METRICS,
        "probability_policy": {
            "AUROC": "raw_probability",
            "AUPRC": "raw_probability",
            "Brier": "calibrated_probability",
            "threshold_metrics": "frozen raw-threshold predictions",
            "utility": "Phase 13 utility implementation",
        },
        "utility_parameters": {
            "dt_early": DT_EARLY,
            "dt_optimal": DT_OPTIMAL,
            "dt_late": DT_LATE,
            "max_u_tp": MAX_U_TP,
            "min_u_fn": MIN_U_FN,
            "u_fp": U_FP,
            "u_tn": U_TN,
        },
        "models_retrained": False,
        "calibration_refitted": False,
        "thresholds_retuned": False,
        "test_cohorts_used_for_selection": False,
        "predictions_modified": False,
        "input_sha256": input_hashes,
        "phase29_12_point_estimate_reproduction": reproduction,
        "cohorts": cohort_metadata,
        "external_cohort_limitation": (
            "Set B was previously analysed in Phases 19-27; this is further "
            "external evaluation, not untouched confirmatory validation."
        ),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "outputs": [
            "phase29_13_primary_metrics.csv",
            "phase29_13_bootstrap_replicates.csv",
            "phase29_13_model_ci.csv",
            "phase29_13_paired_comparisons.csv",
            "phase29_13_metadata.json",
            "phase29_13_run_log.txt",
        ],
    }

    with (OUTPUT_DIR / "phase29_13_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2)

    logger.info("=" * 76)
    logger.info("PHASE 29.13 COMPLETED SUCCESSFULLY")
    logger.info("Output directory: %s", OUTPUT_DIR)
    logger.info("Elapsed seconds: %.2f", time.time() - start_time)
    logger.info(
        "Primary AUPRC comparisons use Bonferroni simultaneous 95%% intervals "
        "across six prespecified comparisons."
    )
    logger.info(
        "No model, calibration mapping, threshold, or prediction was modified."
    )

    print("\nPRIMARY AUPRC COMPARISONS")
    print(
        paired_all.loc[paired_all["metric"] == PRIMARY_METRIC, [
            "cohort", "comparison", "point_estimate_difference",
            "ci_lower", "ci_upper", "ci_excludes_zero", "interval_status"
        ]].to_string(index=False)
    )
    print(f"\nOutputs: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("PHASE 29.13 FAILED")
        raise
