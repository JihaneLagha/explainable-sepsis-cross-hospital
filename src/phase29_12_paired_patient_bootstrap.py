from pathlib import Path
from collections import OrderedDict
import hashlib
import json
import logging
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

# =============================================================================
# PHASE 29.12 — PAIRED PATIENT-LEVEL BOOTSTRAP
# =============================================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PRED_DIR = (
    BASE_DIR / "results" / "phase29_measurement_pattern_experiment"
    / "phase29_11_independent_evaluation"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "phase29_measurement_pattern_experiment"
    / "phase29_12_paired_bootstrap"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAP_REPS = 500
MAX_ATTEMPTS = 550

EXPERIMENTS = [
    "E0_original",
    "E1_cap_24h",
    "E2_cap_72h",
    "E3_cap_p99",
]

COHORTS = [
    "A_internal_test",
    "B_external_test",
]

COMPARISONS = [
    ("E1_cap_24h", "E0_original"),
    ("E2_cap_72h", "E0_original"),
    ("E3_cap_p99", "E0_original"),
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

KEY_COLUMNS = ["patient_id", "ICULOS", "SepsisLabel"]

REQUIRED_COLUMNS = KEY_COLUMNS + [
    "raw_probability",
    "calibrated_probability",
    "raw_predicted_label_frozen_threshold",
    "calibrated_predicted_label_mapped_threshold",
]

# Phase 13 utility parameters, inherited unchanged.
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            OUTPUT_DIR / "phase29_12_run_log.txt",
            mode="w",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("phase29_12")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utility_vectors(labels):
    """Reproduce the Phase 13 per-patient utility vectors."""

    labels = np.asarray(labels, dtype=int)

    if np.any(labels):
        is_septic = True
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
    else:
        is_septic = False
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
                    u1[t] = max(
                        m1 * (t - t_sepsis) + b1,
                        U_FP,
                    )
                else:
                    u1[t] = m2 * (t - t_sepsis) + b2

                if t <= t_sepsis + DT_OPTIMAL:
                    u0[t] = 0.0
                else:
                    u0[t] = m3 * (t - t_sepsis) + b3
            else:
                u1[t] = U_FP
                u0[t] = U_TN

    return u0, u1


def count_episodes(predictions):
    predictions = np.asarray(predictions, dtype=int)

    if len(predictions) == 0:
        return 0

    return int(
        np.sum(
            (predictions == 1)
            & np.r_[True, predictions[:-1] == 0]
        )
    )


def load_cohort(cohort):
    log.info("Loading %s", cohort)

    frames = OrderedDict()

    for experiment in EXPERIMENTS:
        filename = f"{experiment}_{cohort}_predictions.pkl.gz"
        path = PRED_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_pickle(path, compression="gzip")

        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(
                f"{filename}: missing columns {sorted(missing)}"
            )

        if df[KEY_COLUMNS].isnull().any().any():
            raise ValueError(
                f"{filename}: null patient/hour/label keys"
            )

        if df.duplicated(["patient_id", "ICULOS"]).any():
            raise ValueError(
                f"{filename}: duplicate patient-hour keys"
            )

        if not df["SepsisLabel"].isin([0, 1]).all():
            raise ValueError(f"{filename}: invalid SepsisLabel")

        for column in ["raw_probability", "calibrated_probability"]:
            values = df[column].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(f"{filename}: invalid {column}")

            if np.any((values < 0) | (values > 1)):
                raise ValueError(
                    f"{filename}: {column} outside [0, 1]"
                )

        frames[experiment] = (
            df.sort_values(
                ["patient_id", "ICULOS"],
                kind="stable",
            )
            .reset_index(drop=True)
        )

        log.info(
            "%s: %s rows, %s patients",
            experiment,
            len(df),
            df["patient_id"].nunique(),
        )

    # Confirm identical patient-hour keys and labels across experiments.
    reference = frames["E0_original"][KEY_COLUMNS]

    for experiment in EXPERIMENTS[1:]:
        candidate = frames[experiment][KEY_COLUMNS]

        if not reference.equals(candidate):
            raise ValueError(
                f"{cohort}: patient-hour keys or labels differ "
                f"for {experiment}"
            )

    # Confirm that the frozen raw and mapped calibrated thresholds
    # produce identical binary decisions (as established in Phase 29.10).
    for experiment, df in frames.items():
        raw_predictions = df[
            "raw_predicted_label_frozen_threshold"
        ].to_numpy(dtype=int)

        calibrated_predictions = df[
            "calibrated_predicted_label_mapped_threshold"
        ].to_numpy(dtype=int)

        if not np.array_equal(
            raw_predictions,
            calibrated_predictions,
        ):
            raise ValueError(
                f"{cohort}/{experiment}: raw and calibrated "
                "binary decisions differ"
            )

        if not np.isin(raw_predictions, [0, 1]).all():
            raise ValueError(
                f"{cohort}/{experiment}: invalid binary predictions"
            )

    log.info("%s: all alignment and decision checks PASS", cohort)

    # Group each experiment once, avoiding repeated full-data filtering.
    grouped_frames = {
        experiment: {
            patient_id: group.reset_index(drop=True)
            for patient_id, group in df.groupby(
                "patient_id", sort=False
            )
        }
        for experiment, df in frames.items()
    }

    patient_cache = {}
    reference_df = frames["E0_original"]

    for patient_id, reference_group in reference_df.groupby(
        "patient_id", sort=False
    ):
        labels = reference_group["SepsisLabel"].to_numpy(dtype=int)
        u0, u1 = utility_vectors(labels)

        if np.any(labels):
            t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
            best_predictions = np.zeros(len(labels), dtype=int)

            start = max(0, t_sepsis + DT_EARLY)
            end = min(t_sepsis + DT_LATE + 1, len(labels))
            best_predictions[start:end] = 1
        else:
            best_predictions = np.zeros(len(labels), dtype=int)

        patient = {
            "labels": labels,
            "u0": u0,
            "u1": u1,
            "inaction": float(u0.sum()),
            "best": float(
                np.where(best_predictions == 1, u1, u0).sum()
            ),
            "septic": int(np.any(labels)),
            "hours": len(labels),
            "experiments": {},
        }

        for experiment in EXPERIMENTS:
            group = grouped_frames[experiment][patient_id]

            # The earlier alignment check guarantees identical ordering.
            experiment_labels = group["SepsisLabel"].to_numpy(dtype=int)
            if not np.array_equal(labels, experiment_labels):
                raise ValueError(
                    f"{cohort}/{experiment}/{patient_id}: "
                    "label alignment failed"
                )

            predictions = group[
                "raw_predicted_label_frozen_threshold"
            ].to_numpy(dtype=int)

            patient["experiments"][experiment] = {
                "raw_probability": group[
                    "raw_probability"
                ].to_numpy(dtype=float),

                "calibrated_probability": group[
                    "calibrated_probability"
                ].to_numpy(dtype=float),

                "pred": predictions,

                "tp": int(
                    np.sum((labels == 1) & (predictions == 1))
                ),
                "fp": int(
                    np.sum((labels == 0) & (predictions == 1))
                ),
                "tn": int(
                    np.sum((labels == 0) & (predictions == 0))
                ),
                "fn": int(
                    np.sum((labels == 1) & (predictions == 0))
                ),

                "detected": int(
                    np.any((labels == 1) & (predictions == 1))
                ),
                "any_alert": int(np.any(predictions == 1)),
                "episodes": count_episodes(predictions),

                "utility_delta": float(
                    np.sum(predictions * (u1 - u0))
                ),
            }

        patient_cache[patient_id] = patient

    patient_ids = list(patient_cache.keys())

    if len(patient_ids) != reference_df["patient_id"].nunique():
        raise AssertionError("Patient cache count mismatch")

    return frames, patient_cache, patient_ids


def calculate_metrics(sampled_ids, cache, experiment):
    labels_parts = []
    raw_parts = []
    calibrated_parts = []

    tp = fp = tn = fn = 0
    inaction = best = observed = 0.0

    septic_detected = []
    nonseptic_alerted = []

    false_episodes = 0
    nonseptic_hours = 0

    # Repeated patient IDs are intentionally retained: this is the
    # ordinary patient-level bootstrap with replacement.
    for patient_id in sampled_ids:
        patient = cache[patient_id]
        result = patient["experiments"][experiment]

        labels_parts.append(patient["labels"])
        raw_parts.append(result["raw_probability"])
        calibrated_parts.append(result["calibrated_probability"])

        tp += result["tp"]
        fp += result["fp"]
        tn += result["tn"]
        fn += result["fn"]

        inaction += patient["inaction"]
        best += patient["best"]
        observed += patient["inaction"] + result["utility_delta"]

        if patient["septic"]:
            septic_detected.append(result["detected"])
        else:
            nonseptic_alerted.append(result["any_alert"])
            false_episodes += result["episodes"]
            nonseptic_hours += patient["hours"]

    labels = np.concatenate(labels_parts)
    raw = np.concatenate(raw_parts)
    calibrated = np.concatenate(calibrated_parts)

    if len(np.unique(labels)) < 2:
        raise ValueError(
            "Bootstrap sample contains only one label class"
        )

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn)
        else 0.0
    )

    denominator = best - inaction
    if denominator <= 0:
        raise ValueError(
            "Invalid bootstrap utility normalization denominator"
        )

    nonseptic_days = nonseptic_hours / 24.0

    return {
        "AUROC": float(roc_auc_score(labels, raw)),
        "AUPRC": float(average_precision_score(labels, raw)),
        "Brier": float(brier_score_loss(labels, calibrated)),

        "normalized_physionet_utility": float(
            (observed - inaction) / denominator
        ),

        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "F1": float(f1),

        "septic_patient_detection_rate": float(
            np.mean(septic_detected)
        ),

        "nonseptic_patients_with_any_alert_rate": float(
            np.mean(nonseptic_alerted)
        ),

        "false_alert_episodes_per_100_nonseptic_patient_days": float(
            false_episodes / nonseptic_days * 100
        ),
    }


def bootstrap_cohort(cohort, cache, patient_ids):
    log.info("=" * 75)
    log.info("BOOTSTRAP: %s", cohort)
    log.info("Patients: %d", len(patient_ids))

    rng = np.random.default_rng(SEED)

    # Full-cohort point estimates; these are not bootstrap means.
    point_rows = []

    total_rows = sum(cache[pid]["hours"] for pid in patient_ids)
    total_positive_rows = sum(
        int(cache[pid]["labels"].sum()) for pid in patient_ids
    )

    for experiment in EXPERIMENTS:
        metrics = calculate_metrics(
            patient_ids, cache, experiment
        )

        point_rows.append({
            "cohort": cohort,
            "experiment": experiment,
            "patient_count": len(patient_ids),
            "row_count": total_rows,
            "prevalence": total_positive_rows / total_rows,
            **metrics,
        })

        log.info(
            "%s: AUROC=%.6f AUPRC=%.6f Utility=%.6f",
            experiment,
            metrics["AUROC"],
            metrics["AUPRC"],
            metrics["normalized_physionet_utility"],
        )

    # Paired bootstrap: draw one patient sample per replicate and
    # evaluate every experiment on precisely that same sample.
    bootstrap_rows = []
    completed = 0
    attempts = 0

    while completed < BOOTSTRAP_REPS:
        attempts += 1

        if attempts > MAX_ATTEMPTS:
            raise RuntimeError(
                f"{cohort}: could not complete requested "
                "bootstrap replicates"
            )

        sampled_ids = rng.choice(
            patient_ids,
            size=len(patient_ids),
            replace=True,
        ).tolist()

        row = {
            "cohort": cohort,
            "bootstrap_rep": completed + 1,
        }

        for experiment in EXPERIMENTS:
            metrics = calculate_metrics(
                sampled_ids, cache, experiment
            )

            for metric, value in metrics.items():
                row[f"{experiment}__{metric}"] = value

        for candidate, reference in COMPARISONS:
            for metric in METRICS:
                row[
                    f"{candidate}_minus_{reference}__{metric}"
                ] = (
                    row[f"{candidate}__{metric}"]
                    - row[f"{reference}__{metric}"]
                )

        bootstrap_rows.append(row)
        completed += 1

        if completed == 1 or completed % 50 == 0:
            log.info(
                "%s: completed %d/%d replicates",
                cohort,
                completed,
                BOOTSTRAP_REPS,
            )

    bootstrap_df = pd.DataFrame(bootstrap_rows)
    point_df = pd.DataFrame(point_rows)

    # Per-experiment percentile confidence intervals.
    model_ci_rows = []

    for _, point in point_df.iterrows():
        experiment = point["experiment"]

        for metric in METRICS:
            values = bootstrap_df[
                f"{experiment}__{metric}"
            ].to_numpy()

            model_ci_rows.append({
                "cohort": cohort,
                "experiment": experiment,
                "metric": metric,
                "point_estimate": point[metric],
                "bootstrap_mean": float(np.mean(values)),
                "ci_2_5_percent": float(
                    np.quantile(values, 0.025)
                ),
                "ci_97_5_percent": float(
                    np.quantile(values, 0.975)
                ),
                "bootstrap_replicates": len(values),
            })

    # Paired percentile confidence intervals for prespecified differences.
    paired_rows = []
    point_lookup = point_df.set_index("experiment")

    for candidate, reference in COMPARISONS:
        for metric in METRICS:
            column = f"{candidate}_minus_{reference}__{metric}"
            values = bootstrap_df[column].to_numpy()

            point_difference = (
                point_lookup.loc[candidate, metric]
                - point_lookup.loc[reference, metric]
            )

            low = float(np.quantile(values, 0.025))
            high = float(np.quantile(values, 0.975))

            paired_rows.append({
                "cohort": cohort,
                "comparison": f"{candidate} minus {reference}",
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "point_estimate_difference": float(point_difference),
                "bootstrap_mean_difference": float(np.mean(values)),
                "ci_2_5_percent": low,
                "ci_97_5_percent": high,
                "ci_excludes_zero": bool(low > 0 or high < 0),
                "bootstrap_replicates": len(values),
            })

    return (
        point_df,
        bootstrap_df,
        pd.DataFrame(model_ci_rows),
        pd.DataFrame(paired_rows),
        attempts,
    )


def main():
    start_time = time.time()

    all_points = []
    all_bootstraps = []
    all_model_ci = []
    all_paired = []

    input_hashes = {}
    cohort_metadata = {}

    for cohort in COHORTS:
        for experiment in EXPERIMENTS:
            path = (
                PRED_DIR
                / f"{experiment}_{cohort}_predictions.pkl.gz"
            )
            input_hashes[path.name] = sha256_file(path)

        frames, cache, patient_ids = load_cohort(cohort)

        (
            points,
            bootstrap,
            model_ci,
            paired,
            attempts,
        ) = bootstrap_cohort(
            cohort,
            cache,
            patient_ids,
        )

        all_points.append(points)
        all_bootstraps.append(bootstrap)
        all_model_ci.append(model_ci)
        all_paired.append(paired)

        cohort_metadata[cohort] = {
            "patients": len(patient_ids),
            "rows": len(frames["E0_original"]),
            "bootstrap_requested": BOOTSTRAP_REPS,
            "bootstrap_completed": len(bootstrap),
            "bootstrap_attempts": attempts,
            "alignment_passed": True,
            "binary_decisions_preserved": True,
        }

    primary = pd.concat(all_points, ignore_index=True)
    bootstrap_all = pd.concat(all_bootstraps, ignore_index=True)
    model_ci_all = pd.concat(all_model_ci, ignore_index=True)
    paired_all = pd.concat(all_paired, ignore_index=True)

    primary.to_csv(
        OUTPUT_DIR / "phase29_12_primary_metrics.csv",
        index=False,
    )

    bootstrap_all.to_csv(
        OUTPUT_DIR / "phase29_12_bootstrap_replicates.csv",
        index=False,
    )

    model_ci_all.to_csv(
        OUTPUT_DIR / "phase29_12_model_ci.csv",
        index=False,
    )

    paired_all.to_csv(
        OUTPUT_DIR / "phase29_12_paired_comparisons.csv",
        index=False,
    )

    metadata = {
        "phase": "29.12",
        "purpose": (
            "Paired patient-level bootstrap uncertainty analysis "
            "of E0-E3"
        ),
        "bootstrap_unit": "patient",
        "paired_comparison": True,
        "bootstrap_replicates_requested": BOOTSTRAP_REPS,
        "random_seed": SEED,
        "confidence_interval": "Percentile 95% CI",
        "ci_quantiles": [0.025, 0.975],
        "comparisons": [
            f"{candidate} minus {reference}"
            for candidate, reference in COMPARISONS
        ],
        "metrics": METRICS,
        "probability_policy": {
            "AUROC": "raw_probability",
            "AUPRC": "raw_probability",
            "Brier": "calibrated_probability",
            "threshold_metrics": (
                "frozen raw-threshold predictions"
            ),
            "utility": "Phase 13 utility implementation",
        },
        "calibration_assessment_note": (
            "Calibration mappings were fitted and assessed on "
            "A_validation; the frozen mappings are evaluated here "
            "on independent test cohorts."
        ),
        "external_cohort_limitation": (
            "Set B was previously analysed in Phases 19-27; "
            "this is further external evaluation, not untouched "
            "confirmatory validation."
        ),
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
        "cohorts": cohort_metadata,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "outputs": [
            "phase29_12_primary_metrics.csv",
            "phase29_12_bootstrap_replicates.csv",
            "phase29_12_model_ci.csv",
            "phase29_12_paired_comparisons.csv",
            "phase29_12_metadata.json",
            "phase29_12_run_log.txt",
        ],
    }

    with open(
        OUTPUT_DIR / "phase29_12_metadata.json",
        "w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    log.info("=" * 75)
    log.info("PHASE 29.12 COMPLETED SUCCESSFULLY")
    log.info("Output directory: %s", OUTPUT_DIR)
    log.info(
        "Elapsed seconds: %.2f",
        metadata["elapsed_seconds"],
    )

    log.info("PAIRED COMPARISON SUMMARY")

    summary = paired_all[
        paired_all["metric"].isin([
            "AUROC",
            "AUPRC",
            "Brier",
            "normalized_physionet_utility",
            "sensitivity",
            "specificity",
        ])
    ]

    for _, row in summary.iterrows():
        log.info(
            "%s | %s | %s | difference=%.6f | 95%% CI "
            "[%.6f, %.6f]",
            row["cohort"],
            row["comparison"],
            row["metric"],
            row["point_estimate_difference"],
            row["ci_2_5_percent"],
            row["ci_97_5_percent"],
        )

    print("\nPHASE 29.12 COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("PHASE 29.12 FAILED")
        raise
