#!/usr/bin/env python3
"""
Phase 29.6 — Paired patient-level bootstrap on Hospital B.

Uses the frozen external prediction files from Phase 29.5.
No model fitting, threshold selection, recalibration, or prediction changes.

Bootstrap unit: patient
Replicates: 500
Seed: 42
Comparison: paired, identical resampled patients for A0/A1/A2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "results" / "phase29_measurement_pattern_experiment"
PRED_DIR = BASE / "external_evaluation"
OUT_DIR = BASE / "external_bootstrap"

ID = "patient_id"
TIME = "ICULOS"
TARGET = "SepsisLabel"
PROB = "predicted_probability"
PRED = "predicted_label_frozen_threshold"

VARIANTS = ["A0", "A1", "A2"]
BOOTSTRAP_REPS = 500
SEED = 42

# Phase 13 PhysioNet utility parameters.
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0


def patient_utility(labels: np.ndarray):
    labels = np.asarray(labels, dtype=int)
    septic = bool(np.any(labels))
    t_sepsis = int(np.argmax(labels) - DT_OPTIMAL) if septic else np.inf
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
            if septic:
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

    if septic:
        best = np.zeros(n, dtype=int)
        start = max(0, int(t_sepsis + DT_EARLY))
        end = min(int(t_sepsis + DT_LATE + 1), n)
        best[start:end] = 1
    else:
        best = np.zeros(n, dtype=int)

    best_total = np.where(best == 1, u1, u0).sum()
    return u0, u1, float(u0.sum()), float(best_total)


def load_predictions():
    frames = {}
    for variant in VARIANTS:
        path = PRED_DIR / f"phase29_{variant}_external_predictions.pkl.gz"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_pickle(path, compression="infer")
        required = [ID, TIME, TARGET, PROB, PRED]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        if df.duplicated([ID, TIME]).any():
            raise ValueError(f"{path.name}: duplicate patient-hour keys")
        if not np.isfinite(df[PROB].to_numpy(dtype=float)).all():
            raise ValueError(f"{path.name}: non-finite probabilities")
        frames[variant] = df.sort_values([ID, TIME], kind="mergesort").reset_index(drop=True)

    ref = frames["A0"]
    for variant, df in frames.items():
        if len(df) != len(ref):
            raise ValueError(f"{variant}: row count differs from A0")
        for col in [ID, TIME, TARGET]:
            if not df[col].reset_index(drop=True).equals(ref[col].reset_index(drop=True)):
                raise ValueError(f"{variant}: {col} alignment differs from A0")
    return frames


def calculate_metrics(df: pd.DataFrame):
    y = df[TARGET].to_numpy(dtype=int)
    p = df[PROB].to_numpy(dtype=float)
    pred = df[PRED].to_numpy(dtype=int)

    if np.unique(y).size < 2:
        return None

    auroc = roc_auc_score(y, p)
    auprc = average_precision_score(y, p)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan

    total_inaction = 0.0
    total_best = 0.0
    septic_detected = 0
    septic_patients = 0
    nonseptic_alerted = 0
    nonseptic_patients = 0
    false_alert_episodes = 0
    nonseptic_patient_days = 0.0

    for _, patient in df.groupby(ID, sort=False):
        patient = patient.sort_values(TIME, kind="mergesort")
        labels = patient[TARGET].to_numpy(dtype=int)
        alerts = patient[PRED].to_numpy(dtype=int)
        u0, u1, inaction, best = patient_utility(labels)
        total_inaction += inaction
        total_best += best

        if np.any(labels):
            septic_patients += 1
            # Patient detected if at least one alert occurs in the
            # Phase 13 early-detection window.
            t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
            start = max(0, t_sepsis + DT_EARLY)
            end = min(t_sepsis + DT_LATE + 1, len(labels))
            if np.any(alerts[start:end]):
                septic_detected += 1
        else:
            nonseptic_patients += 1
            if np.any(alerts):
                nonseptic_alerted += 1
            false_alert_episodes += int(
                np.sum((alerts == 1) & np.concatenate(([True], alerts[:-1] == 0)))
            )
            if len(patient) > 0:
                nonseptic_patient_days += len(patient) / 24.0

    denominator = total_best - total_inaction
    utility_total = total_inaction + np.where(
        pred == 1,
        np.nan,  # placeholder; utility is accumulated patient-wise below
    )[0] if False else None

    # Compute total utility using each patient's hourly predictions.
    total_utility = 0.0
    for _, patient in df.groupby(ID, sort=False):
        patient = patient.sort_values(TIME, kind="mergesort")
        labels = patient[TARGET].to_numpy(dtype=int)
        alerts = patient[PRED].to_numpy(dtype=int)
        u0, u1, _, _ = patient_utility(labels)
        total_utility += np.where(alerts == 1, u1, u0).sum()

    if denominator <= 0:
        normalized_utility = np.nan
    else:
        normalized_utility = (total_utility - total_inaction) / denominator

    return {
        "AUROC": float(auroc),
        "AUPRC": float(auprc),
        "normalized_physionet_utility": float(normalized_utility),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "septic_patient_detection_rate": (
            septic_detected / septic_patients if septic_patients else np.nan
        ),
        "nonseptic_patients_with_any_alert_rate": (
            nonseptic_alerted / nonseptic_patients if nonseptic_patients else np.nan
        ),
        "false_alert_episodes_per_100_nonseptic_patient_days": (
            false_alert_episodes / nonseptic_patient_days * 100
            if nonseptic_patient_days else np.nan
        ),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_predictions()
    ref = frames["A0"]

    # Patient -> row indices; preserve all hourly rows for each patient.
    patient_ids = ref[ID].drop_duplicates().to_numpy()
    patient_rows = {
        pid: np.flatnonzero(ref[ID].to_numpy() == pid)
        for pid in patient_ids
    }
    n_patients = len(patient_ids)
    if n_patients < 2:
        raise ValueError("Insufficient patients for bootstrap")

    # Precompute row positions in each variant; alignment has been verified.
    rng = np.random.default_rng(SEED)
    metric_names = [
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

    bootstrap_records = []
    skipped = 0

    print(f"Hospital B patients: {n_patients:,}")
    print(f"Bootstrap replicates: {BOOTSTRAP_REPS}")
    print(f"Random seed: {SEED}")
    print("Paired patient resampling: enabled")

    for rep in range(1, BOOTSTRAP_REPS + 1):
        sampled = rng.choice(patient_ids, size=n_patients, replace=True)
        # Duplicate draws are assigned distinct synthetic IDs so each draw
        # remains a separate sampled patient in the bootstrap cohort.
        sampled_frames = {v: [] for v in VARIANTS}

        for draw_index, pid in enumerate(sampled):
            idx = patient_rows[pid]
            for variant in VARIANTS:
                chunk = frames[variant].iloc[idx].copy()
                chunk[ID] = f"bootstrap_{draw_index}"
                sampled_frames[variant].append(chunk)

        replicate_metrics = {}
        valid = True
        for variant in VARIANTS:
            boot_df = pd.concat(sampled_frames[variant], ignore_index=True)
            metrics = calculate_metrics(boot_df)
            if metrics is None:
                valid = False
                break
            replicate_metrics[variant] = metrics

        if not valid:
            skipped += 1
            continue

        for variant in VARIANTS:
            for metric in metric_names:
                bootstrap_records.append({
                    "replicate": rep,
                    "variant": variant,
                    "metric": metric,
                    "value": replicate_metrics[variant][metric],
                })

        for left, right in [("A1", "A0"), ("A2", "A0"), ("A2", "A1")]:
            for metric in metric_names:
                bootstrap_records.append({
                    "replicate": rep,
                    "variant": f"{left} minus {right}",
                    "metric": metric,
                    "value": (
                        replicate_metrics[left][metric]
                        - replicate_metrics[right][metric]
                    ),
                })

        if rep == 1 or rep % 50 == 0 or rep == BOOTSTRAP_REPS:
            print(f"Completed bootstrap replicate {rep} / {BOOTSTRAP_REPS}")

    boot = pd.DataFrame(bootstrap_records)
    if boot.empty:
        raise RuntimeError("No valid bootstrap replicates completed")

    raw_path = OUT_DIR / "phase29_external_bootstrap_replicates.csv"
    boot.to_csv(raw_path, index=False)

    # Point estimates on the original external cohort.
    point_records = []
    for variant in VARIANTS:
        metrics = calculate_metrics(frames[variant])
        for metric, value in metrics.items():
            point_records.append({
                "variant": variant,
                "metric": metric,
                "point_estimate": value,
            })
    point = pd.DataFrame(point_records)

    summary_records = []
    for (variant, metric), group in boot.groupby(["variant", "metric"]):
        vals = group["value"].dropna()
        point_row = point[
            (point["variant"] == variant) & (point["metric"] == metric)
        ]
        estimate = (
            float(point_row["point_estimate"].iloc[0])
            if len(point_row) else np.nan
        )
        summary_records.append({
            "variant": variant,
            "metric": metric,
            "point_estimate": estimate,
            "bootstrap_mean": float(vals.mean()),
            "ci_2_5_percent": float(vals.quantile(0.025)),
            "ci_97_5_percent": float(vals.quantile(0.975)),
            "bootstrap_replicates": int(len(vals)),
        })

    summary = pd.DataFrame(summary_records)
    summary_path = OUT_DIR / "phase29_external_bootstrap_95CI_summary.csv"
    summary.to_csv(summary_path, index=False)

    metadata = {
        "phase": "29.6",
        "cohort": "Hospital B external validation",
        "bootstrap_unit": "patient",
        "paired_model_comparison": True,
        "bootstrap_replicates_requested": BOOTSTRAP_REPS,
        "bootstrap_replicates_completed": int(boot["replicate"].nunique()),
        "bootstrap_replicates_skipped": skipped,
        "random_seed": SEED,
        "confidence_interval": "percentile 95% CI",
        "models_refitted": False,
        "thresholds_retuned": False,
        "external_predictions_modified": False,
        "variants": VARIANTS,
        "summary_file": summary_path.name,
        "replicates_file": raw_path.name,
    }
    metadata_path = OUT_DIR / "phase29_external_bootstrap_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nPHASE 29.6 PAIRED EXTERNAL BOOTSTRAP COMPLETED")
    print(f"Summary: {summary_path}")
    print(f"Replicates: {raw_path}")
    print(f"Metadata: {metadata_path}")
    print("No model fitting or threshold tuning was performed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.6 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
