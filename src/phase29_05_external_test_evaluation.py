#!/usr/bin/env python3
"""
Phase 29.5 — Frozen-model external evaluation on B_external_test.

Loads the Phase 29.3 A0/A1/A2 models and their thresholds selected on
A_validation. No fitting, threshold tuning, or model refitting occurs here.
Hospital B is the external evaluation cohort.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    brier_score_loss,
)

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "results" / "phase29_measurement_pattern_experiment"
DATA_DIR = BASE / "datasets"
TRAIN_DIR = BASE / "training"
OUTPUT_DIR = BASE / "external_evaluation"

ID = "patient_id"
TIME = "ICULOS"
TARGET = "SepsisLabel"

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
STATIC = ["Age", "Gender"]
MISSING = [f"{v}_missing" for v in VITALS]
DELTA = [f"{v}_delta_t" for v in VITALS]
NEVER = [f"{v}_never_observed" for v in VITALS]

FEATURES = {
    "A0": VITALS + STATIC + [TIME],
    "A1": VITALS + STATIC + [TIME] + MISSING,
    "A2": VITALS + STATIC + [TIME] + MISSING + DELTA + NEVER,
}

# Exact Phase 13 utility settings used for validation threshold selection.
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0


def utility_vector_for_patient(labels: np.ndarray):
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


def build_cohort_utility(df: pd.DataFrame):
    u0 = np.zeros(len(df), dtype=float)
    u1 = np.zeros(len(df), dtype=float)
    inaction_total = 0.0
    best_total = 0.0

    # Dataset is expected to have a RangeIndex after loading, but use
    # positional indices explicitly to avoid relying on arbitrary labels.
    work = df[[ID, TIME, TARGET]].copy().reset_index(drop=True)
    work["_position"] = np.arange(len(work), dtype=int)

    for _, patient in work.groupby(ID, sort=False):
        patient = patient.sort_values(TIME, kind="mergesort")
        pos = patient["_position"].to_numpy(dtype=int)
        labels = patient[TARGET].astype(int).to_numpy()
        pu0, pu1 = utility_vector_for_patient(labels)
        u0[pos] = pu0
        u1[pos] = pu1
        inaction_total += pu0.sum()

        if np.any(labels):
            t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
            best_pred = np.zeros(len(labels), dtype=int)
            start = max(0, t_sepsis + DT_EARLY)
            end = min(t_sepsis + DT_LATE + 1, len(labels))
            best_pred[start:end] = 1
        else:
            best_pred = np.zeros(len(labels), dtype=int)

        best_total += np.where(best_pred == 1, pu1, pu0).sum()

    denominator = best_total - inaction_total
    if denominator <= 0:
        raise ValueError("Invalid PhysioNet utility normalization denominator")
    return u0, u1, inaction_total, denominator


def normalized_utility(y_prob, threshold, u0, u1, inaction, denominator):
    pred = (np.asarray(y_prob) >= threshold).astype(int)
    total = u0.sum() + (u1 - u0)[pred == 1].sum()
    return float((total - inaction) / denominator)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = TRAIN_DIR / "phase29_validation_model_comparison.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing frozen validation summary: {summary_path}")
    validation_summary = pd.read_csv(summary_path)

    required_summary = {"variant", "utility_optimal_threshold_validation"}
    if not required_summary.issubset(validation_summary.columns):
        raise ValueError("Validation summary does not contain the expected threshold fields")

    if validation_summary["variant"].duplicated().any():
        raise ValueError("Duplicate model variants in validation summary")

    thresholds = {}
    for variant in FEATURES:
        rows = validation_summary.loc[validation_summary["variant"] == variant]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one frozen threshold for {variant}")
        thresholds[variant] = float(rows.iloc[0]["utility_optimal_threshold_validation"])
        if not 0.0 <= thresholds[variant] <= 1.0:
            raise ValueError(f"Invalid threshold for {variant}: {thresholds[variant]}")

    # All variants use the same external cohort and labels.
    external = {}
    for variant, feature_cols in FEATURES.items():
        path = DATA_DIR / variant / f"phase29_{variant}_B_external_test.pkl.gz"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_pickle(path, compression="infer")
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame: {path}")
        needed = [ID, TIME, TARGET, *feature_cols]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"{variant}: missing columns {missing}")
        if df.duplicated([ID, TIME]).any():
            raise ValueError(f"{variant}: duplicate patient-hour keys")
        external[variant] = df

    reference = external["A0"]
    for variant, df in external.items():
        for col in [ID, TIME, TARGET]:
            if not df[col].reset_index(drop=True).equals(
                reference[col].reset_index(drop=True)
            ):
                raise ValueError(f"{variant}: external {col} alignment mismatch")

    y = reference[TARGET].astype(int).to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("External test cohort must contain both target classes")

    u0, u1, inaction, denominator = build_cohort_utility(reference)

    results = []
    for variant, feature_cols in FEATURES.items():
        print(f"\nEvaluating frozen {variant} model")
        model_path = TRAIN_DIR / f"phase29_{variant}_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        model = load(model_path)

        df = external[variant]
        X = df[feature_cols]
        prob = model.predict_proba(X)[:, 1]
        if not np.isfinite(prob).all():
            raise ValueError(f"{variant}: non-finite external probabilities")

        threshold = thresholds[variant]
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

        auroc = roc_auc_score(y, prob)
        auprc = average_precision_score(y, prob)
        sensitivity = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan
        precision = tp / (tp + fp) if tp + fp else np.nan
        f1 = f1_score(y, pred, zero_division=0)
        utility = normalized_utility(
            prob, threshold, u0, u1, inaction, denominator
        )

        result = {
            "variant": variant,
            "feature_count": len(feature_cols),
            "cohort": "B_external_test",
            "patients": int(df[ID].nunique()),
            "rows": int(len(df)),
            "frozen_validation_threshold": threshold,
            "AUROC": float(auroc),
            "AUPRC": float(auprc),
            "Brier": float(brier_score_loss(y, prob)),
            "normalized_physionet_utility": utility,
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "precision": float(precision),
            "F1": float(f1),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
        }
        results.append(result)

        pred_df = df[[ID, TIME, TARGET]].copy()
        pred_df["predicted_probability"] = prob
        pred_df["predicted_label_frozen_threshold"] = pred
        pred_df.to_pickle(
            OUTPUT_DIR / f"phase29_{variant}_external_predictions.pkl.gz",
            compression="gzip",
        )

        print(f"  Frozen threshold: {threshold:.6f}")
        print(f"  AUROC: {auroc:.6f}")
        print(f"  AUPRC: {auprc:.6f}")
        print(f"  Normalized utility: {utility:.6f}")
        print(f"  Sensitivity: {sensitivity:.6f}")
        print(f"  Specificity: {specificity:.6f}")

    results_df = pd.DataFrame(results)
    results_file = OUTPUT_DIR / "phase29_external_test_model_comparison.csv"
    results_df.to_csv(results_file, index=False)

    metadata = {
        "phase": "29.4",
        "purpose": "Frozen-model evaluation on B_external_test",
        "models_loaded_from": str(TRAIN_DIR),
        "thresholds_loaded_from": str(summary_path),
        "threshold_selection_cohort": "A_validation",
        "external_test_used_for_training": False,
        "external_test_used_for_threshold_selection": False,
        "models_refitted": False,
        "thresholds_changed": False,
        "hospital_B_loaded_or_evaluated": False,
        "utility_parameters": {
            "dt_early": DT_EARLY,
            "dt_optimal": DT_OPTIMAL,
            "dt_late": DT_LATE,
            "max_u_tp": MAX_U_TP,
            "min_u_fn": MIN_U_FN,
            "u_fp": U_FP,
            "u_tn": U_TN,
        },
        "frozen_thresholds": thresholds,
        "results_file": results_file.name,
    }
    (OUTPUT_DIR / "phase29_external_evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nPHASE 29.5 EXTERNAL EVALUATION COMPLETED")
    print(f"Summary: {results_file}")
    print("No model was fitted or threshold retuned.")
    print("Hospital B was used only for frozen external evaluation.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.5 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
