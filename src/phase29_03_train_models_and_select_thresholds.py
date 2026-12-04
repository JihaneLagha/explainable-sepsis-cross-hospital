#!/usr/bin/env python3
"""
Sepsis2019 Phase 29.3 — Train A0/A1/A2 and select thresholds on A_validation.

This script:
- Fits three HistGradientBoostingClassifier models on A_train only.
- Uses balanced sample weights computed from A_train labels only.
- Predicts A_validation.
- Selects each variant's threshold using the project's Phase 13
  normalized PhysioNet/CinC 2019 utility implementation.
- Saves fitted models, validation predictions, threshold curves and metadata.

It DOES NOT evaluate A_internal_test or B_external_test.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight


PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "results" / "phase29_measurement_pattern_experiment" / "datasets"
OUTPUT_DIR = PROJECT / "results" / "phase29_measurement_pattern_experiment" / "training"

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

# Verified Phase 11 estimator settings.
MODEL_PARAMS = {
    "learning_rate": 0.06,
    "max_iter": 250,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
    "random_state": 42,
}

# Phase 13 utility parameters.
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0


def load_partition(variant: str, partition: str) -> pd.DataFrame:
    path = DATA_DIR / variant / f"phase29_{variant}_{partition}.pkl.gz"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_pickle(path, compression="infer")
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame: {path}")
    required = [ID, TIME, TARGET, *FEATURES[variant]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return df


def utility_vector_for_patient(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def build_validation_utility(val: pd.DataFrame):
    u0 = np.zeros(len(val), dtype=float)
    u1 = np.zeros(len(val), dtype=float)
    inaction_total = 0.0
    best_total = 0.0

    for _, idx in val.groupby(ID, sort=False).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        patient = val.loc[idx].sort_values(TIME)
        sorted_idx = patient.index.to_numpy()
        labels = patient[TARGET].astype(int).to_numpy()
        pu0, pu1 = utility_vector_for_patient(labels)
        u0[sorted_idx] = pu0
        u1[sorted_idx] = pu1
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
        raise ValueError("Invalid Phase 13 utility normalization denominator")
    return u0, u1, inaction_total, denominator


def select_threshold(prob: np.ndarray, u0, u1, inaction_total, denominator):
    thresholds = np.unique(np.concatenate([
        np.linspace(0.001, 0.999, 999),
        np.quantile(prob, np.linspace(0.001, 0.999, 300)),
    ]))
    thresholds = thresholds[(thresholds >= 0.0) & (thresholds <= 1.0)]

    delta = u1 - u0
    base_utility = u0.sum()
    rows = []
    for threshold in thresholds:
        binary = prob >= threshold
        total = base_utility + delta[binary].sum()
        normalized = (total - inaction_total) / denominator
        rows.append({
            "threshold": float(threshold),
            "unnormalized_utility": float(total),
            "normalized_physionet_utility": float(normalized),
        })
    curve = pd.DataFrame(rows)
    best_idx = curve["normalized_physionet_utility"].idxmax()
    best = curve.loc[best_idx]
    return float(best["threshold"]), float(best["normalized_physionet_utility"]), curve


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load and validate validation cohort once; it is identical across variants.
    val_frames = {v: load_partition(v, "A_validation") for v in FEATURES}
    reference_val = val_frames["A0"]
    for variant, df in val_frames.items():
        for col in [ID, TIME, TARGET]:
            if not df[col].reset_index(drop=True).equals(
                reference_val[col].reset_index(drop=True)
            ):
                raise ValueError(f"{variant}: validation {col} alignment mismatch")

    u0, u1, inaction_total, denominator = build_validation_utility(reference_val)

    results = []
    for variant, feature_cols in FEATURES.items():
        print("\n" + "=" * 78)
        print(f"TRAINING {variant} ({len(feature_cols)} features)")
        print("=" * 78)

        train = load_partition(variant, "A_train")
        val = val_frames[variant]

        X_train = train[feature_cols]
        y_train = train[TARGET].astype(int)
        X_val = val[feature_cols]
        y_val = val[TARGET].astype(int)

        if y_train.nunique() != 2 or y_val.nunique() != 2:
            raise ValueError(f"{variant}: expected both classes in train and validation")

        if not np.isfinite(X_train.select_dtypes(include=[np.number]).to_numpy()).all():
            # NaN is permitted for A2 Delta-t; infinity is not.
            numeric_train = X_train.select_dtypes(include=[np.number]).to_numpy(dtype=float)
            if np.isinf(numeric_train).any():
                raise ValueError(f"{variant}: infinite values in training features")
        numeric_val = X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if np.isinf(numeric_val).any():
            raise ValueError(f"{variant}: infinite values in validation features")

        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )
        model = HistGradientBoostingClassifier(**MODEL_PARAMS)
        model.fit(X_train, y_train, sample_weight=sample_weights)

        prob = model.predict_proba(X_val)[:, 1]
        if not np.isfinite(prob).all():
            raise ValueError(f"{variant}: non-finite validation probabilities")

        threshold, best_utility, curve = select_threshold(
            prob, u0, u1, inaction_total, denominator
        )
        binary = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_val, binary, labels=[0, 1]
        ).ravel()

        auroc = roc_auc_score(y_val, prob)
        auprc = average_precision_score(y_val, prob)
        sensitivity = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan
        precision = tp / (tp + fp) if tp + fp else np.nan
        f1 = f1_score(y_val, binary, zero_division=0)

        model_path = OUTPUT_DIR / f"phase29_{variant}_model.joblib"
        pred_path = OUTPUT_DIR / f"phase29_{variant}_validation_predictions.pkl.gz"
        curve_path = OUTPUT_DIR / f"phase29_{variant}_validation_utility_curve.csv"

        dump(model, model_path)
        predictions = val[[ID, TIME, TARGET]].copy()
        predictions["predicted_probability"] = prob
        predictions["predicted_label"] = binary
        predictions.to_pickle(pred_path, compression="gzip")
        curve.to_csv(curve_path, index=False)

        row = {
            "variant": variant,
            "feature_count": len(feature_cols),
            "train_rows": int(len(train)),
            "validation_rows": int(len(val)),
            "AUROC_validation": float(auroc),
            "AUPRC_validation": float(auprc),
            "utility_optimal_threshold_validation": threshold,
            "normalized_physionet_utility_validation": best_utility,
            "sensitivity_validation": float(sensitivity),
            "specificity_validation": float(specificity),
            "precision_validation": float(precision),
            "F1_validation": float(f1),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "model_file": model_path.name,
            "validation_predictions_file": pred_path.name,
            "utility_curve_file": curve_path.name,
        }
        results.append(row)

        print(f"Validation AUROC: {auroc:.6f}")
        print(f"Validation AUPRC: {auprc:.6f}")
        print(f"Validation utility threshold: {threshold:.6f}")
        print(f"Validation normalized utility: {best_utility:.6f}")
        print(f"Saved model: {model_path.name}")

    summary = pd.DataFrame(results)
    summary_path = OUTPUT_DIR / "phase29_validation_model_comparison.csv"
    summary.to_csv(summary_path, index=False)

    metadata = {
        "phase": "29.3",
        "purpose": "Train A0/A1/A2 on A_train and select thresholds on A_validation",
        "estimator": "HistGradientBoostingClassifier",
        "estimator_parameters": MODEL_PARAMS,
        "sample_weight": "compute_sample_weight(class_weight='balanced', y=A_train labels)",
        "threshold_selection": "Phase 13 project utility implementation, A_validation only",
        "utility_parameters": {
            "dt_early": DT_EARLY,
            "dt_optimal": DT_OPTIMAL,
            "dt_late": DT_LATE,
            "max_u_tp": MAX_U_TP,
            "min_u_fn": MIN_U_FN,
            "u_fp": U_FP,
            "u_tn": U_TN,
        },
        "internal_test_used": False,
        "external_test_B_used": False,
        "models_refitted_on_validation": False,
        "variants": FEATURES,
        "results_file": summary_path.name,
    }
    (OUTPUT_DIR / "phase29_training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nPHASE 29.3 TRAINING AND VALIDATION THRESHOLD SELECTION COMPLETED")
    print(f"Summary: {summary_path}")
    print("A_internal_test and B_external_test were not loaded or evaluated.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.3 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
