#!/usr/bin/env python3
"""
Sepsis2019 Phase 29.9 — Delta-t cap sensitivity experiment.

Purpose
-------
Test whether limiting unusually long measurement-history intervals improves
validation performance, while preserving the Phase 29.3 A2 model and protocol.

Experiments
-----------
E0: Original A2 delta-t features (no transformation).
E1: Cap each delta-t feature at 24 hours.
E2: Cap each delta-t feature at 72 hours.
E3: Cap each delta-t feature at its A_train 99th percentile.

Important safeguards
--------------------
- Fits on A_train only.
- Computes E3 caps from A_train only.
- Selects thresholds on A_validation only, using the existing Phase 13 utility.
- Does not load A_internal_test or B_external_test.
- Keeps all six never_observed indicators unchanged.
- Does not modify the Phase 29.3 datasets, models, or publication outputs.
- Writes all new outputs to a dedicated directory.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.calibration import calibration_curve
from sklearn.utils.class_weight import compute_sample_weight


PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = (
    PROJECT
    / "results"
    / "phase29_measurement_pattern_experiment"
    / "datasets"
)
BASELINE_DIR = (
    PROJECT
    / "results"
    / "phase29_measurement_pattern_experiment"
    / "training"
)
OUTPUT_DIR = (
    PROJECT
    / "results"
    / "phase29_measurement_pattern_experiment"
    / "delta_t_sensitivity"
)

ID = "patient_id"
TIME = "ICULOS"
TARGET = "SepsisLabel"

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
STATIC = ["Age", "Gender"]
MISSING = [f"{v}_missing" for v in VITALS]
DELTA = [f"{v}_delta_t" for v in VITALS]
NEVER = [f"{v}_never_observed" for v in VITALS]
FEATURES = VITALS + STATIC + [TIME] + MISSING + DELTA + NEVER

MODEL_PARAMS = {
    "learning_rate": 0.06,
    "max_iter": 250,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
    "random_state": 42,
}

# Exact Phase 13 utility parameters used in Phase 29.3.
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

EXPERIMENTS = {
    "E0_original": {"kind": "none", "description": "Original A2; no delta-t cap"},
    "E1_cap_24h": {"kind": "fixed", "cap": 24.0, "description": "Cap delta-t at 24 hours"},
    "E2_cap_72h": {"kind": "fixed", "cap": 72.0, "description": "Cap delta-t at 72 hours"},
    "E3_cap_p99": {"kind": "p99", "description": "Cap each delta-t at its A_train 99th percentile"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_partition(partition: str) -> pd.DataFrame:
    path = DATA_DIR / "A2" / f"phase29_A2_{partition}.pkl.gz"
    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_pickle(path, compression="infer")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Expected DataFrame: {path}")

    required = [ID, TIME, TARGET, *FEATURES]
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"{path.name}: missing columns {missing_columns}")

    if frame[ID].isna().any():
        raise ValueError(f"{path.name}: null patient IDs")
    if frame[[ID, TIME]].duplicated().any():
        raise ValueError(f"{path.name}: duplicate patient-hour keys")
    if not set(frame[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError(f"{path.name}: target contains values other than 0/1")
    if frame[TARGET].isna().any():
        raise ValueError(f"{path.name}: target contains missing values")

    return frame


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
    # Reset index to guarantee positional indexing, as in the Phase 29.3 flow.
    val = val.reset_index(drop=True)
    u0 = np.zeros(len(val), dtype=float)
    u1 = np.zeros(len(val), dtype=float)
    inaction_total = 0.0
    best_total = 0.0

    for _, group in val.groupby(ID, sort=False).groups.items():
        idx = np.asarray(list(group), dtype=int)
        patient = val.iloc[idx].sort_values(TIME)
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


def select_threshold(prob, u0, u1, inaction_total, denominator):
    thresholds = np.unique(
        np.concatenate([
            np.linspace(0.001, 0.999, 999),
            np.quantile(prob, np.linspace(0.001, 0.999, 300)),
        ])
    )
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
    return (
        float(best["threshold"]),
        float(best["normalized_physionet_utility"]),
        curve,
    )


def derive_caps(train: pd.DataFrame) -> dict[str, float]:
    caps = {}
    for column in DELTA:
        values = pd.to_numeric(train[column], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError(f"{column}: no finite A_train values for percentile cap")
        cap = float(np.quantile(finite, 0.99))
        if not np.isfinite(cap):
            raise ValueError(f"{column}: non-finite 99th percentile cap")
        caps[column] = cap
    return caps


def transform_delta_features(
    frame: pd.DataFrame,
    experiment: str,
    caps: dict[str, float],
) -> pd.DataFrame:
    transformed = frame.copy()

    if experiment == "E0_original":
        return transformed

    for column in DELTA:
        cap = 24.0 if experiment == "E1_cap_24h" else (
            72.0 if experiment == "E2_cap_72h" else caps[column]
        )
        # Series.clip preserves NaN values and only caps the upper tail.
        transformed[column] = pd.to_numeric(
            transformed[column], errors="coerce"
        ).clip(upper=cap)

    # Explicit safeguard: never-observed indicators are not transformed.
    return transformed


def calibration_diagnostics(y_true: np.ndarray, probability: np.ndarray):
    brier = float(brier_score_loss(y_true, probability))
    observed, predicted = calibration_curve(
        y_true, probability, n_bins=10, strategy="quantile"
    )
    # Quantile bins can differ slightly in size; use the same quantile partition
    # to report bin counts and a count-weighted absolute calibration error.
    bins = pd.qcut(
        pd.Series(probability),
        q=min(10, max(2, len(np.unique(probability)))),
        labels=False,
        duplicates="drop",
    )
    calibration_rows = []
    ece_numerator = 0.0
    for bin_id in sorted(pd.Series(bins).dropna().unique()):
        mask = np.asarray(bins == bin_id)
        count = int(mask.sum())
        mean_probability = float(np.mean(probability[mask]))
        observed_rate = float(np.mean(y_true[mask]))
        ece_numerator += count * abs(observed_rate - mean_probability)
        calibration_rows.append({
            "bin": int(bin_id) + 1,
            "count": count,
            "mean_predicted_probability": mean_probability,
            "observed_event_rate": observed_rate,
        })

    ece = float(ece_numerator / len(y_true))
    return brier, ece, pd.DataFrame(calibration_rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = load_partition("A_train").reset_index(drop=True)
    val = load_partition("A_validation").reset_index(drop=True)

    # Confirm the expected A2 feature structure and patient-hour identity.
    if train[TARGET].nunique() != 2 or val[TARGET].nunique() != 2:
        raise ValueError("Expected both target classes in A_train and A_validation")

    for column in [ID, TIME, TARGET]:
        if train[column].isna().any() or val[column].isna().any():
            raise ValueError(f"Null values found in key/target column {column}")

    train_patients = set(train[ID].unique())
    val_patients = set(val[ID].unique())
    overlap = train_patients.intersection(val_patients)
    if overlap:
        raise ValueError(
            f"Patient leakage: {len(overlap)} patients overlap A_train/A_validation"
        )

    numeric_train = train[FEATURES].select_dtypes(include=[np.number]).to_numpy(dtype=float)
    numeric_val = val[FEATURES].select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if np.isinf(numeric_train).any() or np.isinf(numeric_val).any():
        raise ValueError("Infinite numeric feature values detected")

    # All caps are derived exclusively from A_train.
    p99_caps = derive_caps(train)

    # The same A_validation labels and Phase 13 utility vectors are used for all runs.
    u0, u1, inaction_total, denominator = build_validation_utility(val)
    y_train = train[TARGET].astype(int).to_numpy()
    y_val = val[TARGET].astype(int).to_numpy()
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    results = []
    all_calibration = []

    for experiment, config in EXPERIMENTS.items():
        print("\n" + "=" * 78)
        print(f"RUNNING {experiment}: {config['description']}")
        print("=" * 78)

        train_exp = transform_delta_features(train, experiment, p99_caps)
        val_exp = transform_delta_features(val, experiment, p99_caps)

        X_train = train_exp[FEATURES]
        X_val = val_exp[FEATURES]

        model = HistGradientBoostingClassifier(**MODEL_PARAMS)
        model.fit(X_train, y_train, sample_weight=sample_weights)

        probability = model.predict_proba(X_val)[:, 1]
        if not np.isfinite(probability).all():
            raise ValueError(f"{experiment}: non-finite validation probabilities")

        threshold, best_utility, utility_curve = select_threshold(
            probability, u0, u1, inaction_total, denominator
        )
        predicted = (probability >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_val, predicted, labels=[0, 1]
        ).ravel()

        auroc = float(roc_auc_score(y_val, probability))
        auprc = float(average_precision_score(y_val, probability))
        sensitivity = float(tp / (tp + fn)) if tp + fn else float("nan")
        specificity = float(tn / (tn + fp)) if tn + fp else float("nan")
        precision = float(tp / (tp + fp)) if tp + fp else float("nan")
        f1 = float(f1_score(y_val, predicted, zero_division=0))
        brier, ece, calibration_bins = calibration_diagnostics(y_val, probability)

        model_path = OUTPUT_DIR / f"{experiment}_model.joblib"
        pred_path = OUTPUT_DIR / f"{experiment}_validation_predictions.pkl.gz"
        curve_path = OUTPUT_DIR / f"{experiment}_utility_curve.csv"
        calibration_path = OUTPUT_DIR / f"{experiment}_calibration_bins.csv"

        dump(model, model_path)
        predictions = val[[ID, TIME, TARGET]].copy()
        predictions["predicted_probability"] = probability
        predictions["predicted_label"] = predicted
        predictions.to_pickle(pred_path, compression="gzip")
        utility_curve.to_csv(curve_path, index=False)
        calibration_bins.to_csv(calibration_path, index=False)

        calibration_bins.insert(0, "experiment", experiment)
        all_calibration.append(calibration_bins)

        row = {
            "experiment": experiment,
            "description": config["description"],
            "feature_count": len(FEATURES),
            "train_rows": int(len(train)),
            "validation_rows": int(len(val)),
            "AUROC_validation": auroc,
            "AUPRC_validation": auprc,
            "Brier_score_validation": brier,
            "ECE_10_quantile_bins_validation": ece,
            "utility_optimal_threshold_validation": threshold,
            "normalized_physionet_utility_validation": best_utility,
            "sensitivity_validation": sensitivity,
            "specificity_validation": specificity,
            "precision_validation": precision,
            "F1_validation": f1,
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "model_file": model_path.name,
            "validation_predictions_file": pred_path.name,
            "utility_curve_file": curve_path.name,
            "calibration_bins_file": calibration_path.name,
        }
        if config["kind"] == "fixed":
            row["fixed_cap_hours"] = float(config["cap"])
        elif config["kind"] == "p99":
            row["cap_method"] = "A_train 99th percentile, per delta-t feature"
        else:
            row["cap_method"] = "No cap"

        results.append(row)

        print(f"AUROC: {auroc:.6f} | AUPRC: {auprc:.6f}")
        print(f"Clinical utility: {best_utility:.6f} | threshold: {threshold:.6f}")
        print(f"Brier: {brier:.6f} | ECE: {ece:.6f}")
        print(f"Saved model: {model_path.name}")

    summary = pd.DataFrame(results)
    summary_path = OUTPUT_DIR / "phase29_09_delta_t_sensitivity_comparison.csv"
    summary.to_csv(summary_path, index=False)

    calibration_path = OUTPUT_DIR / "phase29_09_calibration_bins_all.csv"
    pd.concat(all_calibration, ignore_index=True).to_csv(calibration_path, index=False)

    caps_path = OUTPUT_DIR / "phase29_09_training_derived_p99_caps.json"
    caps_path.write_text(json.dumps(p99_caps, indent=2), encoding="utf-8")

    baseline_path = BASELINE_DIR / "phase29_validation_model_comparison.csv"
    baseline_a2 = None
    if baseline_path.exists():
        baseline_table = pd.read_csv(baseline_path)
        baseline_rows = baseline_table[baseline_table["variant"] == "A2"]
        if len(baseline_rows) == 1:
            baseline_a2 = baseline_rows.iloc[0].to_dict()

    e0 = summary.loc[summary["experiment"] == "E0_original"].iloc[0]
    e0_check = {
        "baseline_file_found": baseline_a2 is not None,
        "E0_AUROC_matches_phase29_3_A2": None,
        "E0_AUPRC_matches_phase29_3_A2": None,
        "E0_utility_matches_phase29_3_A2": None,
    }
    if baseline_a2 is not None:
        e0_check["E0_AUROC_matches_phase29_3_A2"] = bool(
            np.isclose(e0["AUROC_validation"], baseline_a2["AUROC_validation"], atol=1e-10)
        )
        e0_check["E0_AUPRC_matches_phase29_3_A2"] = bool(
            np.isclose(e0["AUPRC_validation"], baseline_a2["AUPRC_validation"], atol=1e-10)
        )
        e0_check["E0_utility_matches_phase29_3_A2"] = bool(
            np.isclose(
                e0["normalized_physionet_utility_validation"],
                baseline_a2["normalized_physionet_utility_validation"],
                atol=1e-10,
            )
        )

    metadata = {
        "phase": "29.9",
        "purpose": "Sensitivity analysis of upper caps on A2 delta-t measurement-history features",
        "estimator": "HistGradientBoostingClassifier",
        "estimator_parameters": MODEL_PARAMS,
        "sample_weight": "compute_sample_weight(class_weight='balanced', y=A_train labels)",
        "threshold_selection": "Existing Phase 13 normalized PhysioNet/CinC 2019 utility on A_validation only",
        "experiments": EXPERIMENTS,
        "delta_t_columns": DELTA,
        "never_observed_columns": NEVER,
        "never_observed_indicators_transformed": False,
        "p99_caps_source": "A_train only",
        "p99_caps_hours": p99_caps,
        "calibration": {
            "brier_score": "sklearn.metrics.brier_score_loss",
            "ece": "count-weighted absolute gap across 10 quantile bins",
            "note": "Calibration metrics are diagnostic; no probability recalibration is performed.",
        },
        "data": {
            "A_train_file": "datasets/A2/phase29_A2_A_train.pkl.gz",
            "A_validation_file": "datasets/A2/phase29_A2_A_validation.pkl.gz",
            "A_train_sha256": sha256_file(
                DATA_DIR / "A2" / "phase29_A2_A_train.pkl.gz"
            ),
            "A_validation_sha256": sha256_file(
                DATA_DIR / "A2" / "phase29_A2_A_validation.pkl.gz"
            ),
            "train_rows": int(len(train)),
            "train_patients": int(train[ID].nunique()),
            "validation_rows": int(len(val)),
            "validation_patients": int(val[ID].nunique()),
            "train_validation_patient_overlap": int(len(overlap)),
        },
        "internal_test_loaded": False,
        "external_test_B_loaded": False,
        "models_refitted_on_validation": False,
        "phase29_3_A2_reproduction_check": e0_check,
        "outputs": {
            "comparison": summary_path.name,
            "calibration_bins": calibration_path.name,
            "p99_caps": caps_path.name,
        },
    }

    metadata_path = OUTPUT_DIR / "phase29_09_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nPHASE 29.9 DELTA-T SENSITIVITY EXPERIMENT COMPLETED")
    print(f"Comparison: {summary_path}")
    print(f"Metadata: {metadata_path}")
    print("A_internal_test and B_external_test were not loaded or evaluated.")
    print("\nE0 reproduction check:")
    print(json.dumps(e0_check, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.9 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
