#!/usr/bin/env python3
"""
Sepsis2019 Phase 29.11 — Frozen calibrated E0–E3 evaluation.

Evaluates the four Phase 29.9 models on A_internal_test and B_external_test.
Reuses the Phase 29.10 calibration mappings and Phase 29.9 validation-selected
thresholds. No fitting, recalibration, threshold optimization, or refitting.

All outputs are written to a new phase29_11_independent_evaluation directory.
Existing Phase 29.9 and 29.10 outputs are read-only.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "results" / "phase29_measurement_pattern_experiment"
DATA_DIR = BASE / "datasets" / "A2"
MODEL_DIR = BASE / "delta_t_sensitivity"
CALIBRATION_DIR = BASE / "calibration_analysis"
OUTPUT_DIR = BASE / "phase29_11_independent_evaluation"

ID = "patient_id"
TIME = "ICULOS"
TARGET = "SepsisLabel"
PROBABILITY = "predicted_probability"
EPS = 1e-7

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
STATIC = ["Age", "Gender"]
MISSING = [f"{v}_missing" for v in VITALS]
DELTA = [f"{v}_delta_t" for v in VITALS]
NEVER = [f"{v}_never_observed" for v in VITALS]
FEATURES = VITALS + STATIC + [TIME] + MISSING + DELTA + NEVER

EXPERIMENTS = [
    "E0_original",
    "E1_cap_24h",
    "E2_cap_72h",
    "E3_cap_p99",
]
COHORTS = {
    "A_internal_test": "phase29_A2_A_internal_test.pkl.gz",
    "B_external_test": "phase29_A2_B_external_test.pkl.gz",
}

# Exact Phase 13 / Phase 29 utility parameters.
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_frame(path: Path) -> pd.DataFrame:
    require_file(path)
    frame = pd.read_pickle(path, compression="infer")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Expected DataFrame in {path}")
    required = [ID, TIME, TARGET, *FEATURES]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    if frame[[ID, TIME, TARGET]].isna().any().any():
        raise ValueError(f"{path.name}: null patient/hour/target values")
    if frame.duplicated([ID, TIME]).any():
        raise ValueError(f"{path.name}: duplicate patient-hour keys")
    if not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError(f"{path.name}: target is not binary")
    if frame[TARGET].nunique() != 2:
        raise ValueError(f"{path.name}: both target classes are required")
    return frame.reset_index(drop=True)


def load_frozen_configuration():
    comparison_path = MODEL_DIR / "phase29_09_delta_t_sensitivity_comparison.csv"
    parameters_path = CALIBRATION_DIR / "phase29_10_calibration_parameters.csv"
    caps_path = MODEL_DIR / "phase29_09_training_derived_p99_caps.json"

    require_file(comparison_path)
    require_file(parameters_path)
    require_file(caps_path)

    comparison = pd.read_csv(comparison_path)
    parameters = pd.read_csv(parameters_path)
    caps = json.loads(caps_path.read_text(encoding="utf-8"))

    if comparison["experiment"].duplicated().any():
        raise ValueError("Duplicate experiment rows in Phase 29.9 comparison")
    if parameters["experiment"].duplicated().any():
        raise ValueError("Duplicate experiment rows in Phase 29.10 parameters")

    thresholds = {}
    calibration = {}
    for experiment in EXPERIMENTS:
        trow = comparison.loc[comparison["experiment"] == experiment]
        crow = parameters.loc[parameters["experiment"] == experiment]
        if len(trow) != 1 or len(crow) != 1:
            raise ValueError(f"Expected exactly one frozen row for {experiment}")

        threshold = float(trow.iloc[0]["utility_optimal_threshold_validation"])
        intercept = float(crow.iloc[0]["calibration_intercept"])
        slope = float(crow.iloc[0]["calibration_slope"])

        if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"{experiment}: invalid frozen threshold {threshold}")
        if not np.isfinite(intercept) or not np.isfinite(slope):
            raise ValueError(f"{experiment}: invalid calibration parameters")

        thresholds[experiment] = threshold
        calibration[experiment] = {
            "intercept": intercept,
            "slope": slope,
        }

    missing_caps = sorted(set(DELTA) - set(caps))
    if missing_caps:
        raise ValueError(f"P99 cap file missing columns: {missing_caps}")
    for column in DELTA:
        value = float(caps[column])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid P99 cap for {column}: {value}")
        caps[column] = value

    return comparison_path, parameters_path, caps_path, thresholds, calibration, caps


def transform_features(frame: pd.DataFrame, experiment: str, caps: dict) -> pd.DataFrame:
    transformed = frame.copy()
    if experiment == "E0_original":
        return transformed

    if experiment == "E1_cap_24h":
        cap_values = {column: 24.0 for column in DELTA}
    elif experiment == "E2_cap_72h":
        cap_values = {column: 72.0 for column in DELTA}
    elif experiment == "E3_cap_p99":
        cap_values = caps
    else:
        raise ValueError(f"Unknown experiment: {experiment}")

    for column in DELTA:
        transformed[column] = pd.to_numeric(
            transformed[column], errors="coerce"
        ).clip(upper=cap_values[column])

    # NEVER indicators intentionally remain unchanged.
    return transformed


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


def build_cohort_utility(frame: pd.DataFrame):
    work = frame[[ID, TIME, TARGET]].copy().reset_index(drop=True)
    work["_position"] = np.arange(len(work), dtype=int)
    u0 = np.zeros(len(work), dtype=float)
    u1 = np.zeros(len(work), dtype=float)
    inaction_total = 0.0
    best_total = 0.0

    for _, patient in work.groupby(ID, sort=False):
        patient = patient.sort_values(TIME, kind="mergesort")
        positions = patient["_position"].to_numpy(dtype=int)
        labels = patient[TARGET].astype(int).to_numpy()
        pu0, pu1 = utility_vector_for_patient(labels)
        u0[positions] = pu0
        u1[positions] = pu1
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


def normalized_utility(probability, threshold, utility):
    u0, u1, inaction, denominator = utility
    pred = np.asarray(probability) >= threshold
    total = u0.sum() + (u1 - u0)[pred].sum()
    return float((total - inaction) / denominator)


def mapped_threshold(threshold: float, intercept: float, slope: float) -> float:
    clipped = np.clip(threshold, EPS, 1.0 - EPS)
    logit_threshold = np.log(clipped / (1.0 - clipped))
    z = intercept + slope * logit_threshold
    # Stable sigmoid.
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -709, 709))))


def calculate_metrics(y, probability, threshold, utility):
    probability = np.asarray(probability, dtype=float)
    if not np.isfinite(probability).all():
        raise ValueError("Non-finite probabilities encountered")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities outside [0, 1]")

    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "AUROC": float(roc_auc_score(y, probability)),
        "AUPRC": float(average_precision_score(y, probability)),
        "Brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, np.clip(probability, EPS, 1-EPS), labels=[0, 1])),
        "normalized_physionet_utility": normalized_utility(probability, threshold, utility),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "precision": float(tp / (tp + fp)) if tp + fp else np.nan,
        "F1": float(f1_score(y, pred, zero_division=0)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "positive_prediction_rate": float(np.mean(pred)),
    }


def evaluate_cohort(cohort_name, dataset_filename, thresholds, calibration, caps):
    dataset_path = DATA_DIR / dataset_filename
    frame = load_frame(dataset_path)
    y = frame[TARGET].astype(int).to_numpy()
    utility = build_cohort_utility(frame)

    rows = []
    prediction_manifest = []

    print("\n" + "=" * 80)
    print(f"PHASE 29.11 — {cohort_name}")
    print(f"Rows: {len(frame):,} | Patients: {frame[ID].nunique():,}")
    print("=" * 80)

    reference_keys = frame[[ID, TIME, TARGET]].reset_index(drop=True)

    for experiment in EXPERIMENTS:
        model_path = MODEL_DIR / f"{experiment}_model.joblib"
        require_file(model_path)
        model = load(model_path)

        transformed = transform_features(frame, experiment, caps)
        X = transformed[FEATURES]
        raw = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
        if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
            raise ValueError(f"{experiment}: invalid raw probabilities")

        params = calibration[experiment]
        calibrated = 1.0 / (
            1.0 + np.exp(-np.clip(
                params["intercept"]
                + params["slope"] * np.log(
                    np.clip(raw, EPS, 1-EPS) /
                    (1.0 - np.clip(raw, EPS, 1-EPS))
                ),
                -709, 709
            ))
        )

        original_threshold = thresholds[experiment]
        calibrated_threshold = mapped_threshold(
            original_threshold, params["intercept"], params["slope"]
        )
        raw_label = (raw >= original_threshold).astype(int)
        calibrated_label = (calibrated >= calibrated_threshold).astype(int)
        decisions_preserved = bool(np.array_equal(raw_label, calibrated_label))

        if params["slope"] > 0 and not decisions_preserved:
            raise AssertionError(
                f"{experiment}: positive-slope calibration did not preserve decisions"
            )

        raw_metrics = calculate_metrics(y, raw, original_threshold, utility)
        calibrated_metrics = calculate_metrics(
            y, calibrated, calibrated_threshold, utility
        )

        common = {
            "experiment": experiment,
            "cohort": cohort_name,
            "patients": int(frame[ID].nunique()),
            "rows": int(len(frame)),
            "calibration_intercept": params["intercept"],
            "calibration_slope": params["slope"],
            "calibration_mapping_strictly_increasing": bool(params["slope"] > 0),
            "original_validation_threshold": original_threshold,
            "mapped_calibrated_threshold": calibrated_threshold,
            "binary_decisions_preserved": decisions_preserved,
            "decision_disagreement_count": int(np.sum(raw_label != calibrated_label)),
            "model_sha256": sha256_file(model_path),
            "dataset_sha256": sha256_file(dataset_path),
        }
        rows.append({
            **common,
            **{f"raw_{k}": v for k, v in raw_metrics.items()},
            **{f"calibrated_{k}": v for k, v in calibrated_metrics.items()},
        })

        prediction = reference_keys.copy()
        prediction["raw_probability"] = raw
        prediction["calibrated_probability"] = calibrated
        prediction["raw_predicted_label_frozen_threshold"] = raw_label
        prediction["calibrated_predicted_label_mapped_threshold"] = calibrated_label
        prediction_path = OUTPUT_DIR / (
            f"{experiment}_{cohort_name}_predictions.pkl.gz"
        )
        prediction.to_pickle(prediction_path, compression="gzip")
        prediction_manifest.append({
            "experiment": experiment,
            "file": prediction_path.name,
            "sha256": sha256_file(prediction_path),
        })

        print(
            f"{experiment}: raw AUROC={raw_metrics['AUROC']:.6f}, "
            f"calibrated Brier={calibrated_metrics['Brier_score']:.6f}, "
            f"raw/calibrated utility="
            f"{raw_metrics['normalized_physionet_utility']:.6f}/"
            f"{calibrated_metrics['normalized_physionet_utility']:.6f}, "
            f"decisions preserved={decisions_preserved}"
        )

    return rows, prediction_manifest, frame


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        comparison_path,
        parameters_path,
        caps_path,
        thresholds,
        calibration,
        caps,
    ) = load_frozen_configuration()

    # Load and verify both test cohorts against their own patient-hour identity.
    all_rows = []
    cohort_manifests = {}
    cohort_identity = {}

    for cohort_name, filename in COHORTS.items():
        rows, manifest, frame = evaluate_cohort(
            cohort_name, filename, thresholds, calibration, caps
        )
        all_rows.extend(rows)
        cohort_manifests[cohort_name] = manifest
        cohort_identity[cohort_name] = {
            "rows": int(len(frame)),
            "patients": int(frame[ID].nunique()),
            "positive_rows": int(frame[TARGET].sum()),
            "prevalence": float(frame[TARGET].mean()),
            "dataset_file": filename,
            "dataset_sha256": sha256_file(DATA_DIR / filename),
        }

    results = pd.DataFrame(all_rows)
    internal = results[results["cohort"] == "A_internal_test"].copy()
    external = results[results["cohort"] == "B_external_test"].copy()

    internal_path = OUTPUT_DIR / "phase29_11_internal_test_comparison.csv"
    external_path = OUTPUT_DIR / "phase29_11_external_test_comparison.csv"
    combined_path = OUTPUT_DIR / "phase29_11_combined_comparison.csv"

    internal.to_csv(internal_path, index=False)
    external.to_csv(external_path, index=False)
    results.to_csv(combined_path, index=False)

    metadata = {
        "phase": "29.11",
        "purpose": (
            "Independent internal and external evaluation of frozen Phase 29.9 "
            "E0-E3 models using frozen Phase 29.10 logistic calibration mappings"
        ),
        "models_retrained": False,
        "calibration_refitted": False,
        "thresholds_reoptimized": False,
        "threshold_source": "Phase 29.9 A_validation utility-optimal thresholds",
        "calibration_parameter_source": "Phase 29.10 A_validation calibration parameters",
        "calibration_assessment_note": (
            "Phase 29.10 calibration was fitted and assessed on A_validation; "
            "the mappings are frozen here and evaluated on independent test cohorts."
        ),
        "test_cohorts_used_for_fitting_or_selection": False,
        "delta_t_transformations": {
            "E0_original": "No transformation",
            "E1_cap_24h": "Upper cap of 24 hours on six delta-t columns",
            "E2_cap_72h": "Upper cap of 72 hours on six delta-t columns",
            "E3_cap_p99": "Per-column A_train 99th percentile caps",
            "never_observed_indicators_transformed": False,
            "p99_caps_hours": caps,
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
        "frozen_thresholds": thresholds,
        "calibration_parameters": calibration,
        "input_files": {
            "phase29_9_comparison": {
                "file": comparison_path.name,
                "sha256": sha256_file(comparison_path),
            },
            "phase29_10_calibration_parameters": {
                "file": parameters_path.name,
                "sha256": sha256_file(parameters_path),
            },
            "phase29_9_p99_caps": {
                "file": caps_path.name,
                "sha256": sha256_file(caps_path),
            },
        },
        "cohorts": cohort_identity,
        "prediction_files": cohort_manifests,
        "outputs": {
            "internal_comparison": internal_path.name,
            "external_comparison": external_path.name,
            "combined_comparison": combined_path.name,
        },
        "interpretation_warning": (
            "The calibration mappings were estimated on A_validation. Internal "
            "and external test results are independent evaluations of those frozen "
            "mappings, but do not make the original validation calibration fit "
            "independent."
        ),
    }

    metadata_path = OUTPUT_DIR / "phase29_11_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print("PHASE 29.11 COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Internal comparison: {internal_path}")
    print(f"External comparison: {external_path}")
    print(f"Combined comparison: {combined_path}")
    print(f"Metadata: {metadata_path}")
    print("No model, calibration mapping, or threshold was fitted or modified.")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.11 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
