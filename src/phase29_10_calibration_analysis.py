#!/usr/bin/env python3
"""
Sepsis2019 Phase 29.10 — Validation-only probability calibration analysis.

Purpose
-------
Assess probability calibration for the four frozen Phase 29.9 variants
(E0–E3) using their A_validation predictions.

Method
------
For each variant, fit a logistic recalibration model:

    calibrated_probability = sigmoid(intercept + slope * logit(raw_probability))

The calibration mapping is fitted on A_validation only. Because the same
cohort is used for fitting and diagnostic assessment, these are apparent
(validation-fit) calibration results, NOT independent estimates of
generalization.

The original operating threshold is mapped through the same monotonic
calibration function. This preserves the original binary decisions whenever
the fitted slope is positive; no new clinical-utility threshold is selected.

Safeguards
----------
- Reads only Phase 29.9 A_validation prediction files and comparison output.
- Does not load A_train, A_internal_test, or B_external_test.
- Does not retrain or modify any Phase 29.9 model.
- Does not modify original predictions or Phase 29.9 outputs.
- Writes all outputs to a dedicated phase29_10_calibration directory.
- Checks exact patient-hour and label alignment across all four variants.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


PROJECT = Path(__file__).resolve().parents[1]
PHASE29_DIR = (
    PROJECT
    / "results"
    / "phase29_measurement_pattern_experiment"
)
INPUT_DIR = PHASE29_DIR / "delta_t_sensitivity"
OUTPUT_DIR = PHASE29_DIR / "calibration_analysis"

ID = "patient_id"
TIME = "ICULOS"
TARGET = "SepsisLabel"
PROBABILITY = "predicted_probability"

EXPERIMENTS = [
    "E0_original",
    "E1_cap_24h",
    "E2_cap_72h",
    "E3_cap_p99",
]
EPS = 1e-7
N_BINS = 10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_comparison() -> pd.DataFrame:
    path = INPUT_DIR / "phase29_09_delta_t_sensitivity_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Phase 29.9 comparison file: {path}"
        )
    table = pd.read_csv(path)
    required = {
        "experiment",
        "utility_optimal_threshold_validation",
        "normalized_physionet_utility_validation",
        "AUROC_validation",
        "AUPRC_validation",
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Comparison file missing columns: {missing}")

    if table["experiment"].duplicated().any():
        raise ValueError("Duplicate experiment rows in Phase 29.9 comparison")

    absent = sorted(set(EXPERIMENTS) - set(table["experiment"]))
    if absent:
        raise ValueError(f"Comparison file missing experiments: {absent}")

    return table.set_index("experiment").loc[EXPERIMENTS].reset_index()


def load_predictions(experiment: str) -> pd.DataFrame:
    path = INPUT_DIR / f"{experiment}_validation_predictions.pkl.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    frame = pd.read_pickle(path, compression="infer")
    required = [ID, TIME, TARGET, PROBABILITY, "predicted_label"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    frame = frame[required].copy()
    if frame[[ID, TIME, TARGET, PROBABILITY, "predicted_label"]].isna().any().any():
        raise ValueError(f"{path.name}: null values in required columns")
    if frame[[ID, TIME]].duplicated().any():
        raise ValueError(f"{path.name}: duplicate patient-hour keys")

    y = frame[TARGET].to_numpy(dtype=int)
    p = frame[PROBABILITY].to_numpy(dtype=float)
    predicted = frame["predicted_label"].to_numpy(dtype=int)

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"{path.name}: target is not binary")
    if not set(np.unique(predicted)).issubset({0, 1}):
        raise ValueError(f"{path.name}: predicted_label is not binary")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f"{path.name}: invalid probabilities")

    return frame


def fit_logistic_recalibration(
    y: np.ndarray,
    probability: np.ndarray,
) -> tuple[float, float, dict]:
    """Fit unpenalized logistic recalibration on the supplied validation data."""
    p = np.clip(np.asarray(probability, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    x = logit(p)

    if np.unique(y).size != 2:
        raise ValueError("Both outcome classes are required for calibration")

    def objective(parameters):
        intercept, slope = parameters
        z = intercept + slope * x
        # Stable mean negative log-likelihood.
        loss = np.logaddexp(0.0, z) - y * z
        return float(np.mean(loss))

    def gradient(parameters):
        intercept, slope = parameters
        z = intercept + slope * x
        residual = expit(z) - y
        return np.array([np.mean(residual), np.mean(residual * x)])

    result = minimize(
        objective,
        x0=np.array([0.0, 1.0]),
        jac=gradient,
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 2000},
    )

    if not np.isfinite(result.x).all():
        raise RuntimeError(f"Calibration optimization failed: {result.message}")

    intercept, slope = map(float, result.x)
    diagnostics = {
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "objective": float(result.fun),
        "gradient_norm": float(np.linalg.norm(result.jac)),
    }

    # BFGS may report precision loss despite reaching a numerically stable
    # solution. Accept only if the fitted parameters and gradient are finite
    # and the gradient is sufficiently small.
    if not result.success and diagnostics["gradient_norm"] > 1e-5:
        raise RuntimeError(
            "Calibration optimization did not converge adequately: "
            f"{result.message}; gradient norm={diagnostics['gradient_norm']}"
        )

    return intercept, slope, diagnostics


def calibration_bins(
    y: np.ndarray,
    probability: np.ndarray,
    experiment: str,
    stage: str,
) -> pd.DataFrame:
    data = pd.DataFrame({
        "y": np.asarray(y, dtype=int),
        "p": np.asarray(probability, dtype=float),
    })
    # Rank-based qcut avoids failures caused by repeated probability values.
    q = min(N_BINS, max(2, data["p"].nunique()))
    data["bin"] = pd.qcut(
        data["p"].rank(method="first"),
        q=q,
        labels=False,
        duplicates="drop",
    )

    rows = []
    for bin_id, group in data.groupby("bin", sort=True):
        rows.append({
            "experiment": experiment,
            "stage": stage,
            "bin": int(bin_id) + 1,
            "count": int(len(group)),
            "mean_predicted_probability": float(group["p"].mean()),
            "observed_event_rate": float(group["y"].mean()),
            "absolute_gap": float(abs(group["p"].mean() - group["y"].mean())),
        })
    return pd.DataFrame(rows)


def calculate_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=int)
    bins = calibration_bins(y, p, "temporary", "temporary")
    ece = float(
        np.sum(
            bins["count"].to_numpy()
            * bins["absolute_gap"].to_numpy()
        ) / len(y)
    )
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(average_precision_score(y, p)),
        "Brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ECE_10_quantile_bins": ece,
        "mean_predicted_probability": float(np.mean(p)),
        "observed_prevalence": float(np.mean(y)),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison = load_comparison()

    frames = {}
    reference = None
    reference_experiment = None

    for experiment in EXPERIMENTS:
        frame = load_predictions(experiment)
        keys = frame[[ID, TIME, TARGET]].reset_index(drop=True)

        if reference is None:
            reference = keys
            reference_experiment = experiment
        elif not keys.equals(reference):
            raise ValueError(
                "Prediction alignment failure: "
                f"{experiment} does not have identical row order, "
                f"patient-hour keys, and labels to {reference_experiment}"
            )

        frames[experiment] = frame

    y = reference[TARGET].to_numpy(dtype=int)
    if np.unique(y).size != 2:
        raise ValueError("A_validation must contain both outcome classes")

    summary_rows = []
    parameter_rows = []
    bin_frames = []
    prediction_manifest = []

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 78)
        print(f"CALIBRATION ANALYSIS: {experiment}")
        print("=" * 78)

        frame = frames[experiment]
        raw = frame[PROBABILITY].to_numpy(dtype=float)
        original_label = frame["predicted_label"].to_numpy(dtype=int)

        threshold_row = comparison.loc[
            comparison["experiment"] == experiment
        ].iloc[0]
        original_threshold = float(
            threshold_row["utility_optimal_threshold_validation"]
        )
        original_utility = float(
            threshold_row["normalized_physionet_utility_validation"]
        )

        intercept, slope, optimizer = fit_logistic_recalibration(y, raw)
        clipped_raw = np.clip(raw, EPS, 1.0 - EPS)
        calibrated = expit(intercept + slope * logit(clipped_raw))

        # Transform the original operating threshold through the same mapping.
        calibrated_threshold = float(
            expit(intercept + slope * logit(
                np.clip(original_threshold, EPS, 1.0 - EPS)
            ))
        )

        recalibrated_label = (calibrated >= calibrated_threshold).astype(int)
        decisions_preserved = bool(
            np.array_equal(original_label, recalibrated_label)
        )

        raw_metrics = calculate_metrics(y, raw)
        calibrated_metrics = calculate_metrics(y, calibrated)

        # AUROC/AUPRC should be unchanged for a strictly increasing mapping.
        monotonic_increasing = slope > 0
        if monotonic_increasing and (
            not np.array_equal(original_label, recalibrated_label)
        ):
            raise AssertionError(
                f"{experiment}: threshold mapping failed to preserve decisions"
            )

        raw_bins = calibration_bins(y, raw, experiment, "before")
        calibrated_bins = calibration_bins(y, calibrated, experiment, "after")
        bin_frames.extend([raw_bins, calibrated_bins])

        prediction_output = frame[[ID, TIME, TARGET]].copy()
        prediction_output["raw_probability"] = raw
        prediction_output["calibrated_probability"] = calibrated
        prediction_output["original_predicted_label"] = original_label
        prediction_output["recalibrated_predicted_label"] = recalibrated_label
        prediction_path = (
            OUTPUT_DIR / f"{experiment}_calibrated_validation_predictions.pkl.gz"
        )
        prediction_output.to_pickle(prediction_path, compression="gzip")

        parameter_rows.append({
            "experiment": experiment,
            "calibration_method": "unpenalized logistic recalibration on logit(raw_probability)",
            "calibration_intercept": intercept,
            "calibration_slope": slope,
            "original_operating_threshold": original_threshold,
            "calibrated_operating_threshold": calibrated_threshold,
            "original_validation_utility": original_utility,
            "binary_decisions_preserved": decisions_preserved,
            "strictly_increasing_mapping": monotonic_increasing,
            **optimizer,
        })

        summary_rows.append({
            "experiment": experiment,
            "calibration_intercept": intercept,
            "calibration_slope": slope,
            "original_threshold": original_threshold,
            "calibrated_threshold": calibrated_threshold,
            "original_validation_utility": original_utility,
            "binary_decisions_preserved": decisions_preserved,
            **{f"before_{k}": v for k, v in raw_metrics.items()},
            **{f"after_{k}": v for k, v in calibrated_metrics.items()},
        })

        prediction_manifest.append({
            "experiment": experiment,
            "source_prediction_file": f"{experiment}_validation_predictions.pkl.gz",
            "source_sha256": sha256_file(
                INPUT_DIR / f"{experiment}_validation_predictions.pkl.gz"
            ),
            "calibrated_prediction_file": prediction_path.name,
            "calibrated_prediction_sha256": sha256_file(prediction_path),
        })

        print(f"Calibration intercept: {intercept:.6f}")
        print(f"Calibration slope:     {slope:.6f}")
        print(
            "Brier before/after:    "
            f"{raw_metrics['Brier_score']:.6f} / "
            f"{calibrated_metrics['Brier_score']:.6f}"
        )
        print(
            "ECE before/after:      "
            f"{raw_metrics['ECE_10_quantile_bins']:.6f} / "
            f"{calibrated_metrics['ECE_10_quantile_bins']:.6f}"
        )
        print(
            "Original/calibrated threshold: "
            f"{original_threshold:.6f} / {calibrated_threshold:.6f}"
        )
        print(f"Original decisions preserved: {decisions_preserved}")

    summary = pd.DataFrame(summary_rows)
    parameters = pd.DataFrame(parameter_rows)
    bins = pd.concat(bin_frames, ignore_index=True)

    summary_path = OUTPUT_DIR / "phase29_10_calibration_comparison.csv"
    parameters_path = OUTPUT_DIR / "phase29_10_calibration_parameters.csv"
    bins_path = OUTPUT_DIR / "phase29_10_reliability_bins.csv"

    summary.to_csv(summary_path, index=False)
    parameters.to_csv(parameters_path, index=False)
    bins.to_csv(bins_path, index=False)

    # Optional reliability diagram. The CSV remains the authoritative output.
    plot_status = "not attempted"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        for axis, experiment in zip(axes.flat, EXPERIMENTS):
            subset = bins[bins["experiment"] == experiment]
            for stage, label in [
                ("before", "Before recalibration"),
                ("after", "After recalibration"),
            ]:
                part = subset[subset["stage"] == stage]
                axis.plot(
                    part["mean_predicted_probability"],
                    part["observed_event_rate"],
                    marker="o",
                    label=label,
                )
            axis.plot([0, 1], [0, 1], linestyle="--", label="Ideal")
            axis.set_title(experiment)
            axis.set_xlabel("Mean predicted probability")
            axis.set_ylabel("Observed event rate")
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            axis.grid(True, alpha=0.25)
            axis.legend()

        fig.suptitle(
            "Phase 29.10 — A_validation apparent calibration",
            fontsize=14,
        )
        fig.tight_layout()
        plot_path = OUTPUT_DIR / "phase29_10_reliability_diagrams.png"
        fig.savefig(plot_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        plot_status = plot_path.name
    except Exception as exc:
        plot_status = f"plot unavailable: {type(exc).__name__}: {exc}"

    metadata = {
        "phase": "29.10",
        "purpose": "Validation-only logistic probability recalibration diagnostics for Phase 29.9 E0-E3",
        "calibration_method": (
            "Unpenalized logistic recalibration: "
            "sigmoid(intercept + slope * logit(raw_probability))"
        ),
        "calibration_fit_cohort": "A_validation",
        "calibration_assessment_cohort": "A_validation",
        "assessment_type": "Apparent/in-sample calibration; not an independent generalization estimate",
        "threshold_policy": (
            "Map each existing Phase 29.9 utility-optimal threshold through "
            "the fitted calibration function; do not re-optimize threshold"
        ),
        "binary_decisions_preserved_when_slope_positive": True,
        "experiments": EXPERIMENTS,
        "validation_rows": int(len(reference)),
        "validation_patients": int(reference[ID].nunique()),
        "validation_prevalence": float(np.mean(y)),
        "prediction_alignment": {
            "same_row_order": True,
            "same_patient_hour_keys": True,
            "same_labels": True,
            "reference_experiment": reference_experiment,
        },
        "internal_test_loaded": False,
        "external_test_B_loaded": False,
        "training_data_loaded": False,
        "models_retrained": False,
        "original_predictions_modified": False,
        "original_phase29_9_outputs_modified": False,
        "outputs": {
            "comparison": summary_path.name,
            "parameters": parameters_path.name,
            "reliability_bins": bins_path.name,
            "reliability_plot": plot_status,
        },
        "prediction_files": prediction_manifest,
        "interpretation_warning": (
            "Calibration parameters and before/after calibration metrics are "
            "estimated on the same A_validation cohort. They are descriptive "
            "and optimistic; freeze the fitted mappings before any independent "
            "internal or external evaluation."
        ),
    }

    metadata_path = OUTPUT_DIR / "phase29_10_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nPHASE 29.10 CALIBRATION ANALYSIS COMPLETED")
    print(f"Comparison: {summary_path}")
    print(f"Parameters: {parameters_path}")
    print(f"Reliability bins: {bins_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Reliability plot: {plot_status}")
    print("A_internal_test and B_external_test were not loaded or evaluated.")
    print("No Phase 29.9 models or outputs were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPHASE 29.10 STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(1)
