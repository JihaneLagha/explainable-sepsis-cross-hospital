from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    brier_score_loss,
)

BASE_DIR = Path(__file__).resolve().parents[1]

# Frozen external-test datasets
MODEL_A_DATA = BASE_DIR / "model_data" / "09_B_external_test_modelA.pkl.gz"
MODEL_B_DATA = BASE_DIR / "model_data_modelB" / "16_B_external_test_modelB.pkl.gz"

# Frozen model artifacts
MODEL_A_MODEL = (
    BASE_DIR / "results" / "phase11_tree_model_comparison" /
    "11_hist_gradient_boosting_model.joblib"
)
MODEL_B_MODEL = (
    BASE_DIR / "results" / "phase17_modelB_validation" /
    "17_hist_gradient_boosting_model.joblib"
)

# Frozen threshold sources
MODEL_A_THRESHOLD_FILE = (
    BASE_DIR / "results" / "phase13_physionet_utility_thresholds" /
    "13_model_comparison_utility_optimized.csv"
)
MODEL_B_THRESHOLD_FILE = (
    BASE_DIR / "results" / "phase17_modelB_validation" /
    "17_modelB_validation_comparison.csv"
)

# Frozen feature lists
MODEL_A_FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing"
]

MODEL_B_FEATURE_FILE = (
    BASE_DIR / "model_data_modelB" /
    "16_modelB_final_model_features.csv"
)

# Internal test metrics, for transportability delta comparison
MODEL_A_INTERNAL = (
    BASE_DIR / "results" / "phase14_internal_test" /
    "14_internal_test_metrics.csv"
)
MODEL_B_INTERNAL = (
    BASE_DIR / "results" / "phase18_modelB_internal_test" /
    "18_modelB_internal_test_metrics.csv"
)

OUTPUT_DIR = BASE_DIR / "results" / "phase19_external_validation_hospitalB"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "SepsisLabel"

# Official PhysioNet/CinC 2019 utility parameters
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

print("=" * 100)
print("PHASE 19 - FINAL CROSS-HOSPITAL EXTERNAL VALIDATION ON HOSPITAL B")
print("=" * 100)

required_paths = [
    MODEL_A_DATA,
    MODEL_B_DATA,
    MODEL_A_MODEL,
    MODEL_B_MODEL,
    MODEL_A_THRESHOLD_FILE,
    MODEL_B_THRESHOLD_FILE,
    MODEL_B_FEATURE_FILE,
]

for p in required_paths:
    if not p.exists():
        raise FileNotFoundError(p)

# ----------------------------------------------------------------------
# Frozen thresholds
# ----------------------------------------------------------------------
a_thresholds = pd.read_csv(MODEL_A_THRESHOLD_FILE)
a_row = a_thresholds[
    a_thresholds["model"] == "hist_gradient_boosting"
]
if len(a_row) != 1:
    raise ValueError("Could not uniquely identify Model A HGB threshold")
MODEL_A_THRESHOLD = float(
    a_row.iloc[0]["utility_optimal_threshold"]
)

b_thresholds = pd.read_csv(MODEL_B_THRESHOLD_FILE)
b_row = b_thresholds[
    b_thresholds["model"] == "hist_gradient_boosting"
]
if len(b_row) != 1:
    raise ValueError("Could not uniquely identify Model B HGB threshold")
MODEL_B_THRESHOLD = float(
    b_row.iloc[0]["utility_optimal_threshold"]
)

MODEL_B_FEATURES = pd.read_csv(
    MODEL_B_FEATURE_FILE
)["feature"].tolist()

print(f"\nFrozen Model A threshold: {MODEL_A_THRESHOLD:.6f}")
print(f"Frozen Model B threshold: {MODEL_B_THRESHOLD:.6f}")
print(f"Model A feature count: {len(MODEL_A_FEATURES)}")
print(f"Model B feature count: {len(MODEL_B_FEATURES)}")

# ----------------------------------------------------------------------
# Utility
# ----------------------------------------------------------------------
def compute_prediction_utility(
    labels,
    predictions,
    dt_early=DT_EARLY,
    dt_optimal=DT_OPTIMAL,
    dt_late=DT_LATE,
    max_u_tp=MAX_U_TP,
    min_u_fn=MIN_U_FN,
    u_fp=U_FP,
    u_tn=U_TN,
):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)

    if np.any(labels):
        is_septic = True
        t_sepsis = np.argmax(labels) - dt_optimal
    else:
        is_septic = False
        t_sepsis = np.inf

    n = len(labels)

    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early

    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late

    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    utility = np.zeros(n, dtype=float)

    for t in range(n):
        if t <= t_sepsis + dt_late:

            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    utility[t] = max(
                        m_1 * (t - t_sepsis) + b_1,
                        u_fp
                    )
                elif t <= t_sepsis + dt_late:
                    utility[t] = (
                        m_2 * (t - t_sepsis) + b_2
                    )

            elif (not is_septic) and predictions[t]:
                utility[t] = u_fp

            elif is_septic and (not predictions[t]):
                if t <= t_sepsis + dt_optimal:
                    utility[t] = 0.0
                elif t <= t_sepsis + dt_late:
                    utility[t] = (
                        m_3 * (t - t_sepsis) + b_3
                    )

            else:
                utility[t] = u_tn

    return float(np.sum(utility))


def count_alert_episodes(binary):
    p = np.asarray(binary, dtype=int)
    if len(p) == 0:
        return 0
    return int(
        np.sum(
            (p == 1) &
            np.r_[True, p[:-1] == 0]
        )
    )


def evaluate_external(
    feature_set_name,
    data,
    features,
    model,
    threshold,
):
    X = data[features].copy()
    y = data[TARGET].astype(int).copy()

    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= threshold).astype(int)

    auroc = roc_auc_score(y, prob)
    auprc = average_precision_score(y, prob)
    brier = brier_score_loss(y, prob)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = f1_score(y, pred, zero_division=0)

    work = data[
        ["patient_id", "source_set", "ICULOS", TARGET]
    ].copy()

    work["predicted_probability"] = prob
    work["prediction"] = pred

    observed_utility = 0.0
    inaction_utility = 0.0
    best_utility = 0.0

    patient_rows = []

    for patient_id, g in work.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS").reset_index(drop=True)

        labels = g[TARGET].astype(int).to_numpy()
        predictions = g["prediction"].astype(int).to_numpy()

        observed_utility += compute_prediction_utility(
            labels,
            predictions
        )

        inaction = np.zeros(len(labels), dtype=int)
        inaction_utility += compute_prediction_utility(
            labels,
            inaction
        )

        if np.any(labels):
            t_sepsis = int(
                np.argmax(labels) - DT_OPTIMAL
            )

            best = np.zeros(len(labels), dtype=int)

            start = max(
                0,
                t_sepsis + DT_EARLY
            )
            end = min(
                t_sepsis + DT_LATE + 1,
                len(labels)
            )

            best[start:end] = 1
        else:
            best = np.zeros(len(labels), dtype=int)

        best_utility += compute_prediction_utility(
            labels,
            best
        )

        septic = int(np.any(labels))
        any_alert = int(np.any(predictions))
        episodes = count_alert_episodes(predictions)

        if septic:
            detected = int(
                (
                    (g[TARGET] == 1) &
                    (g["prediction"] == 1)
                ).any()
            )
        else:
            detected = np.nan

        patient_rows.append({
            "feature_set": feature_set_name,
            "patient_id": patient_id,
            "septic_patient": septic,
            "any_alert": any_alert,
            "alert_episodes": episodes,
            "detected_in_positive_window": detected,
            "patient_hours": len(g),
        })

    normalized_utility = (
        observed_utility - inaction_utility
    ) / (
        best_utility - inaction_utility
    )

    patient_df = pd.DataFrame(patient_rows)

    septic_df = patient_df[
        patient_df["septic_patient"] == 1
    ]
    nonseptic_df = patient_df[
        patient_df["septic_patient"] == 0
    ]

    patient_detection_rate = float(
        septic_df[
            "detected_in_positive_window"
        ].mean()
    )

    nonseptic_any_alert_rate = float(
        nonseptic_df["any_alert"].mean()
    )

    false_alert_episodes = int(
        nonseptic_df["alert_episodes"].sum()
    )

    nonseptic_patient_days = (
        nonseptic_df["patient_hours"].sum() / 24.0
    )

    false_alert_episodes_per_100_patient_days = (
        false_alert_episodes /
        nonseptic_patient_days * 100
    )

    metrics = {
        "cohort": "B_external_test",
        "feature_set": feature_set_name,
        "model": "hist_gradient_boosting",
        "frozen_threshold": threshold,
        "patients": int(data["patient_id"].nunique()),
        "rows": int(len(data)),
        "positive_rows": int(y.sum()),
        "positive_row_percent": float(y.mean() * 100),
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "normalized_physionet_utility":
            normalized_utility,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "NPV": npv,
        "F1": f1,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "septic_patient_detection_rate":
            patient_detection_rate,
        "nonseptic_patients_with_any_alert_rate":
            nonseptic_any_alert_rate,
        "false_alert_episodes_per_100_nonseptic_patient_days":
            false_alert_episodes_per_100_patient_days,
    }

    return metrics, patient_df, work


# ----------------------------------------------------------------------
# Load external Hospital B data
# ----------------------------------------------------------------------
data_a = pd.read_pickle(
    MODEL_A_DATA,
    compression="gzip"
)
data_b = pd.read_pickle(
    MODEL_B_DATA,
    compression="gzip"
)

# Verify exact same external cohort / row structure.
if len(data_a) != len(data_b):
    raise ValueError("Model A and Model B external row counts differ")

if not data_a["patient_id"].equals(data_b["patient_id"]):
    raise ValueError("Model A and Model B patient order differs")

if not data_a[TARGET].astype(int).equals(
    data_b[TARGET].astype(int)
):
    raise ValueError("Model A and Model B external labels differ")

print(f"\nHospital B patients: {data_a['patient_id'].nunique():,}")
print(f"Hospital B hourly rows: {len(data_a):,}")
print(
    f"Hospital B positive hourly prevalence: "
    f"{data_a[TARGET].mean()*100:.3f}%"
)

# ----------------------------------------------------------------------
# Load frozen models
# ----------------------------------------------------------------------
model_a = joblib.load(MODEL_A_MODEL)
model_b = joblib.load(MODEL_B_MODEL)

# ----------------------------------------------------------------------
# Evaluate once, without refitting or threshold adjustment
# ----------------------------------------------------------------------
metrics_a, patients_a, predictions_a = evaluate_external(
    "Model A - bedside",
    data_a,
    MODEL_A_FEATURES,
    model_a,
    MODEL_A_THRESHOLD,
)

metrics_b, patients_b, predictions_b = evaluate_external(
    "Model B - full clinical",
    data_b,
    MODEL_B_FEATURES,
    model_b,
    MODEL_B_THRESHOLD,
)

external_comparison = pd.DataFrame([
    metrics_a,
    metrics_b,
])

external_comparison.to_csv(
    OUTPUT_DIR / "19_hospitalB_external_metrics.csv",
    index=False
)

pd.concat(
    [patients_a, patients_b],
    ignore_index=True
).to_csv(
    OUTPUT_DIR / "19_hospitalB_patient_level_details.csv",
    index=False
)

predictions_a.to_pickle(
    OUTPUT_DIR / "19_modelA_hospitalB_predictions.pkl.gz",
    compression="gzip"
)
predictions_b.to_pickle(
    OUTPUT_DIR / "19_modelB_hospitalB_predictions.pkl.gz",
    compression="gzip"
)

# ----------------------------------------------------------------------
# Model B minus Model A on Hospital B
# ----------------------------------------------------------------------
delta_metrics = [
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

a = external_comparison[
    external_comparison["feature_set"] == "Model A - bedside"
].iloc[0]

b = external_comparison[
    external_comparison["feature_set"] == "Model B - full clinical"
].iloc[0]

external_delta = pd.DataFrame([
    {
        "metric": metric,
        "Model_A": float(a[metric]),
        "Model_B": float(b[metric]),
        "Model_B_minus_Model_A":
            float(b[metric] - a[metric]),
    }
    for metric in delta_metrics
])

external_delta.to_csv(
    OUTPUT_DIR / "19_modelB_minus_modelA_hospitalB_deltas.csv",
    index=False
)

# ----------------------------------------------------------------------
# Transportability: internal A test -> external B
# ----------------------------------------------------------------------
transport_rows = []

if MODEL_A_INTERNAL.exists():
    internal_a = pd.read_csv(MODEL_A_INTERNAL).iloc[0]

    transport_rows.append({
        "feature_set": "Model A - bedside",
        "metric": "AUROC",
        "A_internal_test": float(internal_a["AUROC"]),
        "B_external_test": float(metrics_a["AUROC"]),
        "B_minus_A_internal":
            float(metrics_a["AUROC"] - internal_a["AUROC"]),
    })
    transport_rows.append({
        "feature_set": "Model A - bedside",
        "metric": "AUPRC",
        "A_internal_test": float(internal_a["AUPRC"]),
        "B_external_test": float(metrics_a["AUPRC"]),
        "B_minus_A_internal":
            float(metrics_a["AUPRC"] - internal_a["AUPRC"]),
    })
    transport_rows.append({
        "feature_set": "Model A - bedside",
        "metric": "normalized_physionet_utility",
        "A_internal_test":
            float(internal_a["normalized_physionet_utility"]),
        "B_external_test":
            float(metrics_a["normalized_physionet_utility"]),
        "B_minus_A_internal":
            float(
                metrics_a["normalized_physionet_utility"] -
                internal_a["normalized_physionet_utility"]
            ),
    })

if MODEL_B_INTERNAL.exists():
    internal_b = pd.read_csv(MODEL_B_INTERNAL).iloc[0]

    transport_rows.append({
        "feature_set": "Model B - full clinical",
        "metric": "AUROC",
        "A_internal_test": float(internal_b["AUROC"]),
        "B_external_test": float(metrics_b["AUROC"]),
        "B_minus_A_internal":
            float(metrics_b["AUROC"] - internal_b["AUROC"]),
    })
    transport_rows.append({
        "feature_set": "Model B - full clinical",
        "metric": "AUPRC",
        "A_internal_test": float(internal_b["AUPRC"]),
        "B_external_test": float(metrics_b["AUPRC"]),
        "B_minus_A_internal":
            float(metrics_b["AUPRC"] - internal_b["AUPRC"]),
    })
    transport_rows.append({
        "feature_set": "Model B - full clinical",
        "metric": "normalized_physionet_utility",
        "A_internal_test":
            float(internal_b["normalized_physionet_utility"]),
        "B_external_test":
            float(metrics_b["normalized_physionet_utility"]),
        "B_minus_A_internal":
            float(
                metrics_b["normalized_physionet_utility"] -
                internal_b["normalized_physionet_utility"]
            ),
    })

transport_df = pd.DataFrame(transport_rows)
transport_df.to_csv(
    OUTPUT_DIR / "19_internal_to_external_transportability.csv",
    index=False
)

# ----------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------
metadata = {
    "phase": 19,
    "external_validation_cohort": "Hospital B / Set B",
    "models_refitted_on_B": False,
    "thresholds_retuned_on_B": False,
    "Model_A_algorithm": "HistGradientBoostingClassifier",
    "Model_A_threshold": MODEL_A_THRESHOLD,
    "Model_A_features": len(MODEL_A_FEATURES),
    "Model_B_algorithm": "HistGradientBoostingClassifier",
    "Model_B_threshold": MODEL_B_THRESHOLD,
    "Model_B_features": len(MODEL_B_FEATURES),
    "external_data_used_for_model_selection": False,
    "external_data_used_for_threshold_selection": False,
}

with open(
    OUTPUT_DIR / "19_external_validation_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

# ----------------------------------------------------------------------
# Console output
# ----------------------------------------------------------------------
print("\n" + "=" * 100)
print("PHASE 19 HOSPITAL B EXTERNAL VALIDATION RESULTS")
print("=" * 100)

print(
    external_comparison[
        [
            "feature_set",
            "model",
            "frozen_threshold",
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
    ].to_string(index=False)
)

print("\nConfusion matrix counts:")
for _, row in external_comparison.iterrows():
    print(f"\n{row['feature_set']}")
    print(f"  TP: {int(row['TP']):,}")
    print(f"  FP: {int(row['FP']):,}")
    print(f"  TN: {int(row['TN']):,}")
    print(f"  FN: {int(row['FN']):,}")

print("\nModel B minus Model A on Hospital B:")
print(external_delta.to_string(index=False))

if not transport_df.empty:
    print("\nInternal Hospital A test -> External Hospital B transportability:")
    print(transport_df.to_string(index=False))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Neither model was refitted on Hospital B.")
print("2. Neither threshold was changed using Hospital B.")
print("3. These are the final cross-hospital external-validation results.")
print("4. Hospital B must not be used for subsequent model tuning.")
