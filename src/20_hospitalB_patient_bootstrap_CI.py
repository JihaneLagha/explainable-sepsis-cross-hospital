from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
)

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results" / "phase19_external_validation_hospitalB"
OUTPUT_DIR = BASE_DIR / "results" / "phase20_external_bootstrap_ci"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_A_PRED_FILE = RESULT_DIR / "19_modelA_hospitalB_predictions.pkl.gz"
MODEL_B_PRED_FILE = RESULT_DIR / "19_modelB_hospitalB_predictions.pkl.gz"

BOOTSTRAP_REPS = 500
SEED = 42

DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

print("=" * 100)
print("PHASE 20 - PATIENT-LEVEL BOOTSTRAP CONFIDENCE INTERVALS ON HOSPITAL B")
print("=" * 100)

for p in [MODEL_A_PRED_FILE, MODEL_B_PRED_FILE]:
    if not p.exists():
        raise FileNotFoundError(p)

a = pd.read_pickle(MODEL_A_PRED_FILE, compression="gzip")
b = pd.read_pickle(MODEL_B_PRED_FILE, compression="gzip")

# Strong integrity checks
for col in ["patient_id", "ICULOS", "SepsisLabel"]:
    if not a[col].equals(b[col]):
        raise ValueError(f"Model A and Model B mismatch in column: {col}")

patient_ids = a["patient_id"].drop_duplicates().to_numpy()
rng = np.random.default_rng(SEED)

print(f"\nHospital B patients: {len(patient_ids):,}")
print(f"Bootstrap replicates: {BOOTSTRAP_REPS}")
print(f"Random seed: {SEED}")

def compute_prediction_utility(labels, predictions):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)

    if np.any(labels):
        is_septic = True
        t_sepsis = np.argmax(labels) - DT_OPTIMAL
    else:
        is_septic = False
        t_sepsis = np.inf

    n = len(labels)

    m_1 = float(MAX_U_TP) / float(DT_OPTIMAL - DT_EARLY)
    b_1 = -m_1 * DT_EARLY

    m_2 = float(-MAX_U_TP) / float(DT_LATE - DT_OPTIMAL)
    b_2 = -m_2 * DT_LATE

    m_3 = float(MIN_U_FN) / float(DT_LATE - DT_OPTIMAL)
    b_3 = -m_3 * DT_OPTIMAL

    utility = np.zeros(n, dtype=float)

    for t in range(n):
        if t <= t_sepsis + DT_LATE:
            if is_septic and predictions[t]:
                if t <= t_sepsis + DT_OPTIMAL:
                    utility[t] = max(
                        m_1 * (t - t_sepsis) + b_1,
                        U_FP
                    )
                elif t <= t_sepsis + DT_LATE:
                    utility[t] = m_2 * (t - t_sepsis) + b_2

            elif (not is_septic) and predictions[t]:
                utility[t] = U_FP

            elif is_septic and (not predictions[t]):
                if t <= t_sepsis + DT_OPTIMAL:
                    utility[t] = 0.0
                elif t <= t_sepsis + DT_LATE:
                    utility[t] = m_3 * (t - t_sepsis) + b_3

            else:
                utility[t] = U_TN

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


# ----------------------------------------------------------------------
# Precompute per-patient arrays and patient-level summary quantities.
# ----------------------------------------------------------------------
patient_cache = {}

for pid in patient_ids:
    ga = a[a["patient_id"] == pid].sort_values("ICULOS")
    gb = b[b["patient_id"] == pid].sort_values("ICULOS")

    labels = ga["SepsisLabel"].astype(int).to_numpy()

    probs_a = ga["predicted_probability"].to_numpy(dtype=float)
    probs_b = gb["predicted_probability"].to_numpy(dtype=float)

    preds_a = ga["prediction"].astype(int).to_numpy()
    preds_b = gb["prediction"].astype(int).to_numpy()

    if not np.array_equal(
        labels,
        gb["SepsisLabel"].astype(int).to_numpy()
    ):
        raise ValueError(f"Label mismatch for patient {pid}")

    inaction = np.zeros(len(labels), dtype=int)
    inaction_utility = compute_prediction_utility(labels, inaction)

    if np.any(labels):
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
        best = np.zeros(len(labels), dtype=int)
        start = max(0, t_sepsis + DT_EARLY)
        end = min(t_sepsis + DT_LATE + 1, len(labels))
        best[start:end] = 1
    else:
        best = np.zeros(len(labels), dtype=int)

    best_utility = compute_prediction_utility(labels, best)

    septic = int(np.any(labels))

    def patient_alert_summary(preds):
        any_alert = int(np.any(preds))
        episodes = count_alert_episodes(preds)

        if septic:
            detected = int(
                np.any(
                    (labels == 1) &
                    (preds == 1)
                )
            )
        else:
            detected = np.nan

        return any_alert, episodes, detected

    a_any, a_ep, a_det = patient_alert_summary(preds_a)
    b_any, b_ep, b_det = patient_alert_summary(preds_b)

    patient_cache[pid] = {
        "labels": labels,
        "prob_a": probs_a,
        "prob_b": probs_b,
        "pred_a": preds_a,
        "pred_b": preds_b,
        "u_obs_a": compute_prediction_utility(labels, preds_a),
        "u_obs_b": compute_prediction_utility(labels, preds_b),
        "u_inaction": inaction_utility,
        "u_best": best_utility,
        "septic": septic,
        "hours": len(labels),
        "a_any": a_any,
        "b_any": b_any,
        "a_ep": a_ep,
        "b_ep": b_ep,
        "a_det": a_det,
        "b_det": b_det,
    }


def metrics_from_sample(sampled_ids, model_key):
    labels = np.concatenate(
        [patient_cache[pid]["labels"] for pid in sampled_ids]
    )
    probs = np.concatenate(
        [patient_cache[pid][f"prob_{model_key}"] for pid in sampled_ids]
    )
    preds = np.concatenate(
        [patient_cache[pid][f"pred_{model_key}"] for pid in sampled_ids]
    )

    auroc = roc_auc_score(labels, probs)
    auprc = average_precision_score(labels, probs)
    brier = brier_score_loss(labels, probs)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        preds,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = f1_score(labels, preds, zero_division=0)

    observed = sum(
        patient_cache[pid][f"u_obs_{model_key}"]
        for pid in sampled_ids
    )
    inaction = sum(
        patient_cache[pid]["u_inaction"]
        for pid in sampled_ids
    )
    best = sum(
        patient_cache[pid]["u_best"]
        for pid in sampled_ids
    )

    utility = (
        (observed - inaction) / (best - inaction)
        if (best - inaction) > 0 else np.nan
    )

    septic_ids = [
        pid for pid in sampled_ids
        if patient_cache[pid]["septic"] == 1
    ]
    nonseptic_ids = [
        pid for pid in sampled_ids
        if patient_cache[pid]["septic"] == 0
    ]

    detection_rate = np.mean([
        patient_cache[pid][f"{model_key}_det"]
        for pid in septic_ids
    ])

    nonseptic_any_alert_rate = np.mean([
        patient_cache[pid][f"{model_key}_any"]
        for pid in nonseptic_ids
    ])

    false_alert_episodes = sum(
        patient_cache[pid][f"{model_key}_ep"]
        for pid in nonseptic_ids
    )
    nonseptic_hours = sum(
        patient_cache[pid]["hours"]
        for pid in nonseptic_ids
    )

    false_alert_ep_100_days = (
        false_alert_episodes /
        (nonseptic_hours / 24.0) * 100
    )

    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "normalized_physionet_utility": utility,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "F1": f1,
        "septic_patient_detection_rate": detection_rate,
        "nonseptic_patients_with_any_alert_rate":
            nonseptic_any_alert_rate,
        "false_alert_episodes_per_100_nonseptic_patient_days":
            false_alert_ep_100_days,
    }


bootstrap_rows = []

for rep in range(1, BOOTSTRAP_REPS + 1):
    sampled_ids = rng.choice(
        patient_ids,
        size=len(patient_ids),
        replace=True
    )

    # Skip a pathological bootstrap sample if it contains only one label class.
    sampled_labels = np.concatenate(
        [patient_cache[pid]["labels"] for pid in sampled_ids]
    )
    if len(np.unique(sampled_labels)) < 2:
        continue

    ma = metrics_from_sample(sampled_ids, "a")
    mb = metrics_from_sample(sampled_ids, "b")

    row = {"bootstrap_rep": rep}

    for metric, value in ma.items():
        row[f"Model_A_{metric}"] = value

    for metric, value in mb.items():
        row[f"Model_B_{metric}"] = value
        row[f"Delta_B_minus_A_{metric}"] = value - ma[metric]

    bootstrap_rows.append(row)

    if rep == 1 or rep % 50 == 0 or rep == BOOTSTRAP_REPS:
        print(f"Completed bootstrap replicate {rep} / {BOOTSTRAP_REPS}")

boot = pd.DataFrame(bootstrap_rows)
boot.to_csv(
    OUTPUT_DIR / "20_hospitalB_patient_bootstrap_replicates.csv",
    index=False
)

metrics = [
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

summary_rows = []

for metric in metrics:
    for prefix, label in [
        ("Model_A", "Model A - bedside"),
        ("Model_B", "Model B - full clinical"),
        ("Delta_B_minus_A", "Model B minus Model A"),
    ]:
        col = f"{prefix}_{metric}"
        values = boot[col].dropna()

        summary_rows.append({
            "metric": metric,
            "estimate_type": label,
            "bootstrap_mean": float(values.mean()),
            "ci_2_5_percent": float(values.quantile(0.025)),
            "ci_97_5_percent": float(values.quantile(0.975)),
            "bootstrap_replicates": int(len(values)),
        })

summary = pd.DataFrame(summary_rows)
summary.to_csv(
    OUTPUT_DIR / "20_hospitalB_bootstrap_95CI_summary.csv",
    index=False
)

# Compact table for the most important publication metrics
key_metrics = [
    "AUROC",
    "AUPRC",
    "normalized_physionet_utility",
    "sensitivity",
    "specificity",
    "septic_patient_detection_rate",
    "nonseptic_patients_with_any_alert_rate",
    "false_alert_episodes_per_100_nonseptic_patient_days",
]

key_summary = summary[
    summary["metric"].isin(key_metrics)
].copy()

print("\n" + "=" * 100)
print("PHASE 20 HOSPITAL B BOOTSTRAP 95% CONFIDENCE INTERVALS")
print("=" * 100)

for metric in key_metrics:
    print(f"\n{metric}")
    subset = key_summary[
        key_summary["metric"] == metric
    ]
    print(
        subset[
            [
                "estimate_type",
                "bootstrap_mean",
                "ci_2_5_percent",
                "ci_97_5_percent",
            ]
        ].to_string(
            index=False,
            formatters={
                "bootstrap_mean": "{:.6f}".format,
                "ci_2_5_percent": "{:.6f}".format,
                "ci_97_5_percent": "{:.6f}".format,
            }
        )
    )

metadata = {
    "phase": 20,
    "cohort": "Hospital B external validation",
    "bootstrap_unit": "patient",
    "paired_model_comparison": True,
    "bootstrap_replicates_requested": BOOTSTRAP_REPS,
    "bootstrap_replicates_completed": int(len(boot)),
    "random_seed": SEED,
    "confidence_interval": "percentile 95% CI",
    "models_refitted": False,
    "thresholds_retuned": False,
}

with open(
    OUTPUT_DIR / "20_bootstrap_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Resampling was performed at the PATIENT level, preserving within-patient hourly correlation.")
print("2. Model A and Model B were compared on the SAME bootstrap patient samples.")
print("3. No model was refitted and no threshold was changed.")
print("4. These confidence intervals quantify uncertainty in the frozen Hospital B external-validation results.")
