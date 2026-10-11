from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DATA_DIR = BASE_DIR / "model_data"
LOG_DIR = BASE_DIR / "results" / "phase10_logistic_baseline"
TREE_DIR = BASE_DIR / "results" / "phase11_tree_model_comparison"
OUTPUT_DIR = BASE_DIR / "results" / "phase13_physionet_utility_thresholds"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_FILE = MODEL_DATA_DIR / "09_A_validation_modelA.pkl.gz"

PRED_FILES = {
    "logistic_regression":
        LOG_DIR / "10_validation_predictions.pkl.gz",
    "random_forest":
        TREE_DIR / "11_random_forest_validation_predictions.pkl.gz",
    "hist_gradient_boosting":
        TREE_DIR / "11_hist_gradient_boosting_validation_predictions.pkl.gz",
}

# Official PhysioNet/CinC Challenge 2019 utility parameters
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

print("=" * 94)
print("PHASE 13 - PHYSIONET UTILITY-BASED THRESHOLD OPTIMIZATION")
print("=" * 94)

val = pd.read_pickle(VAL_FILE, compression="gzip").reset_index(drop=True)

for c in ["patient_id", "ICULOS", "SepsisLabel"]:
    if c not in val.columns:
        raise ValueError(f"Validation data missing required column: {c}")

# ----------------------------------------------------------------------
# Official utility implementation
# ----------------------------------------------------------------------
def utility_vector_for_patient(labels):
    labels = np.asarray(labels, dtype=int)

    if np.any(labels):
        is_septic = True
        # Official challenge relationship:
        # first positive label occurs at t_sepsis + DT_OPTIMAL
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
    else:
        is_septic = False
        t_sepsis = np.inf

    n = len(labels)

    m_1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b_1 = -m_1 * DT_EARLY

    m_2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b_2 = -m_2 * DT_LATE

    m_3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b_3 = -m_3 * DT_OPTIMAL

    # u_if_0[t]: utility if prediction at t is 0
    # u_if_1[t]: utility if prediction at t is 1
    u_if_0 = np.zeros(n, dtype=float)
    u_if_1 = np.zeros(n, dtype=float)

    for t in range(n):
        if t <= t_sepsis + DT_LATE:
            if is_septic:
                # Utility if predict 1
                if t <= t_sepsis + DT_OPTIMAL:
                    u_if_1[t] = max(
                        m_1 * (t - t_sepsis) + b_1,
                        U_FP
                    )
                elif t <= t_sepsis + DT_LATE:
                    u_if_1[t] = (
                        m_2 * (t - t_sepsis) + b_2
                    )

                # Utility if predict 0
                if t <= t_sepsis + DT_OPTIMAL:
                    u_if_0[t] = 0.0
                elif t <= t_sepsis + DT_LATE:
                    u_if_0[t] = (
                        m_3 * (t - t_sepsis) + b_3
                    )
            else:
                u_if_1[t] = U_FP
                u_if_0[t] = U_TN

    return u_if_0, u_if_1

# ----------------------------------------------------------------------
# Precompute row utility if prediction is 0 or 1, preserving patient order
# ----------------------------------------------------------------------
u0 = np.zeros(len(val), dtype=float)
u1 = np.zeros(len(val), dtype=float)

best_total = 0.0
inaction_total = 0.0

for patient_id, idx in val.groupby("patient_id", sort=False).groups.items():
    idx = np.asarray(list(idx), dtype=int)
    patient = val.loc[idx].sort_values("ICULOS")
    sorted_idx = patient.index.to_numpy()

    labels = patient["SepsisLabel"].astype(int).to_numpy()
    patient_u0, patient_u1 = utility_vector_for_patient(labels)

    u0[sorted_idx] = patient_u0
    u1[sorted_idx] = patient_u1

    # Inaction = predict 0 for every hour
    inaction_total += patient_u0.sum()

    # Official "best" prediction for normalization
    if np.any(labels):
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
        best_pred = np.zeros(len(labels), dtype=int)
        start = max(0, t_sepsis + DT_EARLY)
        end = min(t_sepsis + DT_LATE + 1, len(labels))
        best_pred[start:end] = 1
    else:
        best_pred = np.zeros(len(labels), dtype=int)

    best_total += np.where(
        best_pred == 1,
        patient_u1,
        patient_u0
    ).sum()

denominator = best_total - inaction_total

if denominator <= 0:
    raise ValueError("Invalid utility normalization denominator")

print(f"\nInaction utility: {inaction_total:.6f}")
print(f"Best achievable utility: {best_total:.6f}")
print(f"Normalization denominator: {denominator:.6f}")

# ----------------------------------------------------------------------
# Helper metrics
# ----------------------------------------------------------------------
def count_alert_episodes(binary):
    p = np.asarray(binary, dtype=int)
    if len(p) == 0:
        return 0
    return int(np.sum((p == 1) & np.r_[True, p[:-1] == 0]))

def compute_alert_burden(pred_binary):
    temp = val[["patient_id", "ICULOS", "SepsisLabel"]].copy()
    temp["pred"] = pred_binary

    nonseptic_any_alert = []
    nonseptic_episodes = 0
    nonseptic_hours = 0

    septic_detected = []

    for _, g in temp.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS")

        septic = bool((g["SepsisLabel"] == 1).any())

        if septic:
            # Detection in the challenge positive-label window
            detected = bool(
                (
                    (g["SepsisLabel"] == 1) &
                    (g["pred"] == 1)
                ).any()
            )
            septic_detected.append(int(detected))
        else:
            any_alert = bool((g["pred"] == 1).any())
            nonseptic_any_alert.append(int(any_alert))
            nonseptic_episodes += count_alert_episodes(
                g["pred"].to_numpy()
            )
            nonseptic_hours += len(g)

    nonseptic_days = nonseptic_hours / 24.0

    return {
        "septic_patient_detection_rate":
            float(np.mean(septic_detected)),
        "nonseptic_patients_with_any_alert_rate":
            float(np.mean(nonseptic_any_alert)),
        "false_alert_episodes_per_100_nonseptic_patient_days":
            (
                nonseptic_episodes / nonseptic_days * 100
                if nonseptic_days > 0 else np.nan
            ),
    }

# ----------------------------------------------------------------------
# Optimize threshold by official normalized utility
# ----------------------------------------------------------------------
comparison_rows = []

for model_name, pred_path in PRED_FILES.items():
    print("\n" + "-" * 94)
    print(f"Optimizing utility threshold: {model_name}")
    print("-" * 94)

    pred_df = pd.read_pickle(
        pred_path,
        compression="gzip"
    ).reset_index(drop=True)

    if len(pred_df) != len(val):
        raise ValueError(f"{model_name}: row count mismatch")

    if not pred_df["patient_id"].equals(val["patient_id"]):
        raise ValueError(f"{model_name}: patient order mismatch")

    if not pred_df["SepsisLabel"].astype(int).equals(
        val["SepsisLabel"].astype(int)
    ):
        raise ValueError(f"{model_name}: label order mismatch")

    prob = pred_df["predicted_probability"].to_numpy(dtype=float)
    labels = val["SepsisLabel"].astype(int).to_numpy()

    # Use a dense threshold grid covering the full probability range.
    thresholds = np.unique(
        np.concatenate([
            np.linspace(0.001, 0.999, 999),
            np.quantile(
                prob,
                np.linspace(0.001, 0.999, 300)
            )
        ])
    )
    thresholds = thresholds[
        (thresholds >= 0.0) & (thresholds <= 1.0)
    ]

    utility_rows = []

    delta = u1 - u0
    base_utility = u0.sum()

    for threshold in thresholds:
        pred_binary = prob >= threshold

        observed_total = (
            base_utility +
            delta[pred_binary].sum()
        )

        normalized_utility = (
            observed_total - inaction_total
        ) / denominator

        utility_rows.append({
            "threshold": float(threshold),
            "unnormalized_utility": float(observed_total),
            "normalized_utility":
                float(normalized_utility),
        })

    utility_df = pd.DataFrame(utility_rows)

    best_idx = utility_df[
        "normalized_utility"
    ].idxmax()

    best_row = utility_df.loc[best_idx]
    best_threshold = float(best_row["threshold"])
    best_utility = float(best_row["normalized_utility"])

    binary = (prob >= best_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        binary,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else np.nan
    f1 = f1_score(labels, binary, zero_division=0)

    auroc = roc_auc_score(labels, prob)
    auprc = average_precision_score(labels, prob)

    alert = compute_alert_burden(binary)

    comparison_rows.append({
        "model": model_name,
        "AUROC": auroc,
        "AUPRC": auprc,
        "utility_optimal_threshold": best_threshold,
        "normalized_physionet_utility": best_utility,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        **alert,
    })

    utility_df.to_csv(
        OUTPUT_DIR /
        f"13_{model_name}_utility_threshold_curve.csv",
        index=False
    )

    print(f"Best utility threshold: {best_threshold:.6f}")
    print(f"Normalized PhysioNet utility: {best_utility:.6f}")
    print(
        f"Sensitivity={sensitivity:.4f}, "
        f"Specificity={specificity:.4f}, "
        f"Precision={precision:.4f}, "
        f"F1={f1:.4f}"
    )
    print(
        "Non-septic patients with any alert: "
        f"{alert['nonseptic_patients_with_any_alert_rate']:.4f}"
    )
    print(
        "False alert episodes / 100 non-septic patient-days: "
        f"{alert['false_alert_episodes_per_100_nonseptic_patient_days']:.3f}"
    )

comparison = pd.DataFrame(comparison_rows)
comparison = comparison.sort_values(
    ["normalized_physionet_utility", "AUPRC", "AUROC"],
    ascending=False
).reset_index(drop=True)

comparison.to_csv(
    OUTPUT_DIR / "13_model_comparison_utility_optimized.csv",
    index=False
)

metadata = {
    "phase": 13,
    "threshold_selection_dataset": "A_validation only",
    "internal_test_used": False,
    "external_test_B_used": False,
    "selection_primary_metric":
        "Official normalized PhysioNet/CinC 2019 utility",
    "utility_parameters": {
        "dt_early": DT_EARLY,
        "dt_optimal": DT_OPTIMAL,
        "dt_late": DT_LATE,
        "max_u_tp": MAX_U_TP,
        "min_u_fn": MIN_U_FN,
        "u_fp": U_FP,
        "u_tn": U_TN,
    },
}

with open(
    OUTPUT_DIR / "13_phase_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 94)
print("PHASE 13 UTILITY-OPTIMIZED MODEL COMPARISON")
print("=" * 94)

print(
    comparison[
        [
            "model",
            "AUROC",
            "AUPRC",
            "utility_optimal_threshold",
            "normalized_physionet_utility",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "septic_patient_detection_rate",
            "nonseptic_patients_with_any_alert_rate",
            "false_alert_episodes_per_100_nonseptic_patient_days",
        ]
    ].to_string(index=False)
)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Thresholds were optimized on A_validation only.")
print("2. The official PhysioNet/CinC 2019 utility parameters were used.")
print("3. A_internal_test remains untouched.")
print("4. B_external_test remains untouched.")
