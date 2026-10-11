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

MODEL_DATA_DIR = BASE_DIR / "model_data"
MODEL_DIR = BASE_DIR / "results" / "phase11_tree_model_comparison"
THRESHOLD_DIR = BASE_DIR / "results" / "phase13_physionet_utility_thresholds"
OUTPUT_DIR = BASE_DIR / "results" / "phase14_internal_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILE = MODEL_DATA_DIR / "09_A_internal_test_modelA.pkl.gz"
MODEL_FILE = MODEL_DIR / "11_hist_gradient_boosting_model.joblib"
THRESHOLD_FILE = THRESHOLD_DIR / "13_model_comparison_utility_optimized.csv"

FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing"
]

TARGET = "SepsisLabel"

# Official PhysioNet/CinC Challenge 2019 utility parameters
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

print("=" * 94)
print("PHASE 14 - FROZEN MODEL EVALUATION ON A_INTERNAL_TEST")
print("=" * 94)

# ----------------------------------------------------------------------
# Load frozen model, frozen threshold, and untouched internal test
# ----------------------------------------------------------------------
if not TEST_FILE.exists():
    raise FileNotFoundError(TEST_FILE)
if not MODEL_FILE.exists():
    raise FileNotFoundError(MODEL_FILE)
if not THRESHOLD_FILE.exists():
    raise FileNotFoundError(THRESHOLD_FILE)

test = pd.read_pickle(TEST_FILE, compression="gzip")
model = joblib.load(MODEL_FILE)

threshold_table = pd.read_csv(THRESHOLD_FILE)
selected_row = threshold_table[
    threshold_table["model"] == "hist_gradient_boosting"
]

if len(selected_row) != 1:
    raise ValueError("Could not uniquely identify HistGradientBoosting threshold")

FROZEN_THRESHOLD = float(
    selected_row.iloc[0]["utility_optimal_threshold"]
)

print(f"\nFrozen model: HistGradientBoosting")
print(f"Frozen threshold: {FROZEN_THRESHOLD:.6f}")
print(f"Internal test rows: {len(test):,}")
print(f"Internal test patients: {test['patient_id'].nunique():,}")

X_test = test[FEATURES].copy()
y_test = test[TARGET].astype(int).copy()

# ----------------------------------------------------------------------
# Predict WITHOUT refitting
# ----------------------------------------------------------------------
prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= FROZEN_THRESHOLD).astype(int)

# ----------------------------------------------------------------------
# Row-level metrics
# ----------------------------------------------------------------------
auroc = roc_auc_score(y_test, prob)
auprc = average_precision_score(y_test, prob)
brier = brier_score_loss(y_test, prob)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    pred,
    labels=[0, 1]
).ravel()

sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
specificity = tn / (tn + fp) if (tn + fp) else np.nan
precision = tp / (tp + fp) if (tp + fp) else np.nan
npv = tn / (tn + fn) if (tn + fn) else np.nan
f1 = f1_score(y_test, pred, zero_division=0)

# ----------------------------------------------------------------------
# Exact official-style utility function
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

    u = np.zeros(n)

    for t in range(n):
        if t <= t_sepsis + dt_late:

            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(
                        m_1 * (t - t_sepsis) + b_1,
                        u_fp
                    )
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2

            elif (not is_septic) and predictions[t]:
                u[t] = u_fp

            elif is_septic and (not predictions[t]):
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3

            elif (not is_septic) and (not predictions[t]):
                u[t] = u_tn

    return np.sum(u)

# ----------------------------------------------------------------------
# Patient-level utility and alert analysis
# ----------------------------------------------------------------------
eval_df = test[
    ["patient_id", "source_set", "ICULOS", "SepsisLabel"]
].copy()

eval_df["predicted_probability"] = prob
eval_df["prediction"] = pred

observed_utility = 0.0
best_utility = 0.0
inaction_utility = 0.0

patient_rows = []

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

for patient_id, g in eval_df.groupby("patient_id", sort=False):

    g = g.sort_values("ICULOS").reset_index(drop=True)

    labels = g["SepsisLabel"].astype(int).to_numpy()
    preds = g["prediction"].astype(int).to_numpy()

    observed_utility += compute_prediction_utility(labels, preds)

    inaction_preds = np.zeros(len(labels), dtype=int)
    inaction_utility += compute_prediction_utility(
        labels,
        inaction_preds
    )

    if np.any(labels):
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
        best_preds = np.zeros(len(labels), dtype=int)

        start = max(0, t_sepsis + DT_EARLY)
        end = min(t_sepsis + DT_LATE + 1, len(labels))

        best_preds[start:end] = 1
    else:
        best_preds = np.zeros(len(labels), dtype=int)

    best_utility += compute_prediction_utility(
        labels,
        best_preds
    )

    septic = int(np.any(labels))
    any_alert = int(np.any(preds))
    episodes = count_alert_episodes(preds)

    if septic:
        positive_window = (
            (g["SepsisLabel"] == 1) &
            (g["prediction"] == 1)
        )

        detected_in_positive_window = int(
            positive_window.any()
        )
    else:
        detected_in_positive_window = np.nan

    patient_rows.append({
        "patient_id": patient_id,
        "septic_patient": septic,
        "any_alert": any_alert,
        "alert_episodes": episodes,
        "detected_in_positive_window":
            detected_in_positive_window,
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
    septic_df["detected_in_positive_window"].mean()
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

# ----------------------------------------------------------------------
# Save results
# ----------------------------------------------------------------------
metrics = pd.DataFrame([{
    "cohort": "A_internal_test",
    "model": "hist_gradient_boosting",
    "frozen_threshold": FROZEN_THRESHOLD,
    "patients": int(test["patient_id"].nunique()),
    "rows": int(len(test)),
    "positive_rows": int(y_test.sum()),
    "positive_row_percent": float(y_test.mean() * 100),
    "AUROC": auroc,
    "AUPRC": auprc,
    "Brier": brier,
    "normalized_physionet_utility": normalized_utility,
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
}])

metrics.to_csv(
    OUTPUT_DIR / "14_internal_test_metrics.csv",
    index=False
)

patient_df.to_csv(
    OUTPUT_DIR / "14_internal_test_patient_details.csv",
    index=False
)

prediction_output = eval_df[
    [
        "patient_id",
        "source_set",
        "ICULOS",
        "SepsisLabel",
        "predicted_probability",
        "prediction",
    ]
].copy()

prediction_output.to_pickle(
    OUTPUT_DIR / "14_internal_test_predictions.pkl.gz",
    compression="gzip"
)

metadata = {
    "phase": 14,
    "model": "HistGradientBoostingClassifier",
    "model_source":
        str(MODEL_FILE),
    "threshold_source":
        str(THRESHOLD_FILE),
    "threshold_frozen_from":
        "A_validation only",
    "frozen_threshold":
        FROZEN_THRESHOLD,
    "evaluation_cohort":
        "A_internal_test",
    "model_refit_on_internal_test":
        False,
    "threshold_retuned_on_internal_test":
        False,
    "external_test_B_used":
        False,
}

with open(
    OUTPUT_DIR / "14_internal_test_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

# ----------------------------------------------------------------------
# Console output
# ----------------------------------------------------------------------
print("\n" + "=" * 94)
print("PHASE 14 INTERNAL TEST RESULTS")
print("=" * 94)

print(
    metrics[
        [
            "cohort",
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
print(f"  TP: {tp:,}")
print(f"  FP: {fp:,}")
print(f"  TN: {tn:,}")
print(f"  FN: {fn:,}")

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. The model was NOT refitted.")
print("2. The threshold was NOT changed.")
print("3. This is the first evaluation on A_internal_test.")
print("4. B_external_test remains completely untouched.")
