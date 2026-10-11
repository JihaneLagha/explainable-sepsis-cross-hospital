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

MODEL_DATA_DIR = BASE_DIR / "model_data_modelB"
MODEL_DIR = BASE_DIR / "results" / "phase17_modelB_validation"
MODEL_A_INTERNAL_DIR = BASE_DIR / "results" / "phase14_internal_test"
OUTPUT_DIR = BASE_DIR / "results" / "phase18_modelB_internal_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILE = MODEL_DATA_DIR / "16_A_internal_test_modelB.pkl.gz"
FEATURE_FILE = MODEL_DATA_DIR / "16_modelB_final_model_features.csv"
MODEL_FILE = MODEL_DIR / "17_hist_gradient_boosting_model.joblib"
THRESHOLD_FILE = MODEL_DIR / "17_modelB_validation_comparison.csv"

TARGET = "SepsisLabel"

# Official PhysioNet/CinC Challenge 2019 utility parameters
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

print("=" * 96)
print("PHASE 18 - FROZEN MODEL B EVALUATION ON A_INTERNAL_TEST")
print("=" * 96)

# ----------------------------------------------------------------------
# Load frozen artifacts
# ----------------------------------------------------------------------
for path in [TEST_FILE, FEATURE_FILE, MODEL_FILE, THRESHOLD_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)

test = pd.read_pickle(TEST_FILE, compression="gzip")
features = pd.read_csv(FEATURE_FILE)["feature"].tolist()
model = joblib.load(MODEL_FILE)

threshold_table = pd.read_csv(THRESHOLD_FILE)
selected = threshold_table[
    threshold_table["model"] == "hist_gradient_boosting"
]

if len(selected) != 1:
    raise ValueError("Could not uniquely identify frozen HGB Model B row")

FROZEN_THRESHOLD = float(
    selected.iloc[0]["utility_optimal_threshold"]
)

print(f"\nFrozen Model B algorithm: HistGradientBoosting")
print(f"Frozen Model B threshold: {FROZEN_THRESHOLD:.6f}")
print(f"Feature count: {len(features)}")
print(f"Internal test patients: {test['patient_id'].nunique():,}")
print(f"Internal test rows: {len(test):,}")

X_test = test[features].copy()
y_test = test[TARGET].astype(int).copy()

# ----------------------------------------------------------------------
# Predict without any refitting or retuning
# ----------------------------------------------------------------------
prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= FROZEN_THRESHOLD).astype(int)

# ----------------------------------------------------------------------
# Row-level discrimination and classification metrics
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
# Official-style utility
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
                    utility[t] = m_2 * (t - t_sepsis) + b_2

            elif (not is_septic) and predictions[t]:
                utility[t] = u_fp

            elif is_septic and (not predictions[t]):
                if t <= t_sepsis + dt_optimal:
                    utility[t] = 0.0
                elif t <= t_sepsis + dt_late:
                    utility[t] = m_3 * (t - t_sepsis) + b_3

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

eval_df = test[
    ["patient_id", "source_set", "ICULOS", TARGET]
].copy()

eval_df["predicted_probability"] = prob
eval_df["prediction"] = pred

observed_utility = 0.0
inaction_utility = 0.0
best_utility = 0.0

patient_rows = []

for patient_id, g in eval_df.groupby("patient_id", sort=False):
    g = g.sort_values("ICULOS").reset_index(drop=True)

    labels = g[TARGET].astype(int).to_numpy()
    preds = g["prediction"].astype(int).to_numpy()

    observed_utility += compute_prediction_utility(
        labels, preds
    )

    inaction = np.zeros(len(labels), dtype=int)
    inaction_utility += compute_prediction_utility(
        labels, inaction
    )

    if np.any(labels):
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
        best = np.zeros(len(labels), dtype=int)

        start = max(0, t_sepsis + DT_EARLY)
        end = min(t_sepsis + DT_LATE + 1, len(labels))
        best[start:end] = 1
    else:
        best = np.zeros(len(labels), dtype=int)

    best_utility += compute_prediction_utility(
        labels, best
    )

    septic = int(np.any(labels))
    any_alert = int(np.any(preds))
    episodes = count_alert_episodes(preds)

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
# Save Model B internal-test metrics
# ----------------------------------------------------------------------
metrics = pd.DataFrame([{
    "cohort": "A_internal_test",
    "feature_set": "Model B - full clinical",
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
    OUTPUT_DIR / "18_modelB_internal_test_metrics.csv",
    index=False
)

patient_df.to_csv(
    OUTPUT_DIR / "18_modelB_internal_test_patient_details.csv",
    index=False
)

eval_df.to_pickle(
    OUTPUT_DIR / "18_modelB_internal_test_predictions.pkl.gz",
    compression="gzip"
)

# ----------------------------------------------------------------------
# Direct Model A vs Model B internal-test comparison
# ----------------------------------------------------------------------
comparison_rows = []

model_a_metrics_file = (
    MODEL_A_INTERNAL_DIR / "14_internal_test_metrics.csv"
)

if model_a_metrics_file.exists():
    a = pd.read_csv(model_a_metrics_file)

    if len(a) == 1:
        r = a.iloc[0]
        comparison_rows.append({
            "feature_set": "Model A - bedside",
            "model": r["model"],
            "threshold": float(r["frozen_threshold"]),
            "AUROC": float(r["AUROC"]),
            "AUPRC": float(r["AUPRC"]),
            "Brier": float(r["Brier"]),
            "normalized_physionet_utility":
                float(r["normalized_physionet_utility"]),
            "sensitivity": float(r["sensitivity"]),
            "specificity": float(r["specificity"]),
            "precision": float(r["precision"]),
            "F1": float(r["F1"]),
            "septic_patient_detection_rate":
                float(r["septic_patient_detection_rate"]),
            "nonseptic_patients_with_any_alert_rate":
                float(r["nonseptic_patients_with_any_alert_rate"]),
            "false_alert_episodes_per_100_nonseptic_patient_days":
                float(
                    r[
                        "false_alert_episodes_per_100_nonseptic_patient_days"
                    ]
                ),
        })

b = metrics.iloc[0]
comparison_rows.append({
    "feature_set": "Model B - full clinical",
    "model": b["model"],
    "threshold": float(b["frozen_threshold"]),
    "AUROC": float(b["AUROC"]),
    "AUPRC": float(b["AUPRC"]),
    "Brier": float(b["Brier"]),
    "normalized_physionet_utility":
        float(b["normalized_physionet_utility"]),
    "sensitivity": float(b["sensitivity"]),
    "specificity": float(b["specificity"]),
    "precision": float(b["precision"]),
    "F1": float(b["F1"]),
    "septic_patient_detection_rate":
        float(b["septic_patient_detection_rate"]),
    "nonseptic_patients_with_any_alert_rate":
        float(b["nonseptic_patients_with_any_alert_rate"]),
    "false_alert_episodes_per_100_nonseptic_patient_days":
        float(
            b[
                "false_alert_episodes_per_100_nonseptic_patient_days"
            ]
        ),
})

comparison = pd.DataFrame(comparison_rows)
comparison.to_csv(
    OUTPUT_DIR / "18_modelA_vs_modelB_internal_test.csv",
    index=False
)

# Delta table if both models available
if len(comparison) == 2:
    a_row = comparison[
        comparison["feature_set"] == "Model A - bedside"
    ].iloc[0]
    b_row = comparison[
        comparison["feature_set"] == "Model B - full clinical"
    ].iloc[0]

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

    delta = pd.DataFrame([
        {
            "metric": m,
            "Model_A": float(a_row[m]),
            "Model_B": float(b_row[m]),
            "Model_B_minus_Model_A":
                float(b_row[m] - a_row[m]),
        }
        for m in delta_metrics
    ])

    delta.to_csv(
        OUTPUT_DIR / "18_modelB_minus_modelA_internal_test_deltas.csv",
        index=False
    )

# ----------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------
metadata = {
    "phase": 18,
    "model": "HistGradientBoostingClassifier",
    "feature_set": "Model B - full clinical",
    "model_refitted_on_internal_test": False,
    "threshold_retuned_on_internal_test": False,
    "threshold_frozen_from": "A_validation only",
    "frozen_threshold": FROZEN_THRESHOLD,
    "evaluation_cohort": "A_internal_test",
    "B_external_test_used": False,
}

with open(
    OUTPUT_DIR / "18_modelB_internal_test_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

# ----------------------------------------------------------------------
# Console report
# ----------------------------------------------------------------------
print("\n" + "=" * 96)
print("PHASE 18 MODEL B INTERNAL TEST RESULTS")
print("=" * 96)

print(
    metrics[
        [
            "cohort",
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
print(f"  TP: {tp:,}")
print(f"  FP: {fp:,}")
print(f"  TN: {tn:,}")
print(f"  FN: {fn:,}")

if len(comparison) == 2:
    print("\nModel A vs Model B on the SAME internal test cohort:")
    print(
        comparison[
            [
                "feature_set",
                "model",
                "threshold",
                "AUROC",
                "AUPRC",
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

    print("\nModel B minus Model A deltas:")
    print(delta.to_string(index=False))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Model B was NOT refitted.")
print("2. The 0.515 validation-selected threshold was NOT changed.")
print("3. This is Model B's first evaluation on A_internal_test.")
print("4. Hospital B remains completely untouched.")
