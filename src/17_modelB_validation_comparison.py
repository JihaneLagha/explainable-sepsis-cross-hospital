from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    brier_score_loss,
)
from sklearn.utils.class_weight import compute_sample_weight

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DATA_DIR = BASE_DIR / "model_data_modelB"
MODEL_A_RESULT_DIR = BASE_DIR / "results" / "phase13_physionet_utility_thresholds"
OUTPUT_DIR = BASE_DIR / "results" / "phase17_modelB_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = MODEL_DATA_DIR / "16_A_train_modelB.pkl.gz"
VAL_FILE = MODEL_DATA_DIR / "16_A_validation_modelB.pkl.gz"
FEATURE_FILE = MODEL_DATA_DIR / "16_modelB_final_model_features.csv"

TARGET = "SepsisLabel"
SEED = 42

# Official PhysioNet/CinC Challenge 2019 utility parameters
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

print("=" * 96)
print("PHASE 17 - FULL CLINICAL MODEL B: TRAINING + VALIDATION MODEL COMPARISON")
print("=" * 96)

# ----------------------------------------------------------------------
# Load frozen Model B feature definition and data
# ----------------------------------------------------------------------
features_df = pd.read_csv(FEATURE_FILE)
FEATURES = features_df["feature"].tolist()

train = pd.read_pickle(TRAIN_FILE, compression="gzip")
val = pd.read_pickle(VAL_FILE, compression="gzip")

X_train = train[FEATURES].copy()
y_train = train[TARGET].astype(int).copy()

X_val = val[FEATURES].copy()
y_val = val[TARGET].astype(int).copy()

print(f"\nModel B features: {len(FEATURES)}")
print(f"Training rows: {len(train):,}")
print(f"Validation rows: {len(val):,}")
print(f"Training positive prevalence: {y_train.mean()*100:.3f}%")
print(f"Validation positive prevalence: {y_val.mean()*100:.3f}%")

# Binary features are missingness indicators plus Gender.
BINARY_FEATURES = [
    f for f in FEATURES
    if f.endswith("_missing") or f == "Gender"
]
CONTINUOUS_FEATURES = [
    f for f in FEATURES
    if f not in BINARY_FEATURES
]

# ----------------------------------------------------------------------
# Official utility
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

# Precompute normalization constants from validation labels.
inaction_utility = 0.0
best_utility = 0.0

for _, g in val.groupby("patient_id", sort=False):
    g = g.sort_values("ICULOS")
    labels = g[TARGET].astype(int).to_numpy()

    inaction = np.zeros(len(labels), dtype=int)
    inaction_utility += compute_prediction_utility(labels, inaction)

    if np.any(labels):
        t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
        best = np.zeros(len(labels), dtype=int)
        start = max(0, t_sepsis + DT_EARLY)
        end = min(t_sepsis + DT_LATE + 1, len(labels))
        best[start:end] = 1
    else:
        best = np.zeros(len(labels), dtype=int)

    best_utility += compute_prediction_utility(labels, best)

normalization_denominator = best_utility - inaction_utility
if normalization_denominator <= 0:
    raise ValueError("Invalid utility normalization denominator")

print(f"\nValidation inaction utility: {inaction_utility:.6f}")
print(f"Validation best achievable utility: {best_utility:.6f}")

def normalized_utility_from_predictions(binary_predictions):
    work = val[["patient_id", "ICULOS", TARGET]].copy()
    work["prediction"] = np.asarray(binary_predictions, dtype=int)

    observed = 0.0
    for _, g in work.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS")
        observed += compute_prediction_utility(
            g[TARGET].astype(int).to_numpy(),
            g["prediction"].astype(int).to_numpy()
        )

    return (
        observed - inaction_utility
    ) / normalization_denominator

def count_alert_episodes(binary):
    p = np.asarray(binary, dtype=int)
    if len(p) == 0:
        return 0
    return int(
        np.sum((p == 1) & np.r_[True, p[:-1] == 0])
    )

def patient_alert_metrics(binary_predictions):
    work = val[["patient_id", "ICULOS", TARGET]].copy()
    work["prediction"] = np.asarray(binary_predictions, dtype=int)

    septic_detected = []
    nonseptic_any_alert = []
    nonseptic_episodes = 0
    nonseptic_hours = 0

    for _, g in work.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS")
        septic = bool((g[TARGET] == 1).any())

        if septic:
            detected = bool(
                (
                    (g[TARGET] == 1) &
                    (g["prediction"] == 1)
                ).any()
            )
            septic_detected.append(int(detected))
        else:
            nonseptic_any_alert.append(
                int((g["prediction"] == 1).any())
            )
            nonseptic_episodes += count_alert_episodes(
                g["prediction"].to_numpy()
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
                if nonseptic_days else np.nan
            ),
    }

def optimize_utility_threshold(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)

    thresholds = np.unique(
        np.concatenate([
            np.linspace(0.001, 0.999, 999),
            np.quantile(
                probabilities,
                np.linspace(0.001, 0.999, 300)
            )
        ])
    )
    thresholds = thresholds[
        (thresholds >= 0.0) & (thresholds <= 1.0)
    ]

    rows = []

    for threshold in thresholds:
        binary = (probabilities >= threshold).astype(int)
        utility = normalized_utility_from_predictions(binary)

        rows.append({
            "threshold": float(threshold),
            "normalized_physionet_utility": float(utility),
        })

    curve = pd.DataFrame(rows)
    best = curve.loc[
        curve["normalized_physionet_utility"].idxmax()
    ]

    return (
        float(best["threshold"]),
        float(best["normalized_physionet_utility"]),
        curve
    )

def evaluate_model(model_name, model, use_sample_weight=False):
    print("\n" + "-" * 96)
    print(f"Training {model_name}")
    print("-" * 96)

    start = time.time()

    if use_sample_weight:
        sample_weight = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )
        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weight
        )
    else:
        model.fit(X_train, y_train)

    fit_seconds = time.time() - start

    prob = model.predict_proba(X_val)[:, 1]

    auroc = roc_auc_score(y_val, prob)
    auprc = average_precision_score(y_val, prob)
    brier = brier_score_loss(y_val, prob)

    threshold, utility, curve = optimize_utility_threshold(prob)
    binary = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        binary,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = f1_score(y_val, binary, zero_division=0)

    alerts = patient_alert_metrics(binary)

    result = {
        "model": model_name,
        "fit_seconds": fit_seconds,
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "utility_optimal_threshold": threshold,
        "normalized_physionet_utility": utility,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        **alerts,
    }

    print(f"AUROC: {auroc:.6f}")
    print(f"AUPRC: {auprc:.6f}")
    print(f"Brier: {brier:.6f}")
    print(f"Utility-optimal threshold: {threshold:.6f}")
    print(f"Normalized PhysioNet utility: {utility:.6f}")
    print(
        f"Sensitivity={sensitivity:.4f}, "
        f"Specificity={specificity:.4f}, "
        f"Precision={precision:.4f}, "
        f"F1={f1:.4f}"
    )
    print(
        "Septic-patient detection rate: "
        f"{alerts['septic_patient_detection_rate']:.4f}"
    )
    print(
        "Non-septic patients with any alert: "
        f"{alerts['nonseptic_patients_with_any_alert_rate']:.4f}"
    )

    curve.to_csv(
        OUTPUT_DIR / f"17_{model_name}_utility_threshold_curve.csv",
        index=False
    )

    predictions = val[
        ["patient_id", "source_set", "ICULOS", TARGET]
    ].copy()
    predictions["predicted_probability"] = prob
    predictions["prediction"] = binary

    predictions.to_pickle(
        OUTPUT_DIR / f"17_{model_name}_validation_predictions.pkl.gz",
        compression="gzip"
    )

    joblib.dump(
        model,
        OUTPUT_DIR / f"17_{model_name}_model.joblib"
    )

    return result, model

# ----------------------------------------------------------------------
# Logistic Regression
# ----------------------------------------------------------------------
log_preprocessor = ColumnTransformer(
    transformers=[
        ("continuous", StandardScaler(), CONTINUOUS_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)

logistic = Pipeline([
    ("preprocessor", log_preprocessor),
    (
        "model",
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED,
            solver="liblinear",
        )
    ),
])

log_metrics, log_model = evaluate_model(
    "logistic_regression",
    logistic,
)

# ----------------------------------------------------------------------
# Random Forest -- same architecture used for Model A
# ----------------------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=250,
    max_depth=14,
    min_samples_leaf=20,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=-1,
)

rf_metrics, rf_model = evaluate_model(
    "random_forest",
    rf,
)

# ----------------------------------------------------------------------
# Histogram Gradient Boosting -- same architecture used for Model A
# ----------------------------------------------------------------------
hgb = HistGradientBoostingClassifier(
    learning_rate=0.06,
    max_iter=250,
    max_leaf_nodes=31,
    min_samples_leaf=30,
    l2_regularization=1.0,
    random_state=SEED,
)

hgb_metrics, hgb_model = evaluate_model(
    "hist_gradient_boosting",
    hgb,
    use_sample_weight=True,
)

# ----------------------------------------------------------------------
# Random Forest importance for descriptive review
# ----------------------------------------------------------------------
rf_importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf_model.feature_importances_,
}).sort_values("importance", ascending=False)

rf_importance.to_csv(
    OUTPUT_DIR / "17_random_forest_feature_importance.csv",
    index=False
)

# ----------------------------------------------------------------------
# Model B comparison
# ----------------------------------------------------------------------
comparison = pd.DataFrame([
    log_metrics,
    rf_metrics,
    hgb_metrics,
]).sort_values(
    ["normalized_physionet_utility", "AUPRC", "AUROC"],
    ascending=False
).reset_index(drop=True)

comparison.to_csv(
    OUTPUT_DIR / "17_modelB_validation_comparison.csv",
    index=False
)

# ----------------------------------------------------------------------
# Direct Model A vs Model B validation benchmark
# ----------------------------------------------------------------------
model_a_path = (
    MODEL_A_RESULT_DIR /
    "13_model_comparison_utility_optimized.csv"
)

a_vs_b_rows = []

if model_a_path.exists():
    model_a = pd.read_csv(model_a_path)

    a_hgb = model_a[
        model_a["model"] == "hist_gradient_boosting"
    ]

    if len(a_hgb) == 1:
        r = a_hgb.iloc[0]

        a_vs_b_rows.append({
            "feature_set": "Model A - bedside",
            "model": "hist_gradient_boosting",
            "AUROC": float(r["AUROC"]),
            "AUPRC": float(r["AUPRC"]),
            "normalized_physionet_utility":
                float(r["normalized_physionet_utility"]),
            "threshold":
                float(r["utility_optimal_threshold"]),
            "sensitivity": float(r["sensitivity"]),
            "specificity": float(r["specificity"]),
            "precision": float(r["precision"]),
            "f1": float(r["f1"]),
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

best_b = comparison.iloc[0]

a_vs_b_rows.append({
    "feature_set": "Model B - full clinical",
    "model": best_b["model"],
    "AUROC": best_b["AUROC"],
    "AUPRC": best_b["AUPRC"],
    "normalized_physionet_utility":
        best_b["normalized_physionet_utility"],
    "threshold": best_b["utility_optimal_threshold"],
    "sensitivity": best_b["sensitivity"],
    "specificity": best_b["specificity"],
    "precision": best_b["precision"],
    "f1": best_b["f1"],
    "septic_patient_detection_rate":
        best_b["septic_patient_detection_rate"],
    "nonseptic_patients_with_any_alert_rate":
        best_b["nonseptic_patients_with_any_alert_rate"],
    "false_alert_episodes_per_100_nonseptic_patient_days":
        best_b[
            "false_alert_episodes_per_100_nonseptic_patient_days"
        ],
})

a_vs_b = pd.DataFrame(a_vs_b_rows)
a_vs_b.to_csv(
    OUTPUT_DIR / "17_modelA_vs_modelB_validation.csv",
    index=False
)

metadata = {
    "phase": 17,
    "feature_set": "Model B - full clinical",
    "training_partition": "A_train",
    "validation_partition": "A_validation",
    "internal_test_used": False,
    "external_test_B_used": False,
    "feature_count": len(FEATURES),
    "threshold_selection":
        "Maximize normalized PhysioNet/CinC 2019 utility on A_validation",
    "models":
        ["logistic_regression", "random_forest", "hist_gradient_boosting"],
    "hyperparameter_policy":
        "Same model architectures/hyperparameters used for Model A for a fair feature-set comparison",
    "random_seed": SEED,
}

with open(
    OUTPUT_DIR / "17_phase_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

# ----------------------------------------------------------------------
# Console output
# ----------------------------------------------------------------------
print("\n" + "=" * 96)
print("PHASE 17 MODEL B VALIDATION COMPARISON")
print("=" * 96)

print(
    comparison[
        [
            "model",
            "AUROC",
            "AUPRC",
            "Brier",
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

print("\nTop Random Forest Model B feature importance:")
print(
    rf_importance.head(20).to_string(index=False)
)

if len(a_vs_b) >= 2:
    print("\nModel A vs best Model B on the SAME validation cohort:")
    print(
        a_vs_b[
            [
                "feature_set",
                "model",
                "AUROC",
                "AUPRC",
                "normalized_physionet_utility",
                "sensitivity",
                "specificity",
                "septic_patient_detection_rate",
                "nonseptic_patients_with_any_alert_rate",
                "false_alert_episodes_per_100_nonseptic_patient_days",
            ]
        ].to_string(index=False)
    )

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. All models were fitted on A_train only.")
print("2. Thresholds and model selection used A_validation only.")
print("3. A_internal_test was NOT used.")
print("4. B_external_test was NOT used.")
print("5. Model A and Model B use the same Hospital A patient partitions.")
