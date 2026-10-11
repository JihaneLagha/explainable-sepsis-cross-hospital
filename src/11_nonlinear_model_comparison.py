from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
)
from sklearn.utils.class_weight import compute_sample_weight

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DATA_DIR = BASE_DIR / "model_data"
BASELINE_DIR = BASE_DIR / "results" / "phase10_logistic_baseline"
OUTPUT_DIR = BASE_DIR / "results" / "phase11_tree_model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = MODEL_DATA_DIR / "09_A_train_modelA.pkl.gz"
VAL_FILE = MODEL_DATA_DIR / "09_A_validation_modelA.pkl.gz"

FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing"
]

TARGET = "SepsisLabel"
SEED = 42
TARGET_SENSITIVITY = 0.80

print("=" * 88)
print("PHASE 11 - NONLINEAR MODEL COMPARISON (A_train -> A_validation ONLY)")
print("=" * 88)

train = pd.read_pickle(TRAIN_FILE, compression="gzip")
val = pd.read_pickle(VAL_FILE, compression="gzip")

X_train = train[FEATURES].copy()
y_train = train[TARGET].astype(int).copy()

X_val = val[FEATURES].copy()
y_val = val[TARGET].astype(int).copy()

print(f"\nTraining rows:   {len(train):,}")
print(f"Validation rows: {len(val):,}")
print(f"Training positive prevalence:   {y_train.mean()*100:.3f}%")
print(f"Validation positive prevalence: {y_val.mean()*100:.3f}%")

def threshold_table(y_true, prob):
    rows = []
    thresholds = np.linspace(0.001, 0.999, 999)

    for threshold in thresholds:
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true, pred, labels=[0, 1]
        ).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
        specificity = tn / (tn + fp) if (tn + fp) else np.nan
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        f1 = f1_score(y_true, pred, zero_division=0)

        rows.append({
            "threshold": float(threshold),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "f1": f1,
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        })

    return pd.DataFrame(rows)

def choose_threshold(tbl):
    eligible = tbl[tbl["sensitivity"] >= TARGET_SENSITIVITY].copy()

    if eligible.empty:
        chosen = tbl.loc[tbl["sensitivity"].idxmax()]
        reason = "highest achievable sensitivity"
    else:
        chosen = (
            eligible.sort_values(
                ["specificity", "precision", "threshold"],
                ascending=[False, False, False]
            )
            .iloc[0]
        )
        reason = (
            f"highest specificity while maintaining sensitivity >= "
            f"{TARGET_SENSITIVITY:.2f}"
        )

    return chosen, reason

def evaluate_model(name, model, X_train, y_train, X_val, y_val, sample_weight=None):
    print("\n" + "-" * 88)
    print(f"Training {name}")
    print("-" * 88)

    t0 = time.time()

    if sample_weight is None:
        model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train, sample_weight=sample_weight)

    elapsed = time.time() - t0

    prob = model.predict_proba(X_val)[:, 1]

    auroc = roc_auc_score(y_val, prob)
    auprc = average_precision_score(y_val, prob)
    brier = brier_score_loss(y_val, prob)

    tbl = threshold_table(y_val, prob)
    chosen, reason = choose_threshold(tbl)
    threshold = float(chosen["threshold"])

    metrics = {
        "model": name,
        "fit_seconds": elapsed,
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "selected_threshold": threshold,
        "threshold_rule": reason,
        "sensitivity": float(chosen["sensitivity"]),
        "specificity": float(chosen["specificity"]),
        "precision": float(chosen["precision"]),
        "f1": float(chosen["f1"]),
        "tp": int(chosen["tp"]),
        "fp": int(chosen["fp"]),
        "tn": int(chosen["tn"]),
        "fn": int(chosen["fn"]),
    }

    print(f"AUROC: {auroc:.6f}")
    print(f"AUPRC: {auprc:.6f}")
    print(f"Brier: {brier:.6f}")
    print(f"Selected threshold: {threshold:.3f}")
    print(
        f"Sensitivity={metrics['sensitivity']:.4f}, "
        f"Specificity={metrics['specificity']:.4f}, "
        f"Precision={metrics['precision']:.4f}, "
        f"F1={metrics['f1']:.4f}"
    )

    tbl.to_csv(
        OUTPUT_DIR / f"11_{name}_validation_thresholds.csv",
        index=False
    )

    pred_out = val[
        ["patient_id", "source_set", "SepsisLabel"]
    ].copy()
    pred_out["predicted_probability"] = prob
    pred_out["pred_selected_threshold"] = (
        prob >= threshold
    ).astype(int)

    pred_out.to_pickle(
        OUTPUT_DIR / f"11_{name}_validation_predictions.pkl.gz",
        compression="gzip"
    )

    joblib.dump(
        model,
        OUTPUT_DIR / f"11_{name}_model.joblib"
    )

    return metrics, model

# ----------------------------------------------------------------------
# Random Forest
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
    X_train,
    y_train,
    X_val,
    y_val,
)

# ----------------------------------------------------------------------
# Histogram Gradient Boosting
# Uses balanced row weights computed ONLY from A_train.
# ----------------------------------------------------------------------
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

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
    X_train,
    y_train,
    X_val,
    y_val,
    sample_weight=sample_weights,
)

# ----------------------------------------------------------------------
# Feature importance from Random Forest
# ----------------------------------------------------------------------
rf_importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf_model.feature_importances_,
}).sort_values("importance", ascending=False)

rf_importance.to_csv(
    OUTPUT_DIR / "11_random_forest_feature_importance.csv",
    index=False
)

# ----------------------------------------------------------------------
# Bring forward Logistic Regression baseline metrics, if available
# ----------------------------------------------------------------------
comparison_rows = []

baseline_metrics_path = BASELINE_DIR / "10_validation_metrics.csv"
if baseline_metrics_path.exists():
    baseline = pd.read_csv(baseline_metrics_path)

    selected = baseline[
        baseline["operating_point"] == "validation_selected"
    ]

    if len(selected) == 1:
        r = selected.iloc[0]
        comparison_rows.append({
            "model": "logistic_regression",
            "AUROC": float(r["AUROC"]),
            "AUPRC": float(r["AUPRC"]),
            "Brier": float(r["Brier"]),
            "selected_threshold": float(r["threshold"]),
            "sensitivity": float(r["sensitivity_recall"]),
            "specificity": float(r["specificity"]),
            "precision": float(r["precision_ppv"]),
            "f1": float(r["f1"]),
        })

for metrics in [rf_metrics, hgb_metrics]:
    comparison_rows.append({
        "model": metrics["model"],
        "AUROC": metrics["AUROC"],
        "AUPRC": metrics["AUPRC"],
        "Brier": metrics["Brier"],
        "selected_threshold": metrics["selected_threshold"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
    })

comparison = pd.DataFrame(comparison_rows)

# Rank primarily by AUPRC, then AUROC.
comparison["AUPRC_rank"] = comparison["AUPRC"].rank(
    ascending=False,
    method="min"
)
comparison["AUROC_rank"] = comparison["AUROC"].rank(
    ascending=False,
    method="min"
)

comparison = comparison.sort_values(
    ["AUPRC", "AUROC"],
    ascending=False
).reset_index(drop=True)

comparison.to_csv(
    OUTPUT_DIR / "11_model_validation_comparison.csv",
    index=False
)

metadata = {
    "phase": 11,
    "training_partition": "A_train",
    "validation_partition": "A_validation",
    "internal_test_used": False,
    "external_test_B_used": False,
    "selection_primary_metric": "AUPRC",
    "selection_secondary_metric": "AUROC",
    "threshold_target_sensitivity": TARGET_SENSITIVITY,
    "random_seed": SEED,
    "features": FEATURES,
}

with open(
    OUTPUT_DIR / "11_phase_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 88)
print("PHASE 11 VALIDATION COMPARISON")
print("=" * 88)
print(
    comparison[
        [
            "model", "AUROC", "AUPRC", "Brier",
            "selected_threshold", "sensitivity",
            "specificity", "precision", "f1"
        ]
    ].to_string(index=False)
)

print("\nRandom Forest feature importance:")
print(rf_importance.head(15).to_string(index=False))

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Models were fitted only on A_train.")
print("2. Comparison and threshold selection used only A_validation.")
print("3. A_internal_test remains untouched.")
print("4. B_external_test remains untouched.")
print("5. AUPRC is the primary model-comparison metric because the outcome is highly imbalanced.")
