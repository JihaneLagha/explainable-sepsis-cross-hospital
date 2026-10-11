from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    accuracy_score,
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DATA_DIR = BASE_DIR / "model_data"
OUTPUT_DIR = BASE_DIR / "results" / "phase10_logistic_baseline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = MODEL_DATA_DIR / "09_A_train_modelA.pkl.gz"
VAL_FILE = MODEL_DATA_DIR / "09_A_validation_modelA.pkl.gz"

FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "Gender", "ICULOS",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing"
]

CONTINUOUS_FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "Resp",
    "Age", "ICULOS"
]

BINARY_FEATURES = [
    "Gender",
    "HR_missing", "O2Sat_missing", "Temp_missing",
    "SBP_missing", "MAP_missing", "Resp_missing"
]

TARGET = "SepsisLabel"
SEED = 42
TARGET_SENSITIVITY = 0.80

print("=" * 84)
print("PHASE 10 - LOGISTIC REGRESSION BASELINE (TRAIN + VALIDATION ONLY)")
print("=" * 84)

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
train = pd.read_pickle(TRAIN_FILE, compression="gzip")
val = pd.read_pickle(VAL_FILE, compression="gzip")

X_train = train[FEATURES].copy()
y_train = train[TARGET].astype(int).copy()

X_val = val[FEATURES].copy()
y_val = val[TARGET].astype(int).copy()

print(f"\nTraining rows:   {len(train):,}")
print(f"Validation rows: {len(val):,}")
print(f"Training positive rows:   {int(y_train.sum()):,} ({y_train.mean()*100:.3f}%)")
print(f"Validation positive rows: {int(y_val.sum()):,} ({y_val.mean()*100:.3f}%)")

# ---------------------------------------------------------------------
# Leakage-safe scaling:
# StandardScaler is fit ONLY on A_train continuous variables.
# Binary indicators are passed through unchanged.
# ---------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("continuous", StandardScaler(), CONTINUOUS_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

# Balanced logistic regression is appropriate as a baseline because
# the positive hourly class is highly imbalanced.
model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=SEED,
    solver="liblinear"
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# ---------------------------------------------------------------------
# Fit on A_train ONLY
# ---------------------------------------------------------------------
print("\nFitting logistic regression...")
pipeline.fit(X_train, y_train)

# ---------------------------------------------------------------------
# Validation probabilities
# ---------------------------------------------------------------------
val_prob = pipeline.predict_proba(X_val)[:, 1]

auroc = roc_auc_score(y_val, val_prob)
auprc = average_precision_score(y_val, val_prob)
brier = brier_score_loss(y_val, val_prob)

print(f"\nValidation AUROC: {auroc:.6f}")
print(f"Validation AUPRC: {auprc:.6f}")
print(f"Validation Brier score: {brier:.6f}")

# ---------------------------------------------------------------------
# Threshold-selection table on VALIDATION ONLY
# ---------------------------------------------------------------------
threshold_rows = []

# Dense threshold grid plus 0.5 explicitly
thresholds = np.unique(np.concatenate([
    np.linspace(0.001, 0.999, 999),
    np.array([0.5])
]))

for threshold in thresholds:
    pred = (val_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = f1_score(y_val, pred, zero_division=0)
    f2 = (
        5 * precision * sensitivity /
        (4 * precision + sensitivity)
        if (4 * precision + sensitivity) > 0
        else 0.0
    )

    threshold_rows.append({
        "threshold": float(threshold),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "f2": f2,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    })

threshold_df = pd.DataFrame(threshold_rows)
threshold_df.to_csv(
    OUTPUT_DIR / "10_validation_threshold_table.csv",
    index=False
)

# Clinical operating threshold:
# among thresholds achieving at least TARGET_SENSITIVITY,
# choose the one with the highest specificity.
eligible = threshold_df[
    threshold_df["sensitivity"] >= TARGET_SENSITIVITY
].copy()

if eligible.empty:
    chosen = threshold_df.loc[
        threshold_df["sensitivity"].idxmax()
    ]
    threshold_reason = "highest achievable sensitivity"
else:
    chosen = (
        eligible.sort_values(
            ["specificity", "precision", "threshold"],
            ascending=[False, False, False]
        )
        .iloc[0]
    )
    threshold_reason = (
        f"highest specificity while maintaining sensitivity >= "
        f"{TARGET_SENSITIVITY:.2f}"
    )

chosen_threshold = float(chosen["threshold"])

# ---------------------------------------------------------------------
# Metrics at default 0.5 and chosen threshold
# ---------------------------------------------------------------------
def classification_metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan

    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "sensitivity_recall": sensitivity,
        "specificity": specificity,
        "precision_ppv": precision,
        "npv": npv,
        "f1": f1_score(y_true, pred, zero_division=0),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

default_metrics = classification_metrics(y_val, val_prob, 0.5)
selected_metrics = classification_metrics(
    y_val,
    val_prob,
    chosen_threshold
)

metrics_df = pd.DataFrame([
    {
        "operating_point": "default_0.5",
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        **default_metrics
    },
    {
        "operating_point": "validation_selected",
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        **selected_metrics
    },
])

metrics_df.to_csv(
    OUTPUT_DIR / "10_validation_metrics.csv",
    index=False
)

# ---------------------------------------------------------------------
# Coefficients in transformed feature space
# ---------------------------------------------------------------------
feature_names = pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

coefficients = pipeline.named_steps[
    "model"
].coef_[0]

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "odds_ratio_per_scaled_unit_or_binary_change": np.exp(coefficients),
})

coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
coef_df = coef_df.sort_values(
    "abs_coefficient",
    ascending=False
).reset_index(drop=True)

coef_df.to_csv(
    OUTPUT_DIR / "10_logistic_coefficients.csv",
    index=False
)

# ---------------------------------------------------------------------
# Save validation predictions for later analysis
# ---------------------------------------------------------------------
pred_out = val[
    ["patient_id", "source_set", "SepsisLabel"]
].copy()

pred_out["predicted_probability"] = val_prob
pred_out["pred_default_0_5"] = (
    val_prob >= 0.5
).astype(int)
pred_out["pred_selected_threshold"] = (
    val_prob >= chosen_threshold
).astype(int)

pred_out.to_pickle(
    OUTPUT_DIR / "10_validation_predictions.pkl.gz",
    compression="gzip"
)

# ---------------------------------------------------------------------
# Save fitted pipeline and metadata
# ---------------------------------------------------------------------
joblib.dump(
    pipeline,
    OUTPUT_DIR / "10_logistic_pipeline.joblib"
)

metadata = {
    "phase": 10,
    "model": "LogisticRegression",
    "training_partition": "A_train",
    "validation_partition": "A_validation",
    "internal_test_used": False,
    "external_test_B_used": False,
    "class_weight": "balanced",
    "random_seed": SEED,
    "target_sensitivity_for_threshold_selection": TARGET_SENSITIVITY,
    "selected_threshold": chosen_threshold,
    "selected_threshold_reason": threshold_reason,
    "continuous_features_scaled_using_A_train_only":
        CONTINUOUS_FEATURES,
    "binary_features_unscaled": BINARY_FEATURES,
    "features": FEATURES,
}

with open(
    OUTPUT_DIR / "10_model_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

# ---------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------
print("\nSelected validation threshold:")
print(f"  Threshold: {chosen_threshold:.3f}")
print(f"  Rule: {threshold_reason}")

print("\nValidation metrics:")
print(
    metrics_df[
        [
            "operating_point",
            "threshold",
            "AUROC",
            "AUPRC",
            "Brier",
            "sensitivity_recall",
            "specificity",
            "precision_ppv",
            "f1",
            "tp",
            "fp",
            "tn",
            "fn",
        ]
    ].to_string(index=False)
)

print("\nTop logistic-regression coefficients by absolute magnitude:")
print(
    coef_df[
        [
            "feature",
            "coefficient",
            "odds_ratio_per_scaled_unit_or_binary_change"
        ]
    ].head(15).to_string(index=False)
)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Only A_train was used to fit scaling and model coefficients.")
print("2. Only A_validation was used to select the operating threshold.")
print("3. A_internal_test was NOT used.")
print("4. B_external_test was NOT used.")
print("5. No model comparison or hyperparameter tuning has been performed yet.")
