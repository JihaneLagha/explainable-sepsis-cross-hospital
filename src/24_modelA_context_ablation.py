from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    brier_score_loss,
)
from sklearn.utils.class_weight import compute_sample_weight

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "model_data"
OUTPUT_DIR = BASE_DIR / "results" / "phase24_modelA_context_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "09_A_train_modelA.pkl.gz"
VAL_FILE = DATA_DIR / "09_A_validation_modelA.pkl.gz"
INTERNAL_FILE = DATA_DIR / "09_A_internal_test_modelA.pkl.gz"
EXTERNAL_FILE = DATA_DIR / "09_B_external_test_modelA.pkl.gz"

SEED = 42
TARGET = "SepsisLabel"

DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

BEDSIDE = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
MISSING = [f"{v}_missing" for v in BEDSIDE]

FULL_MODEL_A = (
    BEDSIDE
    + ["Age", "Gender", "ICULOS"]
    + MISSING
)

ABLATIONS = {
    "full_modelA_reference": FULL_MODEL_A,
    "without_ICULOS": [
        f for f in FULL_MODEL_A if f != "ICULOS"
    ],
    "physiology_plus_missingness_only": BEDSIDE + MISSING,
    "six_physiological_variables_only": BEDSIDE,
}

print("=" * 104)
print("PHASE 24 - MODEL A CONTEXT / ICULOS ROBUSTNESS ABLATION")
print("=" * 104)

for p in [TRAIN_FILE, VAL_FILE, INTERNAL_FILE, EXTERNAL_FILE]:
    if not p.exists():
        raise FileNotFoundError(p)

train = pd.read_pickle(TRAIN_FILE, compression="gzip")
val = pd.read_pickle(VAL_FILE, compression="gzip")
internal = pd.read_pickle(INTERNAL_FILE, compression="gzip")
external = pd.read_pickle(EXTERNAL_FILE, compression="gzip")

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

    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY

    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE

    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL

    u = np.zeros(n, dtype=float)

    for t in range(n):
        if t <= t_sepsis + DT_LATE:
            if is_septic and predictions[t]:
                if t <= t_sepsis + DT_OPTIMAL:
                    u[t] = max(
                        m1 * (t - t_sepsis) + b1,
                        U_FP
                    )
                elif t <= t_sepsis + DT_LATE:
                    u[t] = m2 * (t - t_sepsis) + b2

            elif (not is_septic) and predictions[t]:
                u[t] = U_FP

            elif is_septic and (not predictions[t]):
                if t <= t_sepsis + DT_OPTIMAL:
                    u[t] = 0.0
                elif t <= t_sepsis + DT_LATE:
                    u[t] = m3 * (t - t_sepsis) + b3

            else:
                u[t] = U_TN

    return float(np.sum(u))


def normalization_terms(df):
    inaction_total = 0.0
    best_total = 0.0

    for _, g in df.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS")
        labels = g[TARGET].astype(int).to_numpy()

        inaction = np.zeros(len(labels), dtype=int)
        inaction_total += compute_prediction_utility(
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

        best_total += compute_prediction_utility(
            labels, best
        )

    return inaction_total, best_total


def normalized_utility(df, predictions, inaction, best):
    work = df[
        ["patient_id", "ICULOS", TARGET]
    ].copy().reset_index(drop=True)
    work["prediction"] = predictions

    observed = 0.0

    for _, g in work.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS")
        observed += compute_prediction_utility(
            g[TARGET].astype(int).to_numpy(),
            g["prediction"].astype(int).to_numpy()
        )

    return (
        (observed - inaction) / (best - inaction)
        if best > inaction else np.nan
    )


def optimize_threshold(df, prob, inaction, best):
    thresholds = np.unique(
        np.concatenate([
            np.linspace(0.001, 0.999, 999),
            np.quantile(
                prob,
                np.linspace(0.001, 0.999, 300)
            ),
        ])
    )

    rows = []

    for threshold in thresholds:
        pred = (prob >= threshold).astype(int)
        utility = normalized_utility(
            df, pred, inaction, best
        )
        rows.append((threshold, utility))

    curve = pd.DataFrame(
        rows,
        columns=["threshold", "normalized_physionet_utility"]
    )

    best_row = curve.loc[
        curve["normalized_physionet_utility"].idxmax()
    ]

    return (
        float(best_row["threshold"]),
        float(best_row["normalized_physionet_utility"]),
        curve,
    )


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


def evaluate(df, prob, threshold, inaction, best):
    y = df[TARGET].astype(int).to_numpy()
    pred = (prob >= threshold).astype(int)

    auroc = roc_auc_score(y, prob)
    auprc = average_precision_score(y, prob)
    brier = brier_score_loss(y, prob)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else np.nan
    f1 = f1_score(y, pred, zero_division=0)

    utility = normalized_utility(
        df, pred, inaction, best
    )

    work = df[
        ["patient_id", "ICULOS", TARGET]
    ].copy().reset_index(drop=True)
    work["prediction"] = pred

    septic_detected = []
    nonseptic_any = []
    nonseptic_episodes = 0
    nonseptic_hours = 0

    for _, g in work.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS")
        septic = bool((g[TARGET] == 1).any())

        if septic:
            septic_detected.append(
                int(
                    (
                        (g[TARGET] == 1) &
                        (g["prediction"] == 1)
                    ).any()
                )
            )
        else:
            nonseptic_any.append(
                int((g["prediction"] == 1).any())
            )
            nonseptic_episodes += count_alert_episodes(
                g["prediction"].to_numpy()
            )
            nonseptic_hours += len(g)

    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "normalized_physionet_utility": utility,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "F1": f1,
        "septic_patient_detection_rate":
            float(np.mean(septic_detected)),
        "nonseptic_patients_with_any_alert_rate":
            float(np.mean(nonseptic_any)),
        "false_alert_episodes_per_100_nonseptic_patient_days":
            (
                nonseptic_episodes /
                (nonseptic_hours / 24.0) * 100
                if nonseptic_hours > 0 else np.nan
            ),
    }


# Precompute utility normalization once for each cohort.
utility_terms = {}
for cohort_name, df in [
    ("A_validation", val),
    ("A_internal_test", internal),
    ("B_external_test_exploratory", external),
]:
    utility_terms[cohort_name] = normalization_terms(
        df.reset_index(drop=True)
    )

sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=train[TARGET].astype(int),
)

results = []

for name, features in ABLATIONS.items():
    print("\n" + "-" * 104)
    print(name)
    print("-" * 104)
    print(f"Features ({len(features)}): {', '.join(features)}")

    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=SEED,
    )

    model.fit(
        train[features],
        train[TARGET].astype(int),
        sample_weight=sample_weight,
    )

    val_prob = model.predict_proba(
        val[features]
    )[:, 1]

    val_inaction, val_best = utility_terms["A_validation"]

    threshold, val_utility, curve = optimize_threshold(
        val.reset_index(drop=True),
        val_prob,
        val_inaction,
        val_best,
    )

    curve.to_csv(
        OUTPUT_DIR /
        f"24_{name}_validation_utility_curve.csv",
        index=False
    )

    print(f"Validation-selected threshold: {threshold:.6f}")
    print(f"Validation utility: {val_utility:.6f}")

    for cohort_name, df in [
        ("A_validation", val),
        ("A_internal_test", internal),
        ("B_external_test_exploratory", external),
    ]:
        prob = model.predict_proba(
            df[features]
        )[:, 1]

        inaction, best = utility_terms[cohort_name]

        metrics = evaluate(
            df.reset_index(drop=True),
            prob,
            threshold,
            inaction,
            best,
        )

        metrics.update({
            "ablation": name,
            "feature_count": len(features),
            "features": "|".join(features),
            "cohort": cohort_name,
            "threshold_selected_on_A_validation": threshold,
        })

        results.append(metrics)

        print(
            f"{cohort_name}: "
            f"AUROC={metrics['AUROC']:.4f}, "
            f"AUPRC={metrics['AUPRC']:.4f}, "
            f"Utility={metrics['normalized_physionet_utility']:.4f}, "
            f"Sens={metrics['sensitivity']:.4f}, "
            f"Spec={metrics['specificity']:.4f}"
        )

    joblib.dump(
        model,
        OUTPUT_DIR / f"24_{name}_model.joblib"
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "24_modelA_context_ablation_results.csv",
    index=False
)

print("\n" + "=" * 104)
print("PHASE 24 MODEL A CONTEXT ABLATION SUMMARY")
print("=" * 104)

for cohort_name in [
    "A_validation",
    "A_internal_test",
    "B_external_test_exploratory",
]:
    print(f"\n{cohort_name}")

    temp = results_df[
        results_df["cohort"] == cohort_name
    ].copy()

    print(
        temp[
            [
                "ablation",
                "feature_count",
                "threshold_selected_on_A_validation",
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

metadata = {
    "phase": 24,
    "analysis_type": "Post hoc exploratory robustness ablation",
    "purpose":
        "Assess how much Model A performance depends on ICULOS, demographics, and missingness indicators versus bedside physiology alone.",
    "algorithm":
        "HistGradientBoostingClassifier using primary-model architecture",
    "training_dataset": "A_train",
    "threshold_selection_dataset": "A_validation only",
    "Hospital_B_role":
        "Exploratory post hoc evaluation only because Hospital B primary results were already observed.",
    "primary_model_unchanged": True,
    "random_seed": SEED,
}

with open(
    OUTPUT_DIR / "24_modelA_context_ablation_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. This is exploratory POST HOC analysis and does not replace the frozen primary Model A.")
print("2. Every ablation was trained on A_train and thresholded on A_validation only.")
print("3. Hospital B was not used to fit any model or select any threshold.")
print("4. Hospital B results are exploratory here because the primary external results were already known.")
