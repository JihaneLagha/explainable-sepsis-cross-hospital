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
DATA_DIR = BASE_DIR / "model_data_modelB"
OUTPUT_DIR = BASE_DIR / "results" / "phase23_posthoc_transportability_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "16_A_train_modelB.pkl.gz"
VAL_FILE = DATA_DIR / "16_A_validation_modelB.pkl.gz"
INTERNAL_FILE = DATA_DIR / "16_A_internal_test_modelB.pkl.gz"
EXTERNAL_FILE = DATA_DIR / "16_B_external_test_modelB.pkl.gz"
FEATURE_FILE = DATA_DIR / "16_modelB_final_model_features.csv"

SEED = 42
TARGET = "SepsisLabel"

# Official PhysioNet/CinC 2019 utility parameters
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

print("=" * 104)
print("PHASE 23 - POST HOC TRANSPORTABILITY ABLATION")
print("=" * 104)

for p in [TRAIN_FILE, VAL_FILE, INTERNAL_FILE, EXTERNAL_FILE, FEATURE_FILE]:
    if not p.exists():
        raise FileNotFoundError(p)

train = pd.read_pickle(TRAIN_FILE, compression="gzip")
val = pd.read_pickle(VAL_FILE, compression="gzip")
internal = pd.read_pickle(INTERNAL_FILE, compression="gzip")
external = pd.read_pickle(EXTERNAL_FILE, compression="gzip")

all_features = pd.read_csv(FEATURE_FILE)["feature"].tolist()
missingness_features = [f for f in all_features if f.endswith("_missing")]

ABLATIONS = {
    "full_modelB_reference": all_features,
    "without_HospAdmTime": [
        f for f in all_features
        if f != "HospAdmTime"
    ],
    "without_missingness_indicators": [
        f for f in all_features
        if not f.endswith("_missing")
    ],
    "without_HospAdmTime_and_missingness": [
        f for f in all_features
        if f != "HospAdmTime" and not f.endswith("_missing")
    ],
}

# ----------------------------------------------------------------------
# Utility helpers
# ----------------------------------------------------------------------
def per_row_utility_arrays(df):
    u0 = np.zeros(len(df), dtype=float)
    u1 = np.zeros(len(df), dtype=float)
    inaction_total = 0.0
    best_total = 0.0

    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY

    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE

    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL

    for _, idx in df.groupby("patient_id", sort=False).groups.items():
        idx = np.asarray(list(idx), dtype=int)

        patient = df.loc[idx].sort_values("ICULOS")
        sorted_idx = patient.index.to_numpy()
        labels = patient[TARGET].astype(int).to_numpy()

        if np.any(labels):
            is_septic = True
            t_sepsis = int(np.argmax(labels) - DT_OPTIMAL)
        else:
            is_septic = False
            t_sepsis = np.inf

        p_u0 = np.zeros(len(labels), dtype=float)
        p_u1 = np.zeros(len(labels), dtype=float)

        for t in range(len(labels)):
            if t <= t_sepsis + DT_LATE:
                if is_septic:
                    if t <= t_sepsis + DT_OPTIMAL:
                        p_u1[t] = max(
                            m1 * (t - t_sepsis) + b1,
                            U_FP
                        )
                        p_u0[t] = 0.0
                    elif t <= t_sepsis + DT_LATE:
                        p_u1[t] = m2 * (t - t_sepsis) + b2
                        p_u0[t] = m3 * (t - t_sepsis) + b3
                else:
                    p_u1[t] = U_FP
                    p_u0[t] = U_TN

        u0[sorted_idx] = p_u0
        u1[sorted_idx] = p_u1

        inaction_total += p_u0.sum()

        if is_septic:
            best_pred = np.zeros(len(labels), dtype=int)
            start = max(0, t_sepsis + DT_EARLY)
            end = min(t_sepsis + DT_LATE + 1, len(labels))
            best_pred[start:end] = 1
            best_total += np.where(
                best_pred == 1,
                p_u1,
                p_u0
            ).sum()
        else:
            best_total += p_u0.sum()

    return u0, u1, inaction_total, best_total


def optimize_threshold(prob, u0, u1, inaction, best):
    thresholds = np.unique(
        np.concatenate([
            np.linspace(0.001, 0.999, 999),
            np.quantile(prob, np.linspace(0.001, 0.999, 300)),
        ])
    )
    thresholds = thresholds[
        (thresholds >= 0) & (thresholds <= 1)
    ]

    delta = u1 - u0
    base = u0.sum()
    denom = best - inaction

    rows = []

    for threshold in thresholds:
        pred = prob >= threshold
        observed = base + delta[pred].sum()
        normalized = (
            (observed - inaction) / denom
            if denom > 0 else np.nan
        )
        rows.append((threshold, normalized))

    curve = pd.DataFrame(
        rows,
        columns=["threshold", "normalized_physionet_utility"]
    )
    chosen = curve.loc[
        curve["normalized_physionet_utility"].idxmax()
    ]

    return (
        float(chosen["threshold"]),
        float(chosen["normalized_physionet_utility"]),
        curve
    )


def count_alert_episodes(binary):
    p = np.asarray(binary, dtype=int)
    if len(p) == 0:
        return 0
    return int(
        np.sum((p == 1) & np.r_[True, p[:-1] == 0])
    )


def evaluate_cohort(df, prob, threshold, cohort_name):
    y = df[TARGET].astype(int).to_numpy()
    pred = (prob >= threshold).astype(int)

    auroc = roc_auc_score(y, prob)
    auprc = average_precision_score(y, prob)
    brier = brier_score_loss(y, prob)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    f1 = f1_score(y, pred, zero_division=0)

    u0, u1, inaction, best = per_row_utility_arrays(
        df.reset_index(drop=True)
    )
    observed = u0.sum() + (u1 - u0)[pred == 1].sum()
    utility = (
        (observed - inaction) / (best - inaction)
        if best > inaction else np.nan
    )

    work = df[
        ["patient_id", "ICULOS", TARGET]
    ].copy().reset_index(drop=True)
    work["prediction"] = pred

    septic_detected = []
    nonseptic_any_alert = []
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
            nonseptic_any_alert.append(
                int((g["prediction"] == 1).any())
            )
            nonseptic_episodes += count_alert_episodes(
                g["prediction"].to_numpy()
            )
            nonseptic_hours += len(g)

    return {
        "cohort": cohort_name,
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
            float(np.mean(nonseptic_any_alert)),
        "false_alert_episodes_per_100_nonseptic_patient_days":
            (
                nonseptic_episodes /
                (nonseptic_hours / 24.0) * 100
                if nonseptic_hours > 0 else np.nan
            ),
    }


# Validation utility arrays computed once.
val_reset = val.reset_index(drop=True)
val_u0, val_u1, val_inaction, val_best = per_row_utility_arrays(
    val_reset
)

sample_weight = compute_sample_weight(
    class_weight="balanced",
    y=train[TARGET].astype(int)
)

results = []

for name, features in ABLATIONS.items():
    print("\n" + "-" * 104)
    print(name)
    print("-" * 104)
    print(f"Features: {len(features)}")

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

    threshold, val_utility, curve = optimize_threshold(
        val_prob,
        val_u0,
        val_u1,
        val_inaction,
        val_best,
    )

    curve.to_csv(
        OUTPUT_DIR / f"23_{name}_validation_utility_curve.csv",
        index=False
    )

    print(f"Validation-selected threshold: {threshold:.6f}")
    print(f"Validation utility: {val_utility:.6f}")

    # Evaluate with the SAME frozen threshold on all three cohorts.
    for cohort_name, df in [
        ("A_validation", val),
        ("A_internal_test", internal),
        ("B_external_test_exploratory", external),
    ]:
        prob = model.predict_proba(
            df[features]
        )[:, 1]

        metrics = evaluate_cohort(
            df.reset_index(drop=True),
            prob,
            threshold,
            cohort_name,
        )

        metrics.update({
            "ablation": name,
            "feature_count": len(features),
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
        OUTPUT_DIR / f"23_{name}_model.joblib"
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "23_ablation_results.csv",
    index=False
)

print("\n" + "=" * 104)
print("PHASE 23 ABLATION SUMMARY")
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
    "phase": 23,
    "analysis_type": "Post hoc exploratory ablation",
    "reason":
        "Investigate whether administrative context and measurement-missingness indicators contribute to transportability loss observed in frozen Model B",
    "models":
        list(ABLATIONS.keys()),
    "algorithm":
        "HistGradientBoostingClassifier using the same architecture as primary models",
    "training_dataset": "A_train",
    "threshold_selection_dataset": "A_validation only",
    "internal_test_role": "Evaluation only",
    "Hospital_B_role":
        "Exploratory post hoc evaluation only; not an independent confirmatory test because Hospital B results were already observed before this analysis",
    "primary_results_unchanged": True,
    "random_seed": SEED,
}

with open(
    OUTPUT_DIR / "23_ablation_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. This is exploratory POST HOC analysis and does NOT replace the frozen primary Model A/Model B results.")
print("2. Every ablation was trained on A_train and thresholded on A_validation only.")
print("3. Hospital B was not used to fit or choose thresholds.")
print("4. Because Hospital B performance was already seen before this ablation, its ablation results must be labeled exploratory, not confirmatory.")
