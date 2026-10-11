from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, precision_recall_curve

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "results" / "phase27_publication_consolidation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 108, flush=True)
print("PHASE 27 - FINAL RESULTS CONSOLIDATION + PUBLICATION FIGURES", flush=True)
print("=" * 108, flush=True)

# =============================================================================
# Paths
# =============================================================================
P13_A_VAL = (
    BASE_DIR / "results" / "phase13_physionet_utility_thresholds" /
    "13_model_comparison_utility_optimized.csv"
)
P14_A_INTERNAL = (
    BASE_DIR / "results" / "phase14_internal_test" /
    "14_internal_test_metrics.csv"
)
P17_B_VAL = (
    BASE_DIR / "results" / "phase17_modelB_validation" /
    "17_modelB_validation_comparison.csv"
)
P18_B_INTERNAL = (
    BASE_DIR / "results" / "phase18_modelB_internal_test" /
    "18_modelB_internal_test_metrics.csv"
)
P19_EXTERNAL = (
    BASE_DIR / "results" / "phase19_external_validation_hospitalB" /
    "19_hospitalB_external_metrics.csv"
)
P19_TRANSPORT = (
    BASE_DIR / "results" / "phase19_external_validation_hospitalB" /
    "19_internal_to_external_transportability.csv"
)
P19_A_PRED = (
    BASE_DIR / "results" / "phase19_external_validation_hospitalB" /
    "19_modelA_hospitalB_predictions.pkl.gz"
)
P19_B_PRED = (
    BASE_DIR / "results" / "phase19_external_validation_hospitalB" /
    "19_modelB_hospitalB_predictions.pkl.gz"
)
P20_BOOT = (
    BASE_DIR / "results" / "phase20_external_bootstrap_ci" /
    "20_hospitalB_bootstrap_95CI_summary.csv"
)
P21_SHAP = (
    BASE_DIR / "results" / "phase21_shap_explainability" /
    "21_all_global_SHAP_importance.csv"
)
P22_SHIFT = (
    BASE_DIR / "results" / "phase22_cross_hospital_feature_shift" /
    "22_modelB_top_external_SHAP_feature_shift_focus.csv"
)
P23_ABLATION = (
    BASE_DIR / "results" / "phase23_posthoc_transportability_ablation" /
    "23_ablation_results.csv"
)
P24_ABLATION = (
    BASE_DIR / "results" / "phase24_modelA_context_ablation" /
    "24_modelA_context_ablation_results.csv"
)
P25_CAL = (
    BASE_DIR / "results" / "phase25_calibration_analysis" /
    "25_calibration_summary.csv"
)
P26_RECAL = (
    BASE_DIR / "results" / "phase26_validation_only_recalibration" /
    "26_raw_vs_recalibrated_test_comparison.csv"
)
P26_THRESH = (
    BASE_DIR / "results" / "phase26_validation_only_recalibration" /
    "26_threshold_mapping.csv"
)

required = [
    P13_A_VAL,
    P14_A_INTERNAL,
    P17_B_VAL,
    P18_B_INTERNAL,
    P19_EXTERNAL,
    P19_TRANSPORT,
    P19_A_PRED,
    P19_B_PRED,
    P20_BOOT,
    P21_SHAP,
    P22_SHIFT,
    P23_ABLATION,
    P24_ABLATION,
    P25_CAL,
    P26_RECAL,
    P26_THRESH,
]

print("\nChecking required Phase 13-26 result files...", flush=True)

missing = [p for p in required if not p.exists()]
if missing:
    print("\nERROR - missing required files:", flush=True)
    for p in missing:
        print(f"  {p}", flush=True)
    raise FileNotFoundError(
        "One or more required files are missing. "
        "Do not continue until the listed files are available."
    )

print("All required result files are available.", flush=True)

# =============================================================================
# Helper functions
# =============================================================================
def first_existing_column(df, names):
    for name in names:
        if name in df.columns:
            return name
    raise KeyError(f"None of these columns were found: {names}")

def get_model_row(df, model_name="hist_gradient_boosting"):
    if "model" in df.columns:
        rows = df[df["model"] == model_name]
        if len(rows) == 1:
            return rows.iloc[0]
    if len(df) == 1:
        return df.iloc[0]
    raise ValueError(
        f"Could not identify unique row for {model_name}. "
        f"Rows={len(df)}"
    )

def metric_from_row(row, names):
    for name in names:
        if name in row.index:
            return float(row[name])
    return np.nan

def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

# =============================================================================
# 1. Load primary results
# =============================================================================
print("\n[1/8] Loading primary validation/internal/external results...", flush=True)

a_val_df = pd.read_csv(P13_A_VAL)
a_internal_df = pd.read_csv(P14_A_INTERNAL)
b_val_df = pd.read_csv(P17_B_VAL)
b_internal_df = pd.read_csv(P18_B_INTERNAL)
external_df = pd.read_csv(P19_EXTERNAL)

a_val = get_model_row(a_val_df)
a_internal = get_model_row(a_internal_df)
b_val = get_model_row(b_val_df)
b_internal = get_model_row(b_internal_df)

a_ext_rows = external_df[
    external_df["feature_set"] == "Model A - bedside"
]
b_ext_rows = external_df[
    external_df["feature_set"] == "Model B - full clinical"
]

if len(a_ext_rows) != 1 or len(b_ext_rows) != 1:
    raise ValueError("Could not identify unique external rows for Model A and Model B.")

a_ext = a_ext_rows.iloc[0]
b_ext = b_ext_rows.iloc[0]

metrics_to_collect = {
    "AUROC": ["AUROC"],
    "AUPRC": ["AUPRC"],
    "Brier": ["Brier", "Brier_score"],
    "Normalized utility": [
        "normalized_physionet_utility",
        "normalized_utility",
    ],
    "Sensitivity": ["sensitivity"],
    "Specificity": ["specificity"],
    "Precision": ["precision"],
    "F1": ["F1", "f1"],
    "Septic patient detection": [
        "septic_patient_detection_rate"
    ],
    "Non-septic patients with any alert": [
        "nonseptic_patients_with_any_alert_rate"
    ],
    "False alert episodes / 100 non-septic patient-days": [
        "false_alert_episodes_per_100_nonseptic_patient_days"
    ],
}

cohort_rows = []

sources = [
    ("Model A - bedside", "A_validation", a_val),
    ("Model A - bedside", "A_internal_test", a_internal),
    ("Model A - bedside", "B_external_test", a_ext),
    ("Model B - full clinical", "A_validation", b_val),
    ("Model B - full clinical", "A_internal_test", b_internal),
    ("Model B - full clinical", "B_external_test", b_ext),
]

for feature_set, cohort, row in sources:
    out = {
        "feature_set": feature_set,
        "cohort": cohort,
    }

    threshold_names = [
        "utility_optimal_threshold",
        "frozen_threshold",
        "threshold",
    ]
    out["threshold"] = metric_from_row(row, threshold_names)

    for display_name, possible_names in metrics_to_collect.items():
        out[display_name] = metric_from_row(
            row,
            possible_names
        )

    cohort_rows.append(out)

master = pd.DataFrame(cohort_rows)

master.to_csv(
    OUTPUT_DIR / "27_primary_model_performance_master.csv",
    index=False
)

print("Primary master table created.", flush=True)

# =============================================================================
# 2. Bootstrap CI table
# =============================================================================
print("\n[2/8] Consolidating Hospital B bootstrap confidence intervals...", flush=True)

boot = pd.read_csv(P20_BOOT)

boot.to_csv(
    OUTPUT_DIR / "27_external_bootstrap_CI_master.csv",
    index=False
)

# Publication-ready key metrics
key_boot_metrics = [
    "AUROC",
    "AUPRC",
    "normalized_physionet_utility",
    "sensitivity",
    "specificity",
    "septic_patient_detection_rate",
    "nonseptic_patients_with_any_alert_rate",
    "false_alert_episodes_per_100_nonseptic_patient_days",
]

boot_key = boot[
    boot["metric"].isin(key_boot_metrics)
].copy()

boot_key.to_csv(
    OUTPUT_DIR / "27_external_bootstrap_CI_key_metrics.csv",
    index=False
)

print("Bootstrap CI tables created.", flush=True)

# =============================================================================
# 3. Transportability table
# =============================================================================
print("\n[3/8] Consolidating cross-hospital degradation...", flush=True)

transport = pd.read_csv(P19_TRANSPORT)
transport.to_csv(
    OUTPUT_DIR / "27_transportability_master.csv",
    index=False
)

# =============================================================================
# 4. Calibration and recalibration tables
# =============================================================================
print("\n[4/8] Consolidating calibration results...", flush=True)

cal = pd.read_csv(P25_CAL)
recal = pd.read_csv(P26_RECAL)
threshold_map = pd.read_csv(P26_THRESH)

cal.to_csv(
    OUTPUT_DIR / "27_calibration_raw_master.csv",
    index=False
)
recal.to_csv(
    OUTPUT_DIR / "27_recalibration_master.csv",
    index=False
)
threshold_map.to_csv(
    OUTPUT_DIR / "27_recalibrated_threshold_mapping.csv",
    index=False
)

print("Calibration tables created.", flush=True)

# =============================================================================
# 5. SHAP + distribution shift tables
# =============================================================================
print("\n[5/8] Consolidating explainability and shift results...", flush=True)

shap_all = pd.read_csv(P21_SHAP)
shift = pd.read_csv(P22_SHIFT)

# Top 15 features for every Model x Cohort combination
shap_top_rows = []

for (feature_set, cohort), g in shap_all.groupby(
    ["feature_set", "cohort"],
    sort=False
):
    top = (
        g.sort_values(
            "mean_abs_SHAP",
            ascending=False
        )
        .head(15)
        .copy()
    )
    top["rank"] = np.arange(1, len(top) + 1)
    shap_top_rows.append(top)

shap_top = pd.concat(
    shap_top_rows,
    ignore_index=True
)

shap_top.to_csv(
    OUTPUT_DIR / "27_SHAP_top15_master.csv",
    index=False
)

shift.to_csv(
    OUTPUT_DIR / "27_ModelB_external_feature_shift_focus.csv",
    index=False
)

print("Explainability tables created.", flush=True)

# =============================================================================
# 6. Post-hoc ablation tables
# =============================================================================
print("\n[6/8] Consolidating post-hoc ablation analyses...", flush=True)

abl_b = pd.read_csv(P23_ABLATION)
abl_a = pd.read_csv(P24_ABLATION)

abl_b.to_csv(
    OUTPUT_DIR / "27_ModelB_transportability_ablation.csv",
    index=False
)
abl_a.to_csv(
    OUTPUT_DIR / "27_ModelA_context_ablation.csv",
    index=False
)

# Focus on internal and external results only
abl_b_focus = abl_b[
    abl_b["cohort"].isin(
        ["A_internal_test", "B_external_test_exploratory"]
    )
].copy()

abl_a_focus = abl_a[
    abl_a["cohort"].isin(
        ["A_internal_test", "B_external_test_exploratory"]
    )
].copy()

abl_b_focus.to_csv(
    OUTPUT_DIR / "27_ModelB_ablation_publication_focus.csv",
    index=False
)
abl_a_focus.to_csv(
    OUTPUT_DIR / "27_ModelA_ablation_publication_focus.csv",
    index=False
)

print("Ablation tables created.", flush=True)

# =============================================================================
# 7. Publication figures
# =============================================================================
print("\n[7/8] Creating publication figures...", flush=True)

# ------------------------------------------------------------------
# Figure 1 - AUROC across cohorts
# ------------------------------------------------------------------
print("  Figure 1 - AUROC across cohorts", flush=True)

fig, ax = plt.subplots(figsize=(8.5, 5.5))

for feature_set, g in master.groupby("feature_set", sort=False):
    gg = g.set_index("cohort").loc[
        ["A_validation", "A_internal_test", "B_external_test"]
    ].reset_index()

    ax.plot(
        gg["cohort"],
        gg["AUROC"],
        marker="o",
        linewidth=2,
        label=feature_set
    )

ax.set_ylim(0.60, 0.85)
ax.set_ylabel("AUROC")
ax.set_xlabel("Evaluation cohort")
ax.set_title("Discrimination across development and external cohorts")
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(
    fig,
    "27_Figure1_AUROC_across_cohorts.png"
)

# ------------------------------------------------------------------
# Figure 2 - AUPRC across cohorts
# ------------------------------------------------------------------
print("  Figure 2 - AUPRC across cohorts", flush=True)

fig, ax = plt.subplots(figsize=(8.5, 5.5))

for feature_set, g in master.groupby("feature_set", sort=False):
    gg = g.set_index("cohort").loc[
        ["A_validation", "A_internal_test", "B_external_test"]
    ].reset_index()

    ax.plot(
        gg["cohort"],
        gg["AUPRC"],
        marker="o",
        linewidth=2,
        label=feature_set
    )

ax.set_ylabel("AUPRC")
ax.set_xlabel("Evaluation cohort")
ax.set_title("Precision-recall performance across cohorts")
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(
    fig,
    "27_Figure2_AUPRC_across_cohorts.png"
)

# ------------------------------------------------------------------
# Figure 3 - Utility across cohorts
# ------------------------------------------------------------------
print("  Figure 3 - PhysioNet utility across cohorts", flush=True)

fig, ax = plt.subplots(figsize=(8.5, 5.5))

for feature_set, g in master.groupby("feature_set", sort=False):
    gg = g.set_index("cohort").loc[
        ["A_validation", "A_internal_test", "B_external_test"]
    ].reset_index()

    ax.plot(
        gg["cohort"],
        gg["Normalized utility"],
        marker="o",
        linewidth=2,
        label=feature_set
    )

ax.set_ylabel("Normalized PhysioNet utility")
ax.set_xlabel("Evaluation cohort")
ax.set_title("Clinical utility across cohorts")
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(
    fig,
    "27_Figure3_utility_across_cohorts.png"
)

# ------------------------------------------------------------------
# Figure 4 - External detection / alarm trade-off
# ------------------------------------------------------------------
print("  Figure 4 - External detection vs alert burden", flush=True)

ext = master[
    master["cohort"] == "B_external_test"
].copy()

fig, ax = plt.subplots(figsize=(7.5, 5.8))

for _, r in ext.iterrows():
    ax.scatter(
        r["Non-septic patients with any alert"],
        r["Septic patient detection"],
        s=100,
        label=r["feature_set"]
    )
    ax.annotate(
        r["feature_set"],
        (
            r["Non-septic patients with any alert"],
            r["Septic patient detection"]
        ),
        xytext=(6, 6),
        textcoords="offset points"
    )

ax.set_xlabel("Non-septic patients with any alert")
ax.set_ylabel("Septic-patient detection rate")
ax.set_title("Hospital B: detection versus alert burden")
ax.grid(alpha=0.25)

save_figure(
    fig,
    "27_Figure4_external_detection_vs_alert_burden.png"
)

# ------------------------------------------------------------------
# Figure 5 - Paired bootstrap CI for key B-minus-A differences
# ------------------------------------------------------------------
print("  Figure 5 - Bootstrap CI for Model B minus Model A", flush=True)

delta = boot[
    (boot["estimate_type"] == "Model B minus Model A") &
    (boot["metric"].isin([
        "AUROC",
        "AUPRC",
        "normalized_physionet_utility",
        "sensitivity",
        "specificity",
        "septic_patient_detection_rate",
        "nonseptic_patients_with_any_alert_rate",
    ]))
].copy()

display_names = {
    "AUROC": "AUROC",
    "AUPRC": "AUPRC",
    "normalized_physionet_utility": "Utility",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "septic_patient_detection_rate": "Septic-patient detection",
    "nonseptic_patients_with_any_alert_rate": "Non-septic any alert",
}

delta["display_metric"] = delta["metric"].map(display_names)

# Preserve desired order
order = [
    "AUROC",
    "AUPRC",
    "normalized_physionet_utility",
    "sensitivity",
    "specificity",
    "septic_patient_detection_rate",
    "nonseptic_patients_with_any_alert_rate",
]
delta["order"] = delta["metric"].map(
    {m: i for i, m in enumerate(order)}
)
delta = delta.sort_values("order")

if "point_estimate" in delta.columns:
    print("    Using Phase 20 point_estimate for bootstrap CI centers.", flush=True)
elif "bootstrap_mean" in delta.columns:
    print("    Using Phase 20 bootstrap_mean for bootstrap CI centers.", flush=True)

ypos = np.arange(len(delta))

fig, ax = plt.subplots(figsize=(9, 6.2))

# Phase 20 summary files can contain either the original external
# point estimate or the bootstrap mean, depending on which Phase 20
# script version produced the file.  Both are valid for plotting the
# bootstrap CI; prefer point_estimate when available.
if "point_estimate" in delta.columns:
    estimate_col = "point_estimate"
elif "bootstrap_mean" in delta.columns:
    estimate_col = "bootstrap_mean"
else:
    raise KeyError(
        "Bootstrap summary contains neither 'point_estimate' "
        "nor 'bootstrap_mean'. Available columns: "
        + ", ".join(delta.columns)
    )

x = delta[estimate_col].to_numpy()
low = delta["ci_2_5_percent"].to_numpy()
high = delta["ci_97_5_percent"].to_numpy()

ax.errorbar(
    x,
    ypos,
    xerr=np.vstack([x - low, high - x]),
    fmt="o",
    capsize=4
)

ax.axvline(0, linestyle="--", linewidth=1.2)
ax.set_yticks(ypos)
ax.set_yticklabels(delta["display_metric"])
ax.set_xlabel("Model B minus Model A")
ax.set_title("Hospital B paired bootstrap differences (95% CI)")
ax.grid(axis="x", alpha=0.25)

save_figure(
    fig,
    "27_Figure5_external_paired_bootstrap_differences.png"
)

# ------------------------------------------------------------------
# Figure 6 - External ROC curves
# ------------------------------------------------------------------
print("  Figure 6 - Hospital B ROC curves", flush=True)

pred_a = pd.read_pickle(P19_A_PRED, compression="gzip")
pred_b = pd.read_pickle(P19_B_PRED, compression="gzip")

y_a = pred_a["SepsisLabel"].astype(int).to_numpy()
y_b = pred_b["SepsisLabel"].astype(int).to_numpy()

if not np.array_equal(y_a, y_b):
    raise ValueError("Model A and Model B external labels do not match.")

fpr_a, tpr_a, _ = roc_curve(
    y_a,
    pred_a["predicted_probability"].to_numpy()
)
fpr_b, tpr_b, _ = roc_curve(
    y_b,
    pred_b["predicted_probability"].to_numpy()
)

fig, ax = plt.subplots(figsize=(7.2, 6.2))
ax.plot(
    fpr_a,
    tpr_a,
    linewidth=2,
    label=f"Model A (AUROC={a_ext['AUROC']:.3f})"
)
ax.plot(
    fpr_b,
    tpr_b,
    linewidth=2,
    label=f"Model B (AUROC={b_ext['AUROC']:.3f})"
)
ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1
)

ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Hospital B external ROC curves")
ax.legend()
ax.grid(alpha=0.25)

save_figure(
    fig,
    "27_Figure6_external_ROC.png"
)

# ------------------------------------------------------------------
# Figure 7 - External PR curves
# ------------------------------------------------------------------
print("  Figure 7 - Hospital B precision-recall curves", flush=True)

precision_a, recall_a, _ = precision_recall_curve(
    y_a,
    pred_a["predicted_probability"].to_numpy()
)
precision_b, recall_b, _ = precision_recall_curve(
    y_b,
    pred_b["predicted_probability"].to_numpy()
)

prevalence = y_a.mean()

fig, ax = plt.subplots(figsize=(7.2, 6.2))
ax.plot(
    recall_a,
    precision_a,
    linewidth=2,
    label=f"Model A (AUPRC={a_ext['AUPRC']:.3f})"
)
ax.plot(
    recall_b,
    precision_b,
    linewidth=2,
    label=f"Model B (AUPRC={b_ext['AUPRC']:.3f})"
)
ax.axhline(
    prevalence,
    linestyle="--",
    linewidth=1,
    label=f"Prevalence={prevalence:.3f}"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Hospital B external precision-recall curves")
ax.legend()
ax.grid(alpha=0.25)

save_figure(
    fig,
    "27_Figure7_external_PR.png"
)

# ------------------------------------------------------------------
# Figure 8 - SHAP top 10 Model A external
# ------------------------------------------------------------------
print("  Figure 8 - Model A external SHAP importance", flush=True)

shap_a_ext = (
    shap_all[
        (shap_all["feature_set"] == "Model A - bedside") &
        (shap_all["cohort"] == "B_external_test")
    ]
    .sort_values("mean_abs_SHAP", ascending=True)
    .tail(10)
)

fig, ax = plt.subplots(figsize=(8, 5.8))
ax.barh(
    shap_a_ext["feature"],
    shap_a_ext["mean_abs_SHAP"]
)
ax.set_xlabel("Mean |SHAP|")
ax.set_title("Model A: top external SHAP features")

save_figure(
    fig,
    "27_Figure8_ModelA_external_SHAP_top10.png"
)

# ------------------------------------------------------------------
# Figure 9 - SHAP top 10 Model B external
# ------------------------------------------------------------------
print("  Figure 9 - Model B external SHAP importance", flush=True)

shap_b_ext = (
    shap_all[
        (shap_all["feature_set"] == "Model B - full clinical") &
        (shap_all["cohort"] == "B_external_test")
    ]
    .sort_values("mean_abs_SHAP", ascending=True)
    .tail(10)
)

fig, ax = plt.subplots(figsize=(8, 5.8))
ax.barh(
    shap_b_ext["feature"],
    shap_b_ext["mean_abs_SHAP"]
)
ax.set_xlabel("Mean |SHAP|")
ax.set_title("Model B: top external SHAP features")

save_figure(
    fig,
    "27_Figure9_ModelB_external_SHAP_top10.png"
)

# ------------------------------------------------------------------
# Figure 10 - Calibration slopes internal vs external
# ------------------------------------------------------------------
print("  Figure 10 - Calibration slope transportability", flush=True)

cal_plot = cal[
    cal["cohort"].isin(
        ["A_internal_test", "B_external_test"]
    )
].copy()

fig, ax = plt.subplots(figsize=(8.5, 5.5))

for feature_set, g in cal_plot.groupby(
    "feature_set",
    sort=False
):
    gg = g.set_index("cohort").loc[
        ["A_internal_test", "B_external_test"]
    ].reset_index()

    ax.plot(
        gg["cohort"],
        gg["calibration_slope"],
        marker="o",
        linewidth=2,
        label=feature_set
    )

ax.axhline(
    1.0,
    linestyle="--",
    linewidth=1.2,
    label="Ideal slope = 1"
)

ax.set_ylabel("Calibration slope")
ax.set_xlabel("Cohort")
ax.set_title("Calibration slope from internal to external validation")
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(
    fig,
    "27_Figure10_calibration_slope_transportability.png"
)

print("Publication figures created.", flush=True)

# =============================================================================
# 8. Final summary tables for manuscript
# =============================================================================
print("\n[8/8] Building manuscript-ready summary tables...", flush=True)

# Table 1: compact primary results
table_primary = master[
    [
        "feature_set",
        "cohort",
        "threshold",
        "AUROC",
        "AUPRC",
        "Normalized utility",
        "Sensitivity",
        "Specificity",
        "Precision",
        "F1",
        "Septic patient detection",
        "Non-septic patients with any alert",
        "False alert episodes / 100 non-septic patient-days",
    ]
].copy()

table_primary.to_csv(
    OUTPUT_DIR / "27_Table1_primary_performance.csv",
    index=False
)

# Table 2: external paired CI
table_external_ci = boot_key.copy()
table_external_ci.to_csv(
    OUTPUT_DIR / "27_Table2_external_95CI.csv",
    index=False
)

# Table 3: calibration
table_cal = cal[
    [
        "feature_set",
        "cohort",
        "observed_prevalence",
        "mean_predicted_probability",
        "Brier_score",
        "calibration_intercept",
        "calibration_slope",
        "ECE_10_quantile_bins",
    ]
].copy()

table_cal.to_csv(
    OUTPUT_DIR / "27_Table3_raw_calibration.csv",
    index=False
)

# Table 4: recalibration
table_recal = recal.copy()
table_recal.to_csv(
    OUTPUT_DIR / "27_Table4_validation_only_recalibration.csv",
    index=False
)

# Table 5: selected ablations
table_ablation_b = abl_b_focus[
    [
        "cohort",
        "ablation",
        "feature_count",
        "AUROC",
        "AUPRC",
        "normalized_physionet_utility",
        "sensitivity",
        "specificity",
        "septic_patient_detection_rate",
        "nonseptic_patients_with_any_alert_rate",
        "false_alert_episodes_per_100_nonseptic_patient_days",
    ]
].copy()

table_ablation_b.to_csv(
    OUTPUT_DIR / "27_Table5_ModelB_posthoc_ablation.csv",
    index=False
)

table_ablation_a = abl_a_focus[
    [
        "cohort",
        "ablation",
        "feature_count",
        "AUROC",
        "AUPRC",
        "normalized_physionet_utility",
        "sensitivity",
        "specificity",
        "septic_patient_detection_rate",
        "nonseptic_patients_with_any_alert_rate",
        "false_alert_episodes_per_100_nonseptic_patient_days",
    ]
].copy()

table_ablation_a.to_csv(
    OUTPUT_DIR / "27_Table6_ModelA_posthoc_ablation.csv",
    index=False
)

# =============================================================================
# Human-readable research summary
# =============================================================================
summary_lines = [
    "PHASE 27 FINAL CONSOLIDATED RESEARCH SUMMARY",
    "",
    "PRIMARY MODELS",
    "Model A: HistGradientBoosting bedside/context model, frozen threshold 0.545.",
    "Model B: HistGradientBoosting full clinical model, frozen threshold 0.515.",
    "",
    "PRIMARY CROSS-HOSPITAL FINDING",
    (
        f"Hospital B AUROC: Model A={a_ext['AUROC']:.6f}, "
        f"Model B={b_ext['AUROC']:.6f}."
    ),
    (
        f"Hospital B AUPRC: Model A={a_ext['AUPRC']:.6f}, "
        f"Model B={b_ext['AUPRC']:.6f}."
    ),
    (
        "Hospital B normalized PhysioNet utility: "
        f"Model A={a_ext['normalized_physionet_utility']:.6f}, "
        f"Model B={b_ext['normalized_physionet_utility']:.6f}."
    ),
    (
        "Hospital B septic-patient detection: "
        f"Model A={a_ext['septic_patient_detection_rate']:.6f}, "
        f"Model B={b_ext['septic_patient_detection_rate']:.6f}."
    ),
    (
        "Hospital B non-septic patients with any alert: "
        f"Model A={a_ext['nonseptic_patients_with_any_alert_rate']:.6f}, "
        f"Model B={b_ext['nonseptic_patients_with_any_alert_rate']:.6f}."
    ),
    (
        "Hospital B false alert episodes / 100 non-septic patient-days: "
        f"Model A={a_ext['false_alert_episodes_per_100_nonseptic_patient_days']:.6f}, "
        f"Model B={b_ext['false_alert_episodes_per_100_nonseptic_patient_days']:.6f}."
    ),
    "",
    "INTERPRETATION",
    (
        "The richer full-clinical model performed better within Hospital A, "
        "but the bedside/context model demonstrated better cross-hospital "
        "detection and clinical utility. Model B was more conservative on "
        "Hospital B and produced fewer false alerts."
    ),
    "",
    "CALIBRATION",
    (
        "Raw class-balanced probabilities were substantially overestimated "
        "as absolute risks. Logistic recalibration fitted on A_validation "
        "substantially improved calibration without changing model ranking "
        "or the primary frozen-model external-validation conclusions."
    ),
    "",
    "EXPLAINABILITY / TRANSPORTABILITY",
    (
        "Model A showed a relatively stable SHAP feature hierarchy across hospitals. "
        "Model B showed stronger dependence on contextual and measurement-process "
        "features, and post-hoc ablation implicated HospAdmTime as a potentially "
        "hospital-specific predictor."
    ),
    "",
    "ROBUSTNESS",
    (
        "Model A performance depended strongly on ICULOS. Pure physiology-only "
        "variants retained signal but had materially lower discrimination and utility "
        "with substantially higher alert burden."
    ),
]

summary_path = OUTPUT_DIR / "27_final_research_summary.txt"
summary_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

metadata = {
    "phase": 27,
    "purpose":
        "Final consolidation of frozen primary results, confidence intervals, calibration, explainability, transportability, and post-hoc robustness analyses.",
    "new_models_trained": False,
    "new_thresholds_selected": False,
    "bootstrap_rerun": False,
    "SHAP_rerun": False,
    "primary_external_results_changed": False,
    "figures_created": 10,
    "publication_tables_created": 6,
}

with open(
    OUTPUT_DIR / "27_consolidation_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 108, flush=True)
print("PHASE 27 COMPLETE", flush=True)
print("=" * 108, flush=True)

print("\nPrimary consolidated performance:", flush=True)
print(
    table_primary.to_string(
        index=False,
        formatters={
            "threshold": "{:.3f}".format,
            "AUROC": "{:.6f}".format,
            "AUPRC": "{:.6f}".format,
            "Normalized utility": "{:.6f}".format,
            "Sensitivity": "{:.6f}".format,
            "Specificity": "{:.6f}".format,
            "Precision": "{:.6f}".format,
            "F1": "{:.6f}".format,
            "Septic patient detection": "{:.6f}".format,
            "Non-septic patients with any alert": "{:.6f}".format,
            "False alert episodes / 100 non-septic patient-days": "{:.6f}".format,
        }
    )
)

print("\nPublication package saved to:", flush=True)
print(OUTPUT_DIR, flush=True)

print("\nCreated:", flush=True)
print("  - 6 manuscript-ready CSV tables", flush=True)
print("  - 10 publication figures (300 dpi PNG)", flush=True)
print("  - consolidated bootstrap / calibration / SHAP / ablation tables", flush=True)
print("  - final plain-text research summary", flush=True)

print("\nIMPORTANT:", flush=True)
print("1. No model was retrained.", flush=True)
print("2. No threshold was changed.", flush=True)
print("3. No bootstrap or SHAP analysis was rerun.", flush=True)
print("4. Primary external-validation results remain exactly as frozen in Phase 19.", flush=True)
print("5. Post-hoc analyses remain clearly separated from confirmatory primary results.", flush=True)
