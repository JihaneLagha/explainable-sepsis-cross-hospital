from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DATA_DIR = BASE_DIR / "model_data"
LOG_DIR = BASE_DIR / "results" / "phase10_logistic_baseline"
TREE_DIR = BASE_DIR / "results" / "phase11_tree_model_comparison"
OUTPUT_DIR = BASE_DIR / "results" / "phase12_validation_alert_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_FILE = MODEL_DATA_DIR / "09_A_validation_modelA.pkl.gz"

PREDICTION_FILES = {
    "logistic_regression":
        LOG_DIR / "10_validation_predictions.pkl.gz",
    "random_forest":
        TREE_DIR / "11_random_forest_validation_predictions.pkl.gz",
    "hist_gradient_boosting":
        TREE_DIR / "11_hist_gradient_boosting_validation_predictions.pkl.gz",
}

print("=" * 92)
print("PHASE 12 - PATIENT-LEVEL VALIDATION ALERT ANALYSIS")
print("=" * 92)

val = pd.read_pickle(VAL_FILE, compression="gzip").reset_index(drop=True)

required_val_cols = ["patient_id", "ICULOS", "SepsisLabel"]
for col in required_val_cols:
    if col not in val.columns:
        raise ValueError(f"Validation data missing required column: {col}")

def count_alert_episodes(pred_series):
    """Count runs of 1s as distinct alert episodes."""
    p = pred_series.astype(int).to_numpy()
    if len(p) == 0:
        return 0
    return int(np.sum((p == 1) & np.r_[True, p[:-1] == 0]))

summary_rows = []
patient_level_outputs = []

for model_name, pred_path in PREDICTION_FILES.items():
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    pred = pd.read_pickle(pred_path, compression="gzip").reset_index(drop=True)

    if len(pred) != len(val):
        raise ValueError(
            f"{model_name}: prediction rows ({len(pred)}) != validation rows ({len(val)})"
        )

    # Strong row-order integrity checks
    if not pred["patient_id"].equals(val["patient_id"]):
        raise ValueError(f"{model_name}: patient_id order mismatch")
    if not pred["SepsisLabel"].astype(int).equals(val["SepsisLabel"].astype(int)):
        raise ValueError(f"{model_name}: SepsisLabel order mismatch")

    work = val[["patient_id", "ICULOS", "SepsisLabel"]].copy()
    work["predicted_probability"] = pred["predicted_probability"].to_numpy()
    work["alert"] = pred["pred_selected_threshold"].astype(int).to_numpy()

    patient_rows = []

    for patient_id, g in work.groupby("patient_id", sort=False):
        g = g.sort_values("ICULOS").reset_index(drop=True)

        septic = int((g["SepsisLabel"] == 1).any())
        any_alert = int((g["alert"] == 1).any())

        alert_episodes = count_alert_episodes(g["alert"])

        first_alert_hour = (
            float(g.loc[g["alert"] == 1, "ICULOS"].min())
            if any_alert else np.nan
        )

        if septic:
            first_positive_hour = float(
                g.loc[g["SepsisLabel"] == 1, "ICULOS"].min()
            )

            on_target = g[
                (g["SepsisLabel"] == 1) &
                (g["alert"] == 1)
            ]

            any_on_target_alert = int(not on_target.empty)

            first_on_target_alert_hour = (
                float(on_target["ICULOS"].min())
                if not on_target.empty else np.nan
            )

            # Challenge labels start approximately 6 h before defined onset.
            # This provides an approximate onset hour for descriptive analysis.
            estimated_onset_hour = first_positive_hour + 6.0

            if not np.isnan(first_on_target_alert_hour):
                approximate_lead_time = (
                    estimated_onset_hour -
                    first_on_target_alert_hour
                )
                timely_by_estimated_onset = int(approximate_lead_time >= 0)
            else:
                approximate_lead_time = np.nan
                timely_by_estimated_onset = 0

            # Alerts before the challenge positive window are counted separately.
            pre_window_alert = int(
                (
                    (g["alert"] == 1) &
                    (g["ICULOS"] < first_positive_hour)
                ).any()
            )
        else:
            first_positive_hour = np.nan
            any_on_target_alert = np.nan
            first_on_target_alert_hour = np.nan
            estimated_onset_hour = np.nan
            approximate_lead_time = np.nan
            timely_by_estimated_onset = np.nan
            pre_window_alert = np.nan

        patient_rows.append({
            "model": model_name,
            "patient_id": patient_id,
            "septic_patient": septic,
            "any_alert": any_alert,
            "alert_episodes": alert_episodes,
            "first_alert_hour": first_alert_hour,
            "first_positive_label_hour": first_positive_hour,
            "any_on_target_alert": any_on_target_alert,
            "first_on_target_alert_hour": first_on_target_alert_hour,
            "estimated_sepsis_onset_hour": estimated_onset_hour,
            "approximate_lead_time_hours": approximate_lead_time,
            "timely_by_estimated_onset": timely_by_estimated_onset,
            "pre_positive_window_alert": pre_window_alert,
            "patient_hours": int(len(g)),
        })

    patient_df = pd.DataFrame(patient_rows)
    patient_level_outputs.append(patient_df)

    septic_df = patient_df[patient_df["septic_patient"] == 1].copy()
    nonseptic_df = patient_df[patient_df["septic_patient"] == 0].copy()

    # Patient-level detection within challenge-positive window
    patient_detection_rate = float(
        septic_df["any_on_target_alert"].mean()
    )

    timely_detection_rate = float(
        septic_df["timely_by_estimated_onset"].mean()
    )

    # How many non-septic patients ever receive >=1 alert
    nonseptic_any_alert_rate = float(
        nonseptic_df["any_alert"].mean()
    )

    # Alert episodes among non-septic patients per 100 patient-days
    nonseptic_episodes = int(nonseptic_df["alert_episodes"].sum())
    nonseptic_hours = int(nonseptic_df["patient_hours"].sum())
    nonseptic_patient_days = nonseptic_hours / 24.0

    false_alert_episodes_per_100_patient_days = (
        nonseptic_episodes / nonseptic_patient_days * 100
        if nonseptic_patient_days > 0 else np.nan
    )

    # Row-level false-positive burden across ALL negative-label hours
    negative_rows = work[work["SepsisLabel"] == 0]
    false_positive_alert_rows = int(
        (negative_rows["alert"] == 1).sum()
    )
    false_alert_rows_per_100_negative_hours = (
        false_positive_alert_rows / len(negative_rows) * 100
    )

    lead = septic_df.loc[
        septic_df["timely_by_estimated_onset"] == 1,
        "approximate_lead_time_hours"
    ].dropna()

    summary_rows.append({
        "model": model_name,
        "validation_patients": int(len(patient_df)),
        "septic_patients": int(len(septic_df)),
        "nonseptic_patients": int(len(nonseptic_df)),
        "septic_patient_detection_rate":
            patient_detection_rate,
        "timely_detection_rate_by_estimated_onset":
            timely_detection_rate,
        "nonseptic_patients_with_any_alert_rate":
            nonseptic_any_alert_rate,
        "false_alert_episodes_per_100_nonseptic_patient_days":
            false_alert_episodes_per_100_patient_days,
        "false_alert_rows_per_100_negative_hours":
            false_alert_rows_per_100_negative_hours,
        "median_approx_lead_time_hours_among_timely_detected":
            float(lead.median()) if len(lead) else np.nan,
        "p25_approx_lead_time_hours":
            float(lead.quantile(0.25)) if len(lead) else np.nan,
        "p75_approx_lead_time_hours":
            float(lead.quantile(0.75)) if len(lead) else np.nan,
        "total_alert_episodes":
            int(patient_df["alert_episodes"].sum()),
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "12_validation_patient_alert_summary.csv",
    index=False
)

patient_all = pd.concat(
    patient_level_outputs,
    ignore_index=True
)
patient_all.to_csv(
    OUTPUT_DIR / "12_validation_patient_level_details.csv",
    index=False
)

print("\nPatient-level validation alert summary:")
print(
    summary_df[
        [
            "model",
            "septic_patient_detection_rate",
            "timely_detection_rate_by_estimated_onset",
            "nonseptic_patients_with_any_alert_rate",
            "false_alert_episodes_per_100_nonseptic_patient_days",
            "false_alert_rows_per_100_negative_hours",
            "median_approx_lead_time_hours_among_timely_detected",
        ]
    ].to_string(
        index=False,
        formatters={
            "septic_patient_detection_rate": "{:.4f}".format,
            "timely_detection_rate_by_estimated_onset": "{:.4f}".format,
            "nonseptic_patients_with_any_alert_rate": "{:.4f}".format,
            "false_alert_episodes_per_100_nonseptic_patient_days": "{:.3f}".format,
            "false_alert_rows_per_100_negative_hours": "{:.3f}".format,
            "median_approx_lead_time_hours_among_timely_detected": "{:.2f}".format,
        }
    )
)

print("\nInterpretation note:")
print("The approximate lead-time calculation assumes the first positive challenge label")
print("begins about 6 hours before defined sepsis onset. It is descriptive and will")
print("be reported cautiously, especially for patients positive from their first recorded hour.")

print("\nFiles saved to:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("1. Validation data only were analyzed.")
print("2. A_internal_test remains untouched.")
print("3. B_external_test remains untouched.")
print("4. Consecutive positive hourly predictions were collapsed into one alert episode.")
