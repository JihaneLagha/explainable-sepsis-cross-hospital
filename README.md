# Explainable Machine Learning for Early Sepsis Prediction

## A Cross-Hospital Validation Study

This repository contains the reproducible machine-learning pipeline for a
Master's research project investigating explainable early sepsis prediction
and cross-hospital transportability using the PhysioNet/Computing in
Cardiology Challenge 2019 dataset.

## Research Question

Can a relatively simple lab-free bedside/context model retain useful
early-sepsis prediction performance when transferred to another hospital,
and how does it compare with a richer model incorporating laboratory and
broader clinical information?

## Dataset

The study uses the public PhysioNet 2019 early-sepsis dataset:

- Hospital System A: 20,336 patients
- Hospital System B: 20,000 patients
- Total: 40,336 ICU patients

Raw PhysioNet records are not included in this repository.

See `data/README.md` for dataset setup instructions.

## Study Design

Hospital identity was preserved.

Hospital A was used for training, validation, threshold selection, and
internal testing. Hospital B was used for external validation.

Primary models and operating thresholds were frozen before external
performance evaluation.

## Model A - Bedside / Context

The lab-free bedside/context model uses:

- Heart rate
- Oxygen saturation
- Temperature
- Systolic blood pressure
- Mean arterial pressure
- Respiratory rate
- Age
- Gender
- ICU length of stay (`ICULOS`)
- Six measurement-missingness indicators

Model A contains 15 predictors.

It should not be interpreted as a purely physiological model because temporal
ICU context and measurement availability contribute materially to prediction.

## Model B - Full Clinical

The broader model combines bedside variables with contextual variables,
selected laboratory measurements, and measurement-missingness indicators.

The final Model B contains 64 predictors.

## Machine-Learning Methods

- Logistic Regression
- Random Forest
- HistGradientBoosting

HistGradientBoosting was selected as the final learner for both feature-set
comparisons.

## Evaluation

- AUROC
- AUPRC
- Sensitivity
- Specificity
- Precision
- F1-score
- Brier score
- PhysioNet clinical utility
- Septic-patient detection
- False-alert burden
- Patient-level bootstrap confidence intervals
- SHAP explainability
- Cross-hospital feature-shift analysis
- Calibration and validation-only recalibration

## Main Results

### Hospital A Internal Test

| Metric | Model A | Model B |
|---|---:|---:|
| AUROC | 0.7775 | 0.8059 |
| AUPRC | 0.1047 | 0.1027 |
| Normalized PhysioNet utility | 0.3748 | 0.4126 |
| Sensitivity | 52.8% | 58.9% |
| Specificity | 87.9% | 86.1% |
| Septic-patient detection | 77.0% | 78.4% |

### Hospital B External Test

| Metric | Model A | Model B |
|---|---:|---:|
| AUROC | 0.7427 | 0.7351 |
| AUPRC | 0.0669 | 0.0603 |
| Normalized PhysioNet utility | 0.2604 | 0.2438 |
| Sensitivity | 43.5% | 38.8% |
| Specificity | 90.8% | 92.4% |
| Septic-patient detection | 58.8% | 52.4% |
| Non-septic patients with any alert | 31.1% | 23.7% |
| False-alert episodes / 100 non-septic patient-days | 42.5 | 27.8 |

The richer clinical model performed better within the development hospital,
whereas the simpler bedside/context model retained better sensitivity, AUPRC,
early-detection utility, and septic-patient detection during external
validation.

Model B was more conservative externally and generated fewer false alerts.

## Explainability and Transportability

SHAP analysis identified `ICULOS`, temperature, age, heart rate, respiratory
rate, and blood-pressure variables among the major Model A contributors.

The richer Model B showed larger cross-hospital changes in the behavior of
several contextual and measurement-process variables.

Exploratory post-hoc ablation suggested that `HospAdmTime` may encode
hospital-specific information contributing to transportability loss.

Post-hoc analyses are reported separately from the frozen primary comparison.

## Calibration

Class-balanced training produced poorly calibrated raw probabilities.

A secondary logistic recalibration model was fitted using Hospital A
validation data only and applied unchanged to the Hospital A internal test
and Hospital B external test.

Recalibration substantially improved absolute-risk estimation without
changing the primary discrimination or clinical-utility conclusions.

## Repository Structure

```text
Sepsis2019/
  src/                     # Numbered pipeline, phases 01-27
  data/                    # Dataset setup documentation
  docs/                    # Proposal and manuscript files
  results/
    phase27_publication_consolidation/
  README.md
  requirements.txt
  .gitignore
```

## Running the Pipeline

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the PhysioNet datasets in:

```text
training_setA/
training_setB/
```

Run the scripts sequentially from the repository root:

```bash
python src/01_dataset_quality_audit.py
python src/02_missingness_and_clinical_consistency.py
...
python src/27_final_results_consolidation.py
```

Later phases depend on artifacts produced by earlier phases.

## Reproducibility Notes

- Patient-level train/validation/test separation is preserved.
- Imputation uses only current and past observations.
- Primary models and thresholds were selected before external performance evaluation.
- Randomized procedures use controlled seeds where applicable.
- Primary and post-hoc exploratory analyses are kept distinct.

## Final Publication Outputs

Final consolidated tables and figures are available under:

`results/phase27_publication_consolidation/`

## Author

Jihane Lagha

Master's Machine Learning Research Project
