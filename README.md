# Explainable Machine Learning for Early Sepsis Prediction

## A Cross-Hospital Validation Study

This repository contains the reproducible machine-learning pipeline for a Master's research project investigating explainable early sepsis prediction, cross-hospital transportability, and the influence of clinical measurement patterns using the PhysioNet/Computing in Cardiology Challenge 2019 dataset.

The project combines a primary cross-hospital model comparison with a subsequent investigation of measurement-history features and their contribution to predictive performance.

## Research Questions

The primary study investigates:

1. Can a relatively simple lab-free bedside/context model retain useful early-sepsis prediction performance when transferred to another hospital?
2. How does it compare with a richer model incorporating laboratory and broader clinical information?
3. How do clinical measurement availability and measurement-history patterns influence early-sepsis prediction?
4. Do measurement-history features improve predictive performance and cross-hospital transportability?

## Dataset

The study uses the public PhysioNet 2019 early-sepsis dataset:

- Hospital System A: 20,336 patients
- Hospital System B: 20,000 patients
- Total: 40,336 ICU patients

Raw PhysioNet records are not included in this repository.

See `data/README.md` for dataset setup instructions.

## Study Design

Hospital identity was preserved throughout the study.

Hospital A was used for model training, validation, threshold selection, and internal testing. Hospital B was reserved for external validation.

Primary models and operating thresholds were frozen before external performance evaluation.

The research is organized into two main experimental components:

- **Primary study (Phases 01–27):** Cross-hospital comparison of the bedside/context Model A and richer clinical Model B.
- **Measurement-history extension (Phases 28–29):** Investigation of measurement availability, elapsed time since previous observations, and never-observed indicators.

The second component extends the original Model A experiment without replacing the original Model A/Model B comparison.

## Primary Study: Original Model A and Model B

### Model A - Bedside / Context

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

It should not be interpreted as a purely physiological model because temporal ICU context and measurement availability contribute materially to prediction.

### Model B - Full Clinical

The broader model combines bedside variables with contextual variables, selected laboratory measurements, and measurement-missingness indicators.

The final Model B contains 64 predictors.

### Machine-Learning Methods

- Logistic Regression
- Random Forest
- HistGradientBoosting

HistGradientBoosting was selected as the final learner for both feature-set comparisons.

## Primary Study: Evaluation

The original comparison includes:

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

## Primary Study: Main Results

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

The richer clinical model performed better within the development hospital, whereas the simpler bedside/context model retained better sensitivity, AUPRC, early-detection utility, and septic-patient detection during external validation.

Model B was more conservative externally and generated fewer false alerts.

## Explainability and Transportability

SHAP analysis identified `ICULOS`, temperature, age, heart rate, respiratory rate, and blood-pressure variables among the major Model A contributors.

The richer Model B showed larger cross-hospital changes in the behavior of several contextual and measurement-process variables.

Exploratory post-hoc ablation suggested that `HospAdmTime` may encode hospital-specific information contributing to transportability loss.

Post-hoc analyses are reported separately from the frozen primary comparison.

## Calibration

Class-balanced training produced poorly calibrated raw probabilities.

A secondary logistic recalibration model was fitted using Hospital A validation data only and applied unchanged to the Hospital A internal test and Hospital B external test.

Recalibration substantially improved absolute-risk estimation without changing the primary discrimination or clinical-utility conclusions.

---

# Measurement-History Extension: Phases 28–29

## Research Motivation

Clinical measurements in intensive care units are not necessarily collected at regular intervals.

The absence of a measurement can reflect clinical monitoring decisions, patient condition, workflow, or differences in hospital practice.

Consequently, missingness is not necessarily random and measurement availability may contain additional predictive information.

The Phase 28–29 extension investigates whether explicitly representing measurement history provides additional information beyond conventional clinical values and missingness indicators.

## Phase 28: Measurement-History Audit

Phase 28 performs an aggregate audit of measurement-history characteristics in Hospital A and Hospital B.

The audit investigates:

- Measurement missingness.
- Time differences between consecutive observations.
- Hourly data integrity.
- Cohort characteristics.
- Differences in measurement patterns between hospital systems.

The audit exports aggregate summaries only. Patient identifiers are not included in the exported audit results.

## Phase 29: Experimental Design

Phase 29 introduces three experimental configurations using the original Model A clinical variables.

| Variant | Features | Description |
|---|---:|---|
| A0 | 9 | Original clinical and contextual predictors |
| A1 | 15 | A0 plus six measurement-missingness indicators |
| A2 | 27 | A1 plus twelve measurement-history features |

### A0: Clinical Baseline

The nine predictors consist of:

- Six bedside physiological variables.
- Age.
- Gender.
- ICU length of stay (`ICULOS`).

### A1: Measurement Missingness

A1 adds six indicators representing whether each bedside physiological variable has been observed.

This configuration evaluates the contribution of measurement availability beyond the clinical values themselves.

### A2: Measurement History

A2 extends A1 with twelve additional features:

- Six elapsed-time-since-previous-observation variables (`Delta-t`).
- Six never-observed indicators.

The elapsed-time variables represent the time since the most recent observation of each physiological variable.

The never-observed indicators distinguish variables that have not yet been measured from variables that have previously been observed.

The resulting configuration contains 27 predictors.

## Phase 29: Experimental Pipeline

The implementation is organized into the following steps:

| Phase | Implementation | Purpose |
|---|---|---|
| 29.1 | Feature construction | Build measurement-history features for both hospitals |
| 29.1 | Independent validation | Verify derived features, patient-hour keys, and data integrity |
| 29.2 | Dataset construction | Generate A0, A1 and A2 experimental datasets |
| 29.2 | Dataset validation | Verify experimental dataset integrity |
| 29.3 | Model training | Train experimental models and select operating thresholds |
| 29.4 | Internal evaluation | Evaluate frozen models on Hospital A internal test |
| 29.5 | External evaluation | Evaluate frozen models on Hospital B external test |
| 29.6 | Paired bootstrap | Estimate uncertainty using patient-level paired resampling |
| 29.7 | Observation-density analysis | Compare measurement-density characteristics between hospitals |
| 29.8 | Publication finalization | Verify paired comparisons and generate publication tables |

### Experimental Separation

Hospital A training data is used for model fitting.

Hospital A validation data is used for threshold selection.

Hospital A internal test data is reserved for internal evaluation.

Hospital B is used exclusively for frozen external evaluation.

The models are not refitted on Hospital B, and operating thresholds are not retuned using external test data.

## Phase 29: Internal Test Results

The following results were obtained using frozen models and validation-selected thresholds.

| Metric | A0 | A1 | A2 |
|---|---:|---:|---:|
| AUROC | 0.7639 | 0.7775 | 0.7785 |
| AUPRC | 0.0968 | 0.1047 | 0.1042 |
| Normalized PhysioNet utility | 0.3554 | 0.3748 | 0.3739 |
| Sensitivity | 49.7% | 52.8% | 53.0% |
| Specificity | 88.8% | 87.9% | 87.7% |

The addition of measurement-missingness indicators improved internal discrimination and clinical utility relative to A0.

A2 achieved a slightly higher AUROC than A1, while A1 achieved slightly higher AUPRC and normalized utility.

These results suggest that measurement-history information may contribute to internal predictive performance, although the magnitude and generalizability of the improvements require external evaluation.

## Phase 29: External Test Results

Hospital B was used exclusively for frozen external evaluation.

| Metric | A0 | A1 | A2 |
|---|---:|---:|---:|
| AUROC | 0.7430 | 0.7427 | 0.7349 |
| AUPRC | 0.0668 | 0.0669 | 0.0673 |
| Normalized PhysioNet utility | 0.2588 | 0.2604 | 0.2599 |
| Sensitivity | 42.7% | 43.5% | 43.9% |
| Specificity | 91.1% | 90.8% | 90.6% |

### Initial Interpretation

The external results show that the addition of measurement-history features does not produce a consistent improvement across all performance metrics.

A1 maintains AUROC close to A0 while showing small improvements in AUPRC and normalized utility.

A2 achieves slightly higher AUPRC and sensitivity but has lower AUROC than A0 and A1.

These findings highlight the importance of evaluating measurement-history representations across hospitals rather than relying exclusively on internal test performance.

## Phase 29: Statistical Validation

A paired patient-level bootstrap analysis was conducted on Hospital B.

Experimental configuration:

- Bootstrap unit: patient.
- Hospital B patients: 20,000.
- Bootstrap replicates: 500.
- Random seed: 42.
- Confidence intervals: percentile 95% confidence intervals.
- Paired model comparisons: A1 − A0, A2 − A0, and A2 − A1.

The analysis preserves the paired structure of model comparisons by using the same patient resamples for each configuration.

Phase 29.8 independently verifies the saved paired differences against the individual model bootstrap replicates and reproduces the original bootstrap confidence intervals.

The resulting publication package includes:

- Model-level external performance.
- Paired model comparisons.
- Bootstrap confidence intervals.
- Corrected publication metadata.
- An independent validation report.

These comparisons are intended to assess uncertainty in the observed external performance differences, not to establish clinical effectiveness.

## Phase 29: Observation-Density Analysis

An additional analysis investigates the distribution of measurement density across Hospital A and Hospital B.

The analysis covers six physiological variables and produces:

- Cohort-level observation-density summaries.
- Patient-level aggregate observation-density summaries.
- Hospital B versus Hospital A comparisons.

Only aggregate summaries are exported.

The analysis provides additional context for interpreting the cross-hospital measurement-history results.

## Limitations of the Measurement-History Extension

The Phase 29 results should be interpreted with the following limitations:

- Measurement-history features do not consistently improve external discrimination.
- The external evaluation is based on two hospital systems from the PhysioNet 2019 dataset.
- Elapsed-time features are implemented using elapsed time since the previous observation, without a cap.
- Dedicated calibration analysis for the A0/A1/A2 comparison remains outstanding.
- Outcome-stratified analysis of monitoring density and predictive performance remains outstanding.

The extension should therefore be interpreted as an empirical investigation of measurement-history representations rather than evidence that more measurement-history features necessarily improve generalization.

---

# Repository Structure

```text
Sepsis2019/
│
├── src/
│   ├── 01_... through 27_...
│   ├── phase28_measurement_history_audit.py
│   ├── phase29_01_build_measurement_history_features.py
│   ├── phase29_01_validate_measurement_history_features.py
│   ├── phase29_02_build_experimental_datasets.py
│   ├── phase29_02_inspect_modelA_partitions.py
│   ├── phase29_02_validate_experimental_datasets.py
│   ├── phase29_03_train_models_and_select_thresholds.py
│   ├── phase29_04_internal_test_evaluation.py
│   ├── phase29_05_external_test_evaluation.py
│   ├── phase29_06_external_paired_patient_bootstrap.py
│   ├── phase29_07_observation_density_analysis.py
│   └── phase29_08_finalize_publication_results.py
│
├── data/
│   └── README.md
│
├─
│
├── results/
│   ├── phase27_publication_consolidation/
│   └── phase29_measurement_pattern_experiment/
│       └── publication/
│           ├── phase29_external_model_comparison.csv
│           ├── phase29_external_paired_comparison.csv
│           ├── phase29_external_evaluation_metadata.json
│           ├── phase29_publication_metadata.json
│           └── phase29_08_validation_report.json
│
├── README.md
├── requirements.txt
└── .gitignore
```

Raw datasets, patient-level records, serialized models, and intermediate experimental outputs are excluded from GitHub.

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

Run the original pipeline sequentially from the repository root:

```bash
python src/01_dataset_quality_audit.py
# Continue through the original pipeline
python src/27_final_results_consolidation.py
```

The measurement-history extension requires the outputs from the earlier phases.

Run Phase 28:

```bash
python src/phase28_measurement_history_audit.py
```

Build and validate measurement-history features:

```bash
python src/phase29_01_build_measurement_history_features.py --self-test
python src/phase29_01_build_measurement_history_features.py --build
python src/phase29_01_validate_measurement_history_features.py
```

Inspect and construct experimental datasets:

```bash
python src/phase29_02_inspect_modelA_partitions.py
python src/phase29_02_build_experimental_datasets.py
python src/phase29_02_validate_experimental_datasets.py
```

Train and evaluate the experimental models:

```bash
python src/phase29_03_train_models_and_select_thresholds.py
python src/phase29_04_internal_test_evaluation.py
python src/phase29_05_external_test_evaluation.py
```

Run paired bootstrap and observation-density analysis:

```bash
python src/phase29_06_external_paired_patient_bootstrap.py
python src/phase29_07_observation_density_analysis.py
```

Finalize publication results:

```bash
python src/phase29_08_finalize_publication_results.py
```

Later phases depend on artifacts produced by earlier phases.

## Reproducibility and Data Protection

- Patient-level train/validation/test separation is preserved.
- Imputation uses only current and past observations.
- Primary models and thresholds are selected before external performance evaluation.
- Randomized procedures use controlled seeds where applicable.
- Patient-level bootstrap resampling preserves paired model comparisons.
- Original experimental outputs are retained separately from publication outputs.
- Patient identifiers are excluded from aggregate publication summaries.
- Raw patient datasets and serialized model files are not published in the repository.

## Publication Outputs

Original consolidated publication results:

`results/phase27_publication_consolidation/`

Measurement-history extension publication results:

`results/phase29_measurement_pattern_experiment/publication/`

The Phase 29 publication package contains the external model comparison, paired comparison results, metadata, and independent validation report.

## Author

Jihane Lagha

Master's Machine Learning Research Project

Repository: https://github.com/JihaneLagha/explainable-sepsis-cross-hospital
