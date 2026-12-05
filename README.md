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

Hospital A was used for model training, validation, threshold selection, and internal testing. Hospital B was used for external evaluation.

Primary models and operating thresholds were frozen before external performance evaluation.

The research is organized into two main experimental components:

- **Primary study (Phases 01–27):** Cross-hospital comparison of the bedside/context Model A and richer clinical Model B.
- **Measurement-history extension (Phases 28–29):** Investigation of measurement availability, elapsed time since previous observations, and never-observed indicators.

The second component extends the original Model A experiment without replacing the original Model A/Model B comparison.

# Primary Study: Original Model A and Model B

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

It should not be interpreted as a purely physiological model because temporal ICU context and measurement availability contribute materially to prediction.

## Model B - Full Clinical

The broader model combines bedside variables with contextual variables, selected laboratory measurements, and measurement-missingness indicators.

The final Model B contains 64 predictors.

## Machine-Learning Methods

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

The richer clinical model performed better within the development hospital, whereas the simpler bedside/context model retained better sensitivity, AUPRC, early-detection utility, and septic-patient detection during external evaluation.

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

## Phase 29: Original Experimental Design

The initial Phase 29 experiment introduces three experimental configurations using the original Model A clinical variables.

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

## Phase 29: Initial Experimental Pipeline

The implementation initially covers the following steps:

| Phase | Implementation | Purpose |
|---|---|---|
| 29.1 | Feature construction | Build measurement-history features for both hospitals |
| 29.1 | Independent validation | Verify derived features, patient-hour keys, and data integrity |
| 29.2 | Dataset construction | Generate A0, A1 and A2 experimental datasets |
| 29.2 | Dataset validation | Verify experimental dataset integrity |
| 29.3 | Model training | Train experimental models and select operating thresholds |
| 29.4 | Internal evaluation | Evaluate frozen models on Hospital A internal test |
| 29.5 | External evaluation | Evaluate models on Hospital B |
| 29.6 | Paired bootstrap | Estimate uncertainty using patient-level paired resampling |
| 29.7 | Observation-density analysis | Compare measurement-density characteristics between hospitals |
| 29.8 | Publication finalization | Verify paired comparisons and generate publication tables |

### Experimental Separation

Hospital A training data is used for model fitting.

Hospital A validation data is used for threshold selection.

Hospital A internal test data is reserved for internal evaluation.

Hospital B is used for external evaluation.

The models are not refitted on Hospital B, and operating thresholds are not retuned using external test data.

## Phase 29: Initial Internal Test Results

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

## Phase 29: Initial External Test Results

Hospital B was used for external evaluation.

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

## Phase 29: Initial Statistical Validation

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

These comparisons assess uncertainty in observed external performance differences, not clinical effectiveness.

## Phase 29: Observation-Density Analysis

An additional analysis investigates the distribution of measurement density across Hospital A and Hospital B.

The analysis covers six physiological variables and produces:

- Cohort-level observation-density summaries.
- Patient-level aggregate observation-density summaries.
- Hospital B versus Hospital A comparisons.

Only aggregate summaries are exported.

The analysis provides additional context for interpreting the cross-hospital measurement-history results.

---

# Phase 29: Extended Sensitivity, Calibration and Statistical Analysis

Following the initial A0/A1/A2 experiment, additional phases were introduced to investigate the sensitivity of elapsed-time features, calibration behavior, and the stability of the observed performance differences.

These analyses extend the original experiment without replacing the original A0/A1/A2 comparison.

## Phase 29.9: Delta-t Sensitivity Analysis

Phase 29.9 investigates whether limiting the elapsed time since the previous observation changes the predictive performance of the measurement-history configuration.

Four experimental configurations are compared:

| Experiment | Configuration | Description |
|---|---|---|
| E0 | Original | Uncapped elapsed-time representation |
| E1 | 24-hour cap | Elapsed time capped at 24 hours |
| E2 | 72-hour cap | Elapsed time capped at 72 hours |
| E3 | P99 cap | Elapsed time capped using the 99th-percentile limit |

The purpose is to investigate whether extreme elapsed-time values influence model performance and whether a more constrained representation offers better generalization.

### Validation Results

| Experiment | AUROC | AUPRC | Brier score | Normalized utility |
|---|---:|---:|---:|---:|
| E0 | 0.7610 | 0.1073 | 0.1423 | 0.3615 |
| E1 | 0.7620 | 0.1046 | 0.1424 | 0.3669 |
| E2 | 0.7624 | 0.1038 | 0.1426 | 0.3620 |
| E3 | 0.7649 | 0.1063 | 0.1419 | 0.3600 |

The validation results show small differences between the elapsed-time configurations.

E3 achieves the highest validation AUROC, while E1 achieves the highest validation normalized utility.

These differences alone do not establish that a capped representation is superior.

## Phase 29.10: Calibration Analysis

Phase 29.10 evaluates calibration behavior for E0–E3.

Calibration is fitted using Hospital A validation data only.

The analysis includes:

- Brier score before and after calibration.
- Expected Calibration Error (ECE) using ten quantile bins.
- Calibration intercept.
- Calibration slope.
- Preservation of binary decisions.

### Calibration Results

| Experiment | Brier before | Brier after | ECE before | ECE after |
|---|---:|---:|---:|---:|
| E0 | 0.1423 | 0.0202 | 0.3074 | 0.0021 |
| E1 | 0.1424 | 0.0202 | 0.3071 | 0.0021 |
| E2 | 0.1426 | 0.0202 | 0.3080 | 0.0021 |
| E3 | 0.1419 | 0.0202 | 0.3066 | 0.0020 |

Calibration substantially reduces the validation Brier score and ECE across all four configurations.

The binary decisions are preserved by the calibration procedure.

**Important methodological qualification:** These are validation-only calibration diagnostics. They must not be interpreted as independent test-cohort calibration estimates.

The calibration analysis in this phase concerns E0–E3 and does not replace a separate calibration study of the original A0/A1/A2 comparison.

## Phase 29.11: Independent Evaluation

Phase 29.11 evaluates the four elapsed-time configurations using the internal and further external evaluation cohorts.

The evaluation includes:

- Raw AUROC.
- Raw AUPRC.
- Calibrated Brier score.
- Raw normalized PhysioNet utility.

### Internal Test Results

| Experiment | AUROC | AUPRC | Calibrated Brier | Normalized utility |
|---|---:|---:|---:|---:|
| E0 | 0.7785 | 0.1042 | 0.02015 | 0.3739 |
| E1 | 0.7778 | 0.1029 | 0.02018 | 0.3698 |
| E2 | 0.7767 | 0.1039 | 0.02016 | 0.3670 |
| E3 | 0.7801 | 0.0996 | 0.02021 | 0.3742 |

### Further External Evaluation Results

| Experiment | AUROC | AUPRC | Calibrated Brier | Normalized utility |
|---|---:|---:|---:|---:|
| E0 | 0.7349 | 0.0673 | 0.01369 | 0.2599 |
| E1 | 0.7360 | 0.0654 | 0.01369 | 0.2634 |
| E2 | 0.7346 | 0.0658 | 0.01369 | 0.2612 |
| E3 | 0.7354 | 0.0655 | 0.01371 | 0.2568 |

### Interpretation

The results show that the capped elapsed-time representations do not consistently outperform the original uncapped representation.

For example:

- E3 achieves the highest internal AUROC.
- E0 achieves the highest internal AUPRC.
- E1 achieves the highest further external AUROC and normalized utility.
- E0 achieves the highest further external AUPRC.

The performance differences are relatively small and require paired statistical analysis before drawing conclusions.

**Cohort qualification:** The further external evaluation cohort (Set B) had already been analyzed in Phases 19–27. It therefore represents further external evaluation, not untouched confirmatory validation.

## Phase 29.12: Paired Patient-Level Bootstrap

Phase 29.12 provides paired patient-level bootstrap comparisons between the experimental configurations.

The analysis preserves the paired structure by evaluating competing configurations on the same patient resamples.

The resulting comparisons support the assessment of uncertainty around observed performance differences.

Phase 29.14 subsequently verifies the reproducibility of the relevant point estimates against the earlier bootstrap outputs.

## Phase 29.13: Bootstrap Robustness Analysis

Phase 29.13 performs an additional paired patient-level bootstrap robustness analysis.

Experimental configuration:

- Primary endpoint: AUPRC.
- Bootstrap unit: patient.
- Bootstrap replicates: 5,000 per cohort.
- Internal test patients: 3,051.
- Further external evaluation patients: 20,000.
- Primary comparisons: E1, E2 and E3 against E0.
- Total prespecified comparisons: six.
- Multiplicity correction: Bonferroni.
- Confidence intervals: simultaneous 95% family-wise confidence intervals.

The same patient resamples are used for paired comparisons.

### Primary Statistical Results

| Cohort | Comparison | Difference in AUPRC | Lower CI | Upper CI |
|---|---|---:|---:|---:|
| Internal | E1 − E0 | -0.001240 | -0.018205 | 0.007764 |
| Internal | E2 − E0 | -0.000260 | -0.015613 | 0.008284 |
| Internal | E3 − E0 | -0.004599 | -0.021304 | 0.003108 |
| Further external | E1 − E0 | -0.001915 | -0.005768 | 0.001419 |
| Further external | E2 − E0 | -0.001478 | -0.004787 | 0.001243 |
| Further external | E3 − E0 | -0.001813 | -0.005490 | 0.001166 |

### Main Statistical Conclusion

**None of the six Bonferroni-adjusted confidence intervals excludes zero.**

Consequently, the analysis does not establish a statistically significant AUPRC difference between any of the capped elapsed-time configurations and the original configuration in either evaluation cohort.

The point estimates are generally negative, but the confidence intervals include zero.

It would therefore be inappropriate to conclude that elapsed-time capping significantly improves or degrades AUPRC based on these comparisons.

The results support a more cautious interpretation: the tested elapsed-time representations produce relatively similar observed predictive performance, with no statistically established AUPRC advantage for the capped alternatives.

## Phase 29.14: Consolidated Statistical Synthesis

Phase 29.14 consolidates the outputs of the preceding experimental phases into a consistent statistical summary.

The synthesis integrates:

- Original validation comparisons.
- Delta-t sensitivity results.
- Calibration diagnostics.
- Internal and further external evaluation results.
- Earlier paired bootstrap comparisons.
- Bootstrap robustness results.

The script performs integrity and cross-phase consistency checks, including:

- Verification of required input files.
- Verification of A0/A1/A2 validation variants.
- Verification of E0–E3 sensitivity and calibration experiments.
- Verification of internal and further external evaluation completeness.
- Verification of 5,000 bootstrap replicates per cohort in Phase 29.13.
- Verification of paired point-estimate reproduction.
- Verification of the six primary AUPRC comparisons.
- Verification of confidence-interval flags and cross-phase consistency.

### Consolidated Outputs

The following files are generated:

| File | Purpose |
|---|---|
| `phase29_14_consolidated_experiment_results.csv` | Consolidated experiment and cohort results |
| `phase29_14_statistical_comparison_summary.csv` | Statistical comparisons and confidence intervals |
| `phase29_14_calibration_summary.csv` | Consolidated calibration diagnostics |
| `phase29_14_research_findings.json` | Machine-readable research findings |
| `phase29_14_integrity_audit.json` | Integrity and consistency verification |
| `phase29_14_run_log.txt` | Execution log |

Phase 29.14 completed successfully with all integrity and cross-phase consistency checks passing.

The synthesis is read-only with respect to upstream results. It does not modify models, thresholds, calibration mappings, or predictions.

## Phase 29.15: Publication Figures and Tables

Phase 29.15 generates publication-quality figures and tables using the frozen outputs from Phase 29.14.

The purpose is to provide a consistent visual and tabular presentation of the experimental findings.

### Publication Figures

Five figures are generated:

| Figure | Description |
|---|---|
| Figure 1 | Primary paired AUPRC comparisons with Bonferroni-adjusted confidence intervals |
| Figure 2 | Raw AUROC comparison across experiments and cohorts |
| Figure 3 | Raw AUPRC comparison across experiments and cohorts |
| Figure 4 | Validation-only calibration diagnostics |
| Figure 5 | Normalized PhysioNet utility comparison |

The figures distinguish between descriptive performance comparisons and statistical inference.

In particular:

- Figure 1 presents the primary statistical comparisons.
- Figures 2 and 3 present descriptive discrimination results.
- Figure 4 presents validation-only calibration diagnostics.
- Figure 5 presents descriptive clinical-utility comparisons.

The existing Phase 29.10 reliability diagram is also retained as an additional calibration visualization.

### Publication Tables

The publication package includes:

- `table_01_consolidated_experiment_results.csv`
- `table_02_statistical_comparisons.csv`
- `table_03_calibration_summary.csv`

Additional documentation is provided through:

- `phase29_15_figure_captions.md`
- `phase29_15_manifest.json`

The manifest records the input files, generated outputs, primary endpoint, bootstrap configuration, statistical conclusion, and methodological qualifications.

### Phase 29.15 Integrity

Phase 29.15 operates on the consolidated Phase 29.14 outputs.

It does not perform:

- Model retraining.
- Calibration refitting.
- Threshold retuning.
- Test-set selection.
- Prediction modification.

The publication figures and tables therefore represent the previously completed experiments rather than new model evaluations.

## Limitations of the Measurement-History Extension

The Phase 29 results should be interpreted with the following limitations:

- Measurement-history features do not consistently improve external discrimination.
- The evaluation is based on two hospital systems from the PhysioNet 2019 dataset.
- The further external evaluation cohort was previously analyzed in Phases 19–27 and is not untouched confirmatory validation.
- Elapsed-time features were originally implemented without a cap; subsequent sensitivity experiments evaluated alternative caps.
- The six prespecified paired AUPRC comparisons do not establish statistically significant differences between E0 and E1–E3.
- Calibration analysis for E0–E3 has been completed using Hospital A validation data only. A separate calibration analysis for the original A0/A1/A2 comparison remains outstanding.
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
│   │
│   ├── phase29_01_build_measurement_history_features.py
│   ├── phase29_01_validate_measurement_history_features.py
│   │
│   ├── phase29_02_build_experimental_datasets.py
│   ├── phase29_02_inspect_modelA_partitions.py
│   ├── phase29_02_validate_experimental_datasets.py
│   │
│   ├── phase29_03_train_models_and_select_thresholds.py
│   ├── phase29_04_internal_test_evaluation.py
│   ├── phase29_05_external_test_evaluation.py
│   ├── phase29_06_external_paired_patient_bootstrap.py
│   ├── phase29_07_observation_density_analysis.py
│   ├── phase29_08_finalize_publication_results.py
│   │
│   ├── phase29_09_delta_t_sensitivity.py
│   ├── phase29_10_calibration_analysis.py
│   ├── phase29_11_independent_evaluation.py
│   ├── phase29_12_paired_patient_bootstrap.py
│   ├── phase29_13_bootstrap_robustness.py
│   ├── phase29_14_consolidated_synthesis.py
│   └── phase29_15_publication_figures.py
│
├── data/
│   └── README.md
│
├── results/
│   ├── phase27_publication_consolidation/
│   │
│   └── phase29_measurement_pattern_experiment/
│       │
│       ├── publication/
│       │   ├── phase29_external_model_comparison.csv
│       │   ├── phase29_external_paired_comparison.csv
│       │   ├── phase29_external_evaluation_metadata.json
│       │   ├── phase29_publication_metadata.json
│       │   └── phase29_08_validation_report.json
│       │
│       ├── phase29_14_consolidated_synthesis/
│       │   ├── phase29_14_consolidated_experiment_results.csv
│       │   ├── phase29_14_statistical_comparison_summary.csv
│       │   ├── phase29_14_calibration_summary.csv
│       │   ├── phase29_14_research_findings.json
│       │   ├── phase29_14_integrity_audit.json
│       │   └── phase29_14_run_log.txt
│       │
│       └── phase29_15_publication_outputs/
│           ├── figure_01_primary_auprc_forest.png
│           ├── figure_01_primary_auprc_forest.pdf
│           ├── figure_02_raw_auroc_comparison.png
│           ├── figure_02_raw_auroc_comparison.pdf
│           ├── figure_03_raw_auprc_comparison.png
│           ├── figure_03_raw_auprc_comparison.pdf
│           ├── figure_04_validation_calibration_diagnostics.png
│           ├── figure_04_validation_calibration_diagnostics.pdf
│           ├── figure_05_normalized_utility_comparison.png
│           ├── figure_05_normalized_utility_comparison.pdf
│           ├── table_01_consolidated_experiment_results.csv
│           ├── table_02_statistical_comparisons.csv
│           ├── table_03_calibration_summary.csv
│           ├── phase29_15_figure_captions.md
│           └── phase29_15_manifest.json
│
├── README.md
├── requirements.txt
└── .gitignore
```

Raw datasets, patient-level records, serialized models, and large intermediate experimental outputs are excluded from GitHub.

# Running the Pipeline

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the PhysioNet datasets in the expected locations:

```text
training_setA/
training_setB/
```

Refer to `data/README.md` for the dataset setup instructions.

## Original Pipeline: Phases 01–27

Run the original pipeline sequentially from the repository root:

```bash
python src/01_dataset_quality_audit.py
# Continue through the original pipeline
python src/27_final_results_consolidation.py
```

The measurement-history extension requires the outputs from the earlier phases.

## Phase 28: Measurement-History Audit

```bash
python src/phase28_measurement_history_audit.py
```

## Phase 29.1: Feature Construction and Validation

```bash
python src/phase29_01_build_measurement_history_features.py --self-test
python src/phase29_01_build_measurement_history_features.py --build
python src/phase29_01_validate_measurement_history_features.py
```

## Phase 29.2: Experimental Dataset Construction

```bash
python src/phase29_02_inspect_modelA_partitions.py
python src/phase29_02_build_experimental_datasets.py
python src/phase29_02_validate_experimental_datasets.py
```

## Phase 29.3–29.5: Training and Evaluation

```bash
python src/phase29_03_train_models_and_select_thresholds.py
python src/phase29_04_internal_test_evaluation.py
python src/phase29_05_external_test_evaluation.py
```

## Phase 29.6–29.8: Initial Statistical Analysis

```bash
python src/phase29_06_external_paired_patient_bootstrap.py
python src/phase29_07_observation_density_analysis.py
python src/phase29_08_finalize_publication_results.py
```

## Phase 29.9–29.13: Extended Analysis

```bash
python src/phase29_09_delta_t_sensitivity.py
python src/phase29_10_calibration_analysis.py
python src/phase29_11_independent_evaluation.py
python src/phase29_12_paired_patient_bootstrap.py
python src/phase29_13_bootstrap_robustness.py
```

## Phase 29.14–29.15: Consolidation and Publication

```bash
python src/phase29_14_consolidated_synthesis.py
python src/phase29_15_publication_figures.py
```

Later phases depend on artifacts produced by earlier phases. The pipeline should therefore be executed in the specified order.

# Reproducibility and Data Protection

- Patient-level train/validation/test separation is preserved.
- Imputation uses only current and past observations.
- Primary models and thresholds are selected before external performance evaluation.
- Randomized procedures use controlled seeds where applicable.
- Patient-level bootstrap resampling preserves paired model comparisons.
- Multiplicity correction is applied to the six prespecified primary AUPRC comparisons in Phase 29.13.
- Original experimental outputs are retained separately from publication outputs.
- Patient identifiers are excluded from aggregate publication summaries.
- Raw patient datasets and serialized model files are not published in the repository.
- Consolidation and publication-generation phases operate on previously generated results without modifying upstream models or predictions.

# Publication Outputs

## Original Primary Study

`results/phase27_publication_consolidation/`

## Measurement-History Extension

Initial publication results:

`results/phase29_measurement_pattern_experiment/publication/`

Consolidated statistical results:

`results/phase29_measurement_pattern_experiment/phase29_14_consolidated_synthesis/`

Publication figures and tables:

`results/phase29_measurement_pattern_experiment/phase29_15_publication_outputs/`

The Phase 29 publication materials include:

- Original A0/A1/A2 experimental results.
- Delta-t sensitivity comparisons.
- Calibration diagnostics.
- Internal and further external evaluation.
- Paired patient-level bootstrap comparisons.
- Statistical robustness analysis.
- Consolidated research findings.
- Publication-quality figures and tables.
- Integrity and reproducibility metadata.

# Author

Jihane Lagha

Master's Machine Learning Research Project

Repository: https://github.com/JihaneLagha/explainable-sepsis-cross-hospital
