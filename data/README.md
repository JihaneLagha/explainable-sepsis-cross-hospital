# Dataset

This project uses the PhysioNet/Computing in Cardiology Challenge 2019:
Early Prediction of Sepsis from Clinical Data dataset.

The raw patient data are not distributed with this repository.

## Expected local structure

After obtaining the dataset from PhysioNet, place the public training sets
at the repository root:

```text
Sepsis2019/
  training_setA/
  training_setB/
  src/
  results/
  data/
```

The analysis pipeline expects:

- training_setA
- training_setB

## Cohort

- Hospital System A: 20,336 patients
- Hospital System B: 20,000 patients
- Total: 40,336 ICU patients

The dataset contains hourly clinical observations and the SepsisLabel outcome
used by the PhysioNet Challenge.

Users should obtain and use the dataset according to the PhysioNet data-use
and citation requirements.

## Reference

Reyna MA, Josef CS, Jeter R, et al. Early prediction of sepsis from clinical
data: The PhysioNet/Computing in Cardiology Challenge 2019.
Critical Care Medicine. 2020;48(2):210-217.
