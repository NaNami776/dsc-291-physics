# DSC 291: Statistical Analysis in Physics — Team Dark Matter

UC San Diego, Fall 2026. This project uses Majorana Demonstrator waveform predictions to investigate a planted neutrinoless double-beta decay (0νββ) signal near 2039 keV.

## Repository status

This repository is being assembled for the final project. `verify_primary_fit.py` is an independently reconstructed verification of the report's primary fixed-calibration fit. It is not the original complete Steps 1–8 analysis. The executed midterm notebook has been located and checked against its saved outputs; it and the original final-analysis scripts still need to be added to the repository. The complete original analysis and end-to-end reproducibility have not yet been verified.

## Inputs

Obtain the course-provided waveform arrays and cohort indices through the authorized course distribution. Do not redistribute course files without permission. The midterm notebook expects these files in its working directory:

- `train_waveform_small.npy`, `train_energy.npy`, `train_label.npy`
- `test_waveform_small.npy`, `test_energy.npy`, `test_label.npy`
- `final_project_waveform.npy`

The saved midterm output is `final_project_predictions.npy`, a 2 × 35,000 array, with classification scores in row 0 and reconstructed energies in keV in row 1. The independent verification also requires `final_cohort_indices.npz` (arrays A, B, C, Target). Preserve the original waveform order. The raw waveforms and prediction/cohort arrays are not included here.

## Independent fit check

Install NumPy and SciPy in a Python environment, then run:

```bash
python verify_primary_fit.py --predictions final_project_predictions.npy --indices final_cohort_indices.npz
```

This check uses the report's fixed score threshold (0.875), signal efficiency (0.9173), signal centroid (2039.05 keV), width (2.91 keV), 5 keV bins and 0.05 pseudocount. It fits the selected spectrum and rejected event count, and uses a Laplace approximation to marginalize background yields. It does not reproduce the original calibration procedure, injection tests, MCMC, or sensitivity calculation.

## Reported results

| Quantity | Value |
|---|---:|
| Midterm test ROC AUC | 0.9714 |
| Midterm energy RMSE | 3.313 keV |
| Final score threshold | 0.875 |
| Fixed signal efficiency used in primary fit | 91.73% |
| Signal MAP yield (pre-cut) | 2.02 events |
| 90% Bayesian credible upper limit (pre-cut) | 6.85 events |
| Median background-only sensitivity (reported) | 4.35 events |

These values refer to the report and the saved midterm outputs; the entire original analysis has not been rerun. The independent efficiency re-fit (91.4%) differs slightly from the fixed primary efficiency, as discussed in the report.

## Midterm dependencies

Python, Jupyter, NumPy, SciPy, PyTorch, scikit-learn, LightGBM, Matplotlib and tqdm. Exact versions from the original execution are unavailable and are not claimed here.
