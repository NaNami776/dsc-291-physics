# DSC 291: Statistical Analysis in Physics — Team Dark Matter

UC San Diego, Fall 2026. Search for a planted neutrinoless double-beta decay signal near 2039 keV using Majorana Demonstrator waveform predictions.

## Files

- `DSC291_Midterm_Project_completed.ipynb`: executed original midterm notebook, including waveform preprocessing, classification, energy reconstruction, saved evaluation outputs and predictions.
- `final_analysis.py`: independent reconstruction of the eight final-project analysis steps, with calibration, likelihood fits, posterior integration, MCMC, parametric injection tests, sensitivity and robustness checks.
- `verify_primary_fit.py`: shorter independent check of the primary fixed-calibration fit.
- `requirements.txt`: pinned dependencies used in the independent final-analysis run.
- `requirements-midterm.txt`: additional packages required for the midterm notebook; original training environment was not captured.

The reconstructed final-analysis code is not the original set of scripts used for the presentation and report.

## Data

Obtain the original course files through the authorized course distribution. Course arrays are not redistributed in this public repository. Keep the following in the repository working directory:

- `final_project_predictions.npy`: group midterm output, shape (2, 35000); row 0 is the classification score and row 1 is reconstructed energy in keV. Preserve the original event order.
- `final_cohort_indices.npz`: course-provided A, B, C and Target arrays.

To regenerate the predictions, the midterm notebook additionally requires `train_waveform_small.npy`, `train_energy.npy`, `train_label.npy`, `test_waveform_small.npy`, `test_energy.npy`, `test_label.npy`, and `final_project_waveform.npy`. The saved original notebook results were checked, but model training was not rerun.

## Run

Python 3.13.5 was used for the independent final-analysis run.

```bash
python -m pip install -r requirements.txt
python verify_primary_fit.py --predictions final_project_predictions.npy --indices final_cohort_indices.npz
python final_analysis.py --predictions final_project_predictions.npy --indices final_cohort_indices.npz --out reproduction_results
```

The full run defaults to 300 background-only toys, 150 parametric injection toys per signal setting, and 150,000 MCMC steps. It writes results.json and five plots to the output directory. Random seeds are 291 for background-only toys and MCMC, and 292 for injection toys.

For the midterm notebook, install the additional dependencies with `python -m pip install -r requirements-midterm.txt` and run the notebook with the authorized input data. The original notebook records Python 3.13.9; its exact training package versions are unknown.

## Results and reproduction

| Quantity | Original report | Independent run |
|---|---:|---:|
| Midterm ROC AUC (saved output) | 0.9714 | Not retrained |
| Midterm energy RMSE (saved output, keV) | 3.313 | Not retrained |
| Score cut | 0.875 | 0.875 |
| DEP efficiency from independent re-fit | 91.4% | 91.44% |
| Fixed signal efficiency used in primary model | 91.73% | 91.73% |
| SEP acceptance | 0.61% | 0.608% |
| A pre-cut MAP | 1301 | 1301.06 |
| B pre-cut MAP | 817 | 817.14 |
| C pre-cut MAP | 912 | 911.62 |
| Signal pre-cut MAP | 2.02 | 2.024 |
| 90% credible upper limit (grid) | 6.85 | 6.849 |
| Median background-only sensitivity | 4.35 | 4.290 |
| Sensitivity central 68% band | [3.07, 6.03] | [3.06, 5.92] |
| Asimov limit | 4.29 | 4.294 |
| MCMC 90% upper limit | 6.86 | 6.826 |
| Poisson deviance | 605 | 605.36 |

The primary model uses the report's fixed inputs: threshold 0.875, signal acceptance 0.9173, centroid 2039.05 keV, width 2.91 keV, 5 keV bins, pseudocount 0.05 and Gaussian A/B calibration constraints. It includes the rejected-event count. The independent peak fit is not the source of the fixed primary acceptance. No discovery is claimed.

### Limitations

The original final-analysis scripts were unavailable. The independent run reproduces the core fit and limit, but random simulation results differ. Original peak-bootstrap errors, split-template injection experiments and template-resampling goodness-of-fit p-value were not reproduced. The independent parametric injection experiment draws Poisson counts at a specified signal mean, not an exact fixed injected count; its coverage and biases should not be substituted for the original toy results without qualification. The report's original simulation claims require original code or saved evidence, or revision to match the independently verified analysis. The reported significance uses an asymptotic approximation. MCMC chain length and acceptance do not establish convergence. The full midterm-to-final workflow has not been rerun from raw waveforms.

## Contributors

Team Dark Matter — Zhen Wang, Zi Wang, Jason Wang, Nanami Huang.
