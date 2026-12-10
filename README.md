# DSC 291: Statistical Analysis in Physics — Team Dark Matter

UC San Diego, Fall 2026. Search for a planted neutrinoless double-beta decay (NLDBD) signal at 2039 keV using our midterm predictions for Majorana Demonstrator waveforms.

**Main results** (pre-cut event counts, primary `pass+N` model):

| Quantity | Value |
|---|---|
| Fitted NLDBD yield (MAP) | 2.02 (68% credible interval [1.16, 5.87]) |
| 90% Bayesian credible upper limit | 6.85 |
| 90% upper limit averaged over calibration uncertainties (signal shape, ε_S, resampled A/B/C templates; equal-weight mixture of posteriors) | 7.18 |
| 90% upper limit from the joint posterior with free templates, acceptances and signal response | 7.14 ± 0.02 |
| Frequentist cross-check (fixed templates, asymptotic, one-sided 90% CL profile-likelihood limit); local significance | 5.67; 1.1σ (1.2σ from toys) |
| Experimental sensitivity (median background-only 90% UL) | 4.35, 68% band [3.07, 6.03] |
| θ_A, θ_B, θ_C | 1301 ± 49, 817 ± 91, 912 ± 96 |
| Score cut / TPR (1592 keV DEP) / FPR (2103 keV SEP) | 0.875 / 91.4% ± 4.3% / 0.61% (the fit uses ε_S = 0.9173) |

## Repository layout

| File | Purpose | Report section |
|---|---|---|
| `DSC291_Midterm_Project_completed.ipynb` | Executed midterm notebook: waveform preprocessing, classifier (row 0) and energy regressor (row 1) that produce `final_project_predictions.npy` | §2 |
| `steps1to5_and_checks.py` | Steps 1–5: spectra, calibration-peak fits, threshold scan, TPR/FPR with bootstrap errors and side-band cross-check, signal response at 2039 keV, templates (Figs. 1–3); checks: cut-0.80 acceptances, Asimov limit, signal-shape / efficiency / prior variants (Table 4, right column) | §4, §7 |
| `step6_fit.py` | Step 6: `pass`, `pass+N` and `pass+fail` likelihoods, MAP, Metropolis MCMC, Laplace-grid marginal posterior, profile-likelihood cross-check, goodness of fit, injection–recovery toys | §5 |
| `sync_inference.py` | Steps 7–8: observed 90% UL, sensitivity from 300 background-only toys, binning / pseudocount / cut robustness variants, Fig. 6 | §6, §7 |
| `systematics_marginalized.py` | Posterior and 90% UL of θ_NLDBD averaged over calibration uncertainties: signal shape, signal efficiency and A/B/C templates drawn from their measured uncertainties | §7 |
| `frequentist_crosscheck.py` | Frequentist profile-likelihood cross-check: best fit, 68% interval, 90% CL limit, local significance, background-only expected limits, toy validation | §5–6 |
| `cut_choice_toys.py` | Target-blind split-sample injection toys comparing score cuts and bin widths by bias and RMSE of the fitted yield | §7 |
| `joint_template_posterior.py` | Joint posterior in which the Target data also update the A/B/C template shapes and acceptances (Dirichlet / Beta model, Gibbs sampler), with and without free signal μ, σ, ε_S | §7 |
| `signal_width_check.py` | Signal width at 2039 keV from DEP–SEP and DEP–FEP interpolation, the primary fit with each width, and split-sample toys with mismatched widths | §4, §7 |
| `make_slide_figures.py` | Primary-fit and validation figures (report Figs. 4–5) | §5 |
| `classifier_energy_check.py` | Energy dependence of the score cut on the labelled midterm test set, and comparison of a re-run of the midterm notebook with the team prediction file | §2, §7 |
| `results/steps1to5/` | Output of `steps1to5_and_checks.py` (`steps1to5.json`, Figs. 1–3) | §4, §7 |
| `results/energy_check/` | Output of `classifier_energy_check.py` (`energy_check.json`, acceptance-versus-energy figure) | §7 |
| `results/step6/` | Saved outputs of the Step 6–8 runs used in the report (`results.json`, `summary.md`, `inference_sync.json`, figures) | §5–7 |
| `results/systematics/`, `results/frequentist/`, `results/cut_toys/`, `results/signal_width/`, `results/joint/` | Saved outputs of the five scripts above | — |
| `independent_check/` | Separate, from-scratch re-implementation of the primary fit (`verify_primary_fit.py`) and of Steps 1–8 (`final_analysis.py`) used as a cross-check | — |

## Data

The course arrays are not redistributed here. Obtain them through the course and place them in the repository directory:

- `final_project_predictions.npy` — shape (2, 35000), float32, original waveform order. Row 0 is the classification score and row 1 the reconstructed energy in keV; both come from the best midterm submission in `DSC291_Midterm_Project_completed.ipynb`.
- `final_cohort_indices.npz` — course-provided zero-based `A`, `B`, `C` and `Target` index arrays.

Regenerating the predictions from raw waveforms additionally needs `train_waveform_small.npy`, `train_energy.npy`, `train_label.npy`, `test_waveform_small.npy`, `test_energy.npy`, `test_label.npy` and `final_project_waveform.npy` (see `requirements-midterm.txt`).

## Reproducing the report

```bash
python -m pip install -r requirements.txt
python steps1to5_and_checks.py --pred final_project_predictions.npy --idx final_cohort_indices.npz --out results/steps1to5
python step6_fit.py          --pred final_project_predictions.npy --idx final_cohort_indices.npz --out results/step6
python sync_inference.py     --pred final_project_predictions.npy --idx final_cohort_indices.npz --out results/step6
python make_slide_figures.py --pred final_project_predictions.npy --idx final_cohort_indices.npz \
                             --results results/step6/results.json --out results/step6
python systematics_marginalized.py --pred final_project_predictions.npy --idx final_cohort_indices.npz
python frequentist_crosscheck.py
```

The two classifier checks in §7 (energy dependence of the cut, retrained CNN) also need per-event test-set outputs and an independent re-run of the midterm notebook:

1. Run `DSC291_Midterm_Project_completed.ipynb` from the folder with the midterm arrays, adding one line at the end:
   `np.savez("test_outputs.npz", score=test_score_pred, label=np.load(test_label), true_energy=np.load(test_energy), energy_pred=test_energy_pred)`.
   The notebook also writes its own `final_project_predictions.npy`; rename it (e.g. `rerun_predictions.npy`) so it does not replace the team file. On macOS, import `lightgbm` before `torch`, otherwise the two OpenMP runtimes crash the tree fit.
2. Then:

```bash
python classifier_energy_check.py --test test_outputs.npz --out results/energy_check \
       --pred final_project_predictions.npy --rerun-pred rerun_predictions.npy --idx final_cohort_indices.npz
python steps1to5_and_checks.py --pred final_project_predictions.npy --idx final_cohort_indices.npz --out results/steps1to5 \
       --energy-check results/energy_check/energy_check.json --alt-pred rerun_predictions.npy
```

The re-run reproduces the energies exactly and the test ROC AUC (0.9715 vs 0.9714); the CNN training is not bit-reproducible, so 98.9% of the 35,000 events fall on the same side of the 0.875 cut (pass counts A/B/C/Target 6662/727/1048/968 instead of 6711/741/1051/972). The report uses the team file.

**Sanity check:** the first line printed by `step6_fit.py` must show pass counts A/B/C = 6711 / 741 / 1051 and Target pass/fail = 972 / 2054. Other counts mean a different prediction file.

Defaults match the report: cut 0.875, 5 keV bins over 0–3250 keV, pseudocount 0.05, signal μ = 2039.05 keV, σ = 2.91 keV, ε_S = 0.9173, priors θ_A ~ N(1350, 100²), θ_B ~ N(770, 270²), flat non-negative θ_C and θ_NLDBD. Random seed 291. `step6_fit.py` and `sync_inference.py` each take a few minutes on a laptop (parallel toys via `--workers`).

### Where each reported number comes from

| Report quantity | Output |
|---|---|
| Calibration-peak fits (Table 1), threshold scan, TPR / FPR and their errors, side-band values, signal μ and σ | `results/steps1to5/steps1to5.json` |
| Acceptances (Table 2), cut-0.80 acceptances, Asimov limit 4.29 | `steps1to5.json → acceptance, acceptance_cut080, asimov_ul90` |
| Fitted yields, MCMC s.d., 68% interval, UL90 for all three likelihoods (Table 3) | `results/step6/summary.md`, `results.json → fits` |
| Expected counts after cut / rejected / in 2030–2045 keV | `results.json → diagnostics` |
| Deviance, GOF p-values, rejected-count pull, prior pulls | `summary.md` (Consistency and goodness of fit) |
| Injection–recovery bias, RMSE, coverage | `summary.md` (Injection–recovery) |
| Sensitivity 4.35 [3.07, 6.03], fraction of toys below observed UL | `inference_sync.json → models.pass+N.sensitivity` |
| Robustness: bins, pseudocount, cut 0.80 / 0.90 | `inference_sync.json → models.pass+N.robustness` |
| Robustness: σ, μ, ε_S, prior on B, ε_S × 0.910 energy trend | `steps1to5.json → syst` |
| Calibration-averaged UL90 7.18 and its breakdown | `results/systematics/systematics_marginalized.json` |
| Frequentist limit 5.67, 68% interval, significance, expected limits | `results/frequentist/frequentist_results.json` |
| Joint-posterior UL90 7.03 (free templates) and 7.14 (all free) | `results/joint/joint_template_posterior.json` |
| Split-sample toy comparison of cuts and bin widths | `results/cut_toys/cut_choice_toys.json` |
| Signal width 2.07 keV (DEP–FEP), its fit (MAP 1.65, UL90 6.20) and the width-mismatch toys | `results/signal_width/signal_width.json` |
| Retrained-CNN row of Table 4 (ε_S 91.1%, MAP 2.10, UL90 6.95) | `steps1to5.json → alt_pred.eps_refit` |
| Acceptance versus energy on the labelled test set (slope −0.93 ± 0.24 per MeV, ratio 0.910 ± 0.023, ±50 keV windows 53/59 and 29/33) | `results/energy_check/energy_check.json` |

**Signal efficiency.** The re-fitted DEP acceptance at the 0.875 cut is 0.9144 (`steps1to5.json → tpr`). The fit uses the fixed value ε_S = 0.9173 from the presentation, as stated in the report; the difference is well inside the 4.3% bootstrap error and moves θ_NLDBD by 0.006 events (MAP 2.030 instead of 2.024).

**Bootstrap errors** come from 300 resamples of the events in each ±22 keV peak window (seed 291) and vary in the second significant digit with the random draws.

### Independent cross-check

`independent_check/` re-implements the analysis from the report's description without reusing the code above. It reproduces the primary fit (θ = 1301.06 / 817.14 / 911.62 / 2.024, UL90 = 6.849, deviance 605.36). Its own toy-based numbers (e.g. sensitivity median 4.29) differ slightly from the main scripts because it uses different random draws and fewer toy variants; the reported values are those from the main scripts above.

### Calibration-averaged limit and frequentist cross-check

Both scripts first reproduce the primary best fit (θ_NLDBD = 2.024); `systematics_marginalized.py` also reproduces the primary Bayesian UL90 of 6.849.

**Calibration-averaged limit.** The primary fit holds the signal shape, the signal efficiency and the A/B/C templates fixed, and Table 4 varies them one at a time. Here they are drawn from their measured uncertainties, the `pass+N` posterior of θ_NLDBD is recomputed for each draw, and the normalised posteriors are averaged with equal weights (150 draws per row). This is a mixture of conditional posteriors over a fixed calibration distribution: the Target data are not allowed to update the calibration, so it is not a joint posterior of yields and calibration parameters.

- Signal shape: centroid offset and variance of the 1592 and 2103 keV peaks, drawn independently from their fit errors and interpolated linearly to 2039 keV.
- Signal efficiency: N(0.9144, 0.0432) truncated to (0, 1], centred on the DEP re-fit rather than the fixed 0.9173 of the primary fit. Moving the fixed value to 0.9144 alone gives 6.87, so most of this row is the shift of the centre.
- Templates: bootstrap resampling of the A, B and C cohorts (shapes and cut acceptances).

| Varied | 90% UL of the mixture | MAP over draws (mean ± s.d.) |
|---|---|---|
| Nothing (primary) | 6.85 | — |
| Signal shape (μ, σ) | 6.83 | 2.00 ± 0.20 |
| Signal efficiency | 6.88 | 2.03 ± 0.09 |
| A/B/C templates and acceptances | 7.15 | 2.28 ± 0.59 |
| All together | 7.18 | 2.20 ± 0.72 |

Of the three inputs varied here, the finite size of the calibration samples gives the largest draw-to-draw spread of the fitted yield (about ±0.6 events, against a posterior width of about 2.4 events) and raises the limit by about 5%. The higher mean MAP in the template rows should be read as part of that spread and not as evidence for a larger signal: refitting with resampled, sparse templates is a non-linear operation and shifts the average fit. The ranking applies only to these three inputs; the energy-trend variant of the efficiency in Table 4 (ε_S × 0.910) gives a larger limit, 7.52. The Monte Carlo error of the mixture limit is about 0.06 for the last row and smaller for the first two, so the difference between 7.15 and 7.18 is not significant.

The saved file was produced one row at a time, `--group "<row>" --out <separate file>` for each of `signal shape`, `signal efficiency`, `templates` and `all`, and the four outputs were merged; each row uses the seed `[291, shape, efficiency, templates]` with 0/1 flags. Without `--group` the script runs all four rows in sequence (about two hours, 11 s per draw) and writes the same numbers.

**Frequentist cross-check.** Profile likelihood ratio for the same binned `pass+N` model with fixed templates, with the priors on θ_A and θ_B treated as auxiliary measurements (seed 2912039; 4000 toys per hypothesis, the first 2000 background-only toys also give the expected limit).

| Quantity | Value |
|---|---|
| Best fit θ_NLDBD, 68% profile interval | 2.02, [0.19, 4.72] |
| One-sided 90% CL upper limit (asymptotic) | 5.67 |
| Toy tail probability at that limit (nominal 0.10) | 0.109 ± 0.005 |
| Local significance of θ_NLDBD > 0 | Z = 1.13 asymptotic, 1.23 from toys (p = 0.109) |
| Background-only expected 90% CL limit | 2.18, 68% band [0.58, 4.48] |

The limit is a one-sided p_μ = 0.10 inversion without the CLs correction. It is not directly comparable with the Bayesian numbers: the Bayesian limit is a posterior quantile under a flat non-negative prior, and the two sets of toys are generated differently (the frequentist toys redraw the auxiliary A and B measurements, the Bayesian sensitivity toys keep the priors fixed). The expected limit of 2.18 should therefore not be read against the Bayesian sensitivity of 4.35. The profile limit agrees with the `90% UL (profile)` column of `results/step6/summary.md` (5.665 against 5.665 from the Step 6 grid).

The saved `summary.md` reports goodness-of-fit p-values to three decimals (1/300 toys with fixed templates, 164/300 when the templates are resampled) and the 2030–2045 keV expectation for the primary `pass+N` fit.

### Joint posterior with free templates

`joint_template_posterior.py` is the joint counterpart of the calibration-averaged limit: the Target data are allowed to update the calibration. Each background template is a 650-bin shape with a Dirichlet(0.05) prior and the calibration histogram as multinomial data; each acceptance has a Beta(½, ½) prior and the calibration pass/fail counts as binomial data. A data-augmentation Gibbs sampler allocates the Target events to the four components and updates yields, shapes and acceptances in turn (4 chains, 2,000 warm-up and 24,000 kept sweeps each, seed 291, about 6 minutes).

| Configuration | Marginal mode of θ_NLDBD | 68% interval | 90% UL (± MC error) |
|---|---|---|---|
| Templates and acceptances fixed (check of the primary fit) | 2.01 | [1.16, 5.86] | 6.83 ± 0.01 |
| A/B/C templates and acceptances free | 2.15 | [1.23, 6.04] | 7.03 ± 0.01 |
| Signal μ, σ and ε_S free as well | 2.17 | [1.25, 6.14] | 7.14 ± 0.02 |

The fixed configuration reproduces the primary result (joint MAP 2.024; limit 6.83 against the Laplace-grid 6.85 and the Metropolis 6.86). The largest rank-normalised split R-hat over all monitored parameters is 1.002. The fully free limit of 7.14 agrees with the calibration-averaged 7.18 within the Monte Carlo error of the latter, so two different treatments of the calibration uncertainty give a limit of 7.1–7.2. The signal priors in the last row are independent Gaussians, μ = 2039.05 ± 0.33 keV and σ = 2.91 ± 0.31 keV, and ε_S = 0.9144 ± 0.0432 truncated to (0, 1].

### Split-sample toys for the cut and binning

`cut_choice_toys.py` asks whether another score cut or bin width would recover an injected signal better, without reading the Target sample. Each toy splits A, B and C in half: one half builds the templates, acceptances and signal score response; the other half supplies a pseudo-Target with exactly N signal-like events (energies from the 2039 keV Gaussian, scores from the held-out 1592 keV peak). All variants fit the same pseudo-Target. 240 toys (seeds 1–4, 60 each):

```bash
python cut_choice_toys.py 60 2.91 1 final_project_predictions.npy final_cohort_indices.npz   # repeat for seeds 2, 3, 4
```

RMSE of the fitted θ_NLDBD (bias in parentheses):

| Variant | N = 0 | N = 2 | N = 5 | N = 10 | N = 20 |
|---|---|---|---|---|---|
| Primary: cut 0.875, 5 keV | 1.81 (+0.96) | 2.14 (+0.40) | 2.35 (+0.32) | 2.79 (+0.18) | 3.16 (−0.36) |
| 2 keV bins | 2.16 (+1.41) | 2.30 (+0.87) | 2.43 (+0.77) | 2.71 (+0.56) | 3.12 (+0.00) |
| 3 keV bins | 2.08 (+1.24) | 2.31 (+0.74) | 2.52 (+0.64) | 2.78 (+0.46) | 3.22 (−0.09) |
| Cut 0.50 | 1.72 (+0.94) | 2.03 (+0.45) | 2.18 (+0.39) | 2.37 (+0.31) | 2.54 (+0.25) |
| Cut 0.70 | 1.73 (+0.95) | 2.03 (+0.45) | 2.19 (+0.36) | 2.44 (+0.29) | 2.59 (+0.15) |
| Cut 0.80 | 1.74 (+0.93) | 2.07 (+0.40) | 2.25 (+0.38) | 2.59 (+0.27) | 2.88 (+0.07) |
| Cut 0.90 | 1.93 (+1.03) | 2.20 (+0.48) | 2.58 (+0.36) | 3.06 (+0.27) | 3.90 (−0.39) |
| Two score bins (0.50–0.875, ≥ 0.875) | 1.92 (+1.16) | 2.11 (+0.70) | 2.28 (+0.53) | 2.48 (+0.38) | 2.65 (+0.19) |

Finer bins do not help with templates of this size, and a tighter cut is worse. A looser cut (0.50–0.80) gives a 5% lower RMSE at N = 2 and about 15% lower at N = 10; the paired differences from the primary are 2–4 standard errors. The toys are harder than the real fit because the templates use half of each sample, and they assume the signal has the score response of the 1592 keV peak, which the energy-trend check in §7 does not guarantee at 2039 keV. The primary analysis keeps the 0.875 cut, which was fixed by the ≥ 90% DEP-efficiency rule before the fit; the result at cut 0.80 is listed with the robustness variants (`inference_sync.json`).

### Signal width

The primary width, σ = 2.91 keV, interpolates the variance between the 1592 keV DEP and the 2103 keV SEP. The SEP (σ = 3.06 keV) is wider than the higher-energy 2615 keV peak (σ = 2.64 keV). Part of this is the Doppler broadening of the escaping annihilation photon, which cancels in the DEP and is absent for a 0νββ event, so the SEP may overstate the width at 2039 keV. Interpolating between the DEP and the 2615 keV peak instead gives σ = 2.07 keV.

```bash
python signal_width_check.py --pred final_project_predictions.npy --idx final_cohort_indices.npz
python signal_width_check.py --pred final_project_predictions.npy --idx final_cohort_indices.npz --toys 60 --true-sigma 2.0 --seed 1   # seeds 1-3, true widths 2.0 and 2.91
```

| Width at 2039 keV | MAP θ_NLDBD | 90% UL |
|---|---|---|
| 2.91 keV (DEP–SEP, primary) | 2.02 | 6.85 |
| 2.07 keV (DEP–FEP) | 1.65 | 6.20 |
| 1.88 keV (DEP and post-cut 2615 keV peak) | 1.56 | 6.06 |

Split-sample toys (180 per cell, built from A, B and C only) with a true width of 2.0 keV: for 2, 5 and 10 injected events the 2.07 keV model has RMSE 1.69, 1.88 and 2.23 against 2.01, 2.21 and 2.57 for the 2.91 keV model (paired differences 4.6–5.2 standard errors), and a bias closer to zero (+0.25, +0.15, +0.11 against +0.60, +0.63, +0.78; the toys have an upward bias of their own because the templates use half of each sample). With a true width of 2.91 keV the narrower model underestimates the yield by a similar amount for 5 or more events. The Target data cannot choose between the widths: with a flat prior on σ between 1.88 and 2.91 keV the posterior weight of σ changes only from 0.096 at the narrow end to 0.126 at the wide end (nine grid points), the fitted yield moves smoothly from 1.56 to 2.02, and the width-marginalised result is a mode of 1.80 with a 90% limit of 6.48. The primary analysis keeps the presentation value of 2.91 keV; 2.07 keV is listed as a variant.

## Contributors

Team Dark Matter — Zhen Wang, Zi Wang, Jason Wang, Nanami Huang.
