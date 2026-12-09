"""Energy dependence of the score cut, tested on the labelled midterm test set.

The final analysis takes the signal acceptance from the 1592 keV DEP and applies it at 2039 keV.
The tree part of the classifier also receives the pulse amplitude, so the acceptance could depend
on energy. This script checks that transfer directly on the 10,000 labelled midterm test events,
whose true energies cover 0-3460 keV:

  1. acceptance of label-1 (signal-like) and label-0 events at the cut 0.875 in energy bins;
  2. the same in +-20 keV windows around 1592 keV and around 2039 keV;
  3. a logistic fit of the label-1 acceptance versus true energy over 1000-2600 keV, giving the
     acceptance ratio eps(2039) / eps(1592) with its error.

Input: an .npz written by running the midterm notebook with one extra line after the test-set
evaluation (see README), holding the per-event test score, label and true energy:
    np.savez("test_outputs.npz", score=test_score_pred, label=np.load(test_label),
             true_energy=np.load(test_energy), energy_pred=test_energy_pred)
The course data themselves are not redistributed.

Usage:
    python classifier_energy_check.py --test test_outputs.npz --out results/energy_check
    [--pred final_project_predictions.npy --rerun-pred rerun_predictions.npy]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta, chi2

CUT = 0.875
NAVY, RED, TEAL = "#1F3A5F", "#C0392B", "#16838F"


def cp_interval(k, n, cl=0.6827):
    """Clopper-Pearson interval for k successes in n trials."""
    a = (1 - cl) / 2
    lo = beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def acc(mask, passed):
    n, k = int(mask.sum()), int((mask & passed).sum())
    lo, hi = cp_interval(k, n) if n else (np.nan, np.nan)
    return dict(n=n, k=k, eff=k / n if n else np.nan, lo=lo, hi=hi)


def logistic_fit(E, y, e0=1592.0, scale=1000.0):
    """Unbinned logistic fit  P(pass) = 1 / (1 + exp(-(a + b (E - e0) / scale))).  Returns (a, b), cov."""
    x = (E - e0) / scale

    def nll(p):
        z = p[0] + p[1] * x
        return np.sum(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y))

    r = minimize(nll, [2.0, 0.0], method="BFGS")
    z = r.x[0] + r.x[1] * x
    w = 1 / (1 + np.exp(-z))
    w = w * (1 - w)
    H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
    # likelihood-ratio test of a flat acceptance (b = 0)
    r0 = minimize(lambda p: nll([p[0], 0.0]), [2.0], method="BFGS")
    q = 2 * (r0.fun - r.fun)
    return r.x, np.linalg.inv(H), float(q), float(chi2.sf(q, 1))


def ratio_with_error(p, cov, e_num, e_den, e0=1592.0, scale=1000.0, ntoy=20000, seed=291):
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(p, cov, ntoy)

    def eff(q, E):
        return 1 / (1 + np.exp(-(q[..., 0] + q[..., 1] * (E - e0) / scale)))

    r = eff(draws, e_num) / eff(draws, e_den)
    return float(eff(p, e_num) / eff(p, e_den)), float(r.std()), float(eff(p, e_den)), float(eff(p, e_num))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="results/energy_check")
    ap.add_argument("--pred", default=None, help="team final_project_predictions.npy (optional comparison)")
    ap.add_argument("--rerun-pred", default=None, help="predictions written by the re-run notebook")
    ap.add_argument("--idx", default=None, help="final_cohort_indices.npz for the per-sample comparison")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = np.load(a.test)
    s, lab, E = d["score"], d["label"].astype(bool), d["true_energy"]
    passed = s >= CUT
    res = dict(cut=CUT, n_test=int(len(s)), n_signal=int(lab.sum()))

    # 1. energy bins
    edges = [0, 500, 1000, 1400, 1700, 2000, 2300, 2600, 3500]
    res["bins"] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (E >= lo) & (E < hi)
        res["bins"].append(dict(lo=lo, hi=hi, signal=acc(m & lab, passed), background=acc(m & ~lab, passed)))

    # 2. windows at the DEP and at Q_bb (true energy)
    res["windows"] = {}
    for name, c in (("DEP_1592", 1592.5), ("Qbb_2039", 2039.06), ("SEP_2103", 2103.5)):
        for hw in (10, 20, 50):
            m = np.abs(E - c) < hw
            res["windows"][f"{name}_pm{hw}"] = dict(signal=acc(m & lab, passed), background=acc(m & ~lab, passed))

    # 3. logistic trend of the signal acceptance over 1000-2600 keV
    m = lab & (E >= 1000) & (E < 2600)
    p, cov, q, pval = logistic_fit(E[m], passed[m].astype(float))
    r, r_err, e1592, e2039 = ratio_with_error(p, cov, 2039.06, 1592.5)
    res["trend_1000_2600"] = dict(n=int(m.sum()), a=float(p[0]), b_per_MeV=float(p[1]),
                                  b_err=float(np.sqrt(cov[1, 1])), q_flat=q, p_flat=pval,
                                  eff_1592=e1592, eff_2039=e2039, ratio_2039_over_1592=r, ratio_err=r_err)
    # ratio of the window acceptances (independent of the logistic shape)
    w1, w2 = res["windows"]["DEP_1592_pm50"]["signal"], res["windows"]["Qbb_2039_pm50"]["signal"]
    rw = w2["eff"] / w1["eff"]
    rw_err = rw * np.sqrt((1 - w1["eff"]) / max(w1["k"], 1) + (1 - w2["eff"]) / max(w2["k"], 1))
    res["window_ratio_pm50"] = dict(ratio=rw, err=float(rw_err))

    # optional: does the re-run reproduce the team prediction file?
    if a.pred and a.rerun_pred:
        P, Q = np.load(a.pred), np.load(a.rerun_pred)
        cmp_ = dict(score_corr=float(np.corrcoef(P[0], Q[0])[0, 1]),
                    score_max_abs_diff=float(np.abs(P[0] - Q[0]).max()),
                    energy_max_abs_diff=float(np.abs(P[1] - Q[1]).max()),
                    cut_agreement=float(((P[0] >= CUT) == (Q[0] >= CUT)).mean()))
        if a.idx:
            I = np.load(a.idx)
            cmp_["npass_team"] = {k: int((P[0][I[k]] >= CUT).sum()) for k in I.files}
            cmp_["npass_rerun"] = {k: int((Q[0][I[k]] >= CUT).sum()) for k in I.files}
        res["rerun_vs_team"] = cmp_

    json.dump(res, open(os.path.join(a.out, "energy_check.json"), "w"), indent=1)

    # figure: acceptance versus true energy
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for key, col, lab_ in (("signal", TEAL, "label 1 (signal-like)"), ("background", RED, "label 0")):
        c = np.array([0.5 * (b["lo"] + b["hi"]) for b in res["bins"]])
        eff = np.array([b[key]["eff"] for b in res["bins"]])
        lo = np.array([b[key]["lo"] for b in res["bins"]])
        hi = np.array([b[key]["hi"] for b in res["bins"]])
        xerr = np.array([0.5 * (b["hi"] - b["lo"]) for b in res["bins"]])
        ax.errorbar(c, eff, yerr=[eff - lo, hi - eff], xerr=xerr, fmt="o", ms=4, color=col, label=lab_)
    xx = np.linspace(1000, 2600, 200)
    ax.plot(xx, 1 / (1 + np.exp(-(p[0] + p[1] * (xx - 1592) / 1000))), color=NAVY, lw=1.5,
            label="logistic fit (label 1, 1.0-2.6 MeV)")
    for x0 in (1592.5, 2039.06):
        ax.axvline(x0, color="k", ls=":", lw=0.8)
    ax.set(xlabel="True energy (keV)", ylabel=f"Fraction with score $\\geq$ {CUT}", ylim=(0, 1.02), xlim=(0, 3500))
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.01, 0.1))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "energy_check.png"), dpi=200)

    t = res["trend_1000_2600"]
    print(f"signal acceptance at cut {CUT}: 1592 +-50 keV {w1['eff']:.3f} ({w1['k']}/{w1['n']}), "
          f"2039 +-50 keV {w2['eff']:.3f} ({w2['k']}/{w2['n']}), ratio {rw:.3f} +- {rw_err:.3f}")
    print(f"logistic trend 1.0-2.6 MeV: slope {t['b_per_MeV']:+.3f} +- {t['b_err']:.3f} per MeV (p_flat = {t['p_flat']:.2f}); "
          f"eps(2039)/eps(1592) = {t['ratio_2039_over_1592']:.3f} +- {t['ratio_err']:.3f}")
    if "rerun_vs_team" in res:
        print("re-run vs team file:", res["rerun_vs_team"])


if __name__ == "__main__":
    main()
