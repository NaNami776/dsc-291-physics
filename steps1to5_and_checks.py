#!/usr/bin/env python3
"""DSC 291 final project, Steps 1-5 and calibration/systematics checks.

Step 1  reconstructed energy spectra of A, B, C and Target (Fig. 1)
Step 2  binned Poisson fit of the 1592 keV DEP in A; threshold scan; cut = highest threshold
        that keeps >= 90% of the fitted DEP area; TPR at that cut
Step 3  FPR at the same cut from the 2103 keV SEP in B
        (errors: bootstrap of the peak windows; cross-check: side-band subtraction)
Step 4  Gaussian signal response at 2039 keV, interpolated from the DEP and SEP fits (Fig. 3 left)
Step 5  whole-sample cut acceptances and post-cut templates (Fig. 3 right)
Checks  2615 keV peak in C, cut-0.80 acceptances, Asimov background-only limit, and the signal
        shape / efficiency / prior variants of the primary pass+N fit (report Table 4, right column)

Peak model: Gaussian + constant, 1 keV bins in a +-22 keV window, Poisson likelihood. After the
cut the Gaussian mean and width are fixed to the pre-cut values; efficiency = ratio of areas.

Outputs (in --out): steps1to5.json, fig1_spectra.png, fig2_calibration.png, signal_pdf.png,
templates.png.

Usage:
  python steps1to5_and_checks.py --pred final_project_predictions.npy --idx final_cohort_indices.npz --out results/steps1to5
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

import step6_fit as S
from sync_inference import observed, setup

PEAKS = {"A": 1592.0, "B": 2103.0, "C": 2615.0}   # DEP, SEP, 208Tl full-energy peak
HALF = 22.0                                       # half-width of the peak-fit window (keV)
Q_BB = 2039.0
MIN_TPR = 0.90
THRESHOLDS = np.round(np.arange(0.05, 0.976, 0.025), 3)
NBOOT = 300
SIDEBAND_NSIGMA = 2.0
COL = {"A": "#1B8A98", "B": "#E08A2E", "C": "#7D6BB0", "Target": "#142C43"}
RED, GREY = "#C0392B", "#555555"


# --------------------------------------------------------------------------- peak fits
def peak_fit(e, mu0, fix=None):
    """Gaussian + constant fit (1 keV bins, mu0 +- HALF). Returns dict(area, const, mu, sigma)."""
    edges = np.arange(mu0 - HALF, mu0 + HALF + 0.5, 1.0)
    n = np.histogram(e, edges)[0].astype(float)

    def lam(p):
        mu, sg = fix if fix is not None else (p[2], p[3])
        return np.maximum(p[0] * np.diff(stats.norm.cdf(edges, mu, sg)) + p[1], 1e-12)

    def nll(p):
        m = lam(p)
        return m.sum() - n @ np.log(m)

    p0 = [max(n.sum() - n[:5].mean() * len(n), 1.0), max(n[:5].mean(), 0.1)]
    bounds = [(0, None), (0, None)]
    if fix is None:
        p0 += [mu0, 2.0]
        bounds += [(mu0 - 5, mu0 + 5), (0.3, 8)]
    r = optimize.minimize(nll, p0, bounds=bounds, method="L-BFGS-B")
    mu, sg = fix if fix is not None else (r.x[2], r.x[3])
    return dict(area=float(r.x[0]), const=float(r.x[1]), mu=float(mu), sigma=float(sg))


def peak_efficiency(score, energy, mu0, thr):
    """Fitted peak area after the cut / before the cut, with mean and width fixed after the cut."""
    f0 = peak_fit(energy, mu0)
    f1 = peak_fit(energy[score >= thr], mu0, fix=(f0["mu"], f0["sigma"]))
    return f1["area"] / f0["area"] if f0["area"] > 0 else np.nan


def bootstrap(samples, thr, rng):
    """Resample the events inside each +-HALF window with replacement; refit NBOOT times."""
    out = {}
    for k, c in PEAKS.items():
        s, e = samples[k]
        m = (e >= c - HALF) & (e < c + HALF)
        s, e = s[m], e[m]
        mus, sgs, effs = [], [], []
        for _ in range(NBOOT):
            i = rng.integers(0, len(e), len(e))
            f0 = peak_fit(e[i], c)
            mus.append(f0["mu"])
            sgs.append(f0["sigma"])
            if k in "AB":
                f1 = peak_fit(e[i][s[i] >= thr], c, fix=(f0["mu"], f0["sigma"]))
                effs.append(f1["area"] / f0["area"])
        out[k] = dict(mu_err=float(np.std(mus, ddof=1)), sigma_err=float(np.std(sgs, ddof=1)),
                      eff_err=float(np.std(effs, ddof=1)) if effs else None)
    return out


def sideband_efficiency(score, energy, fit, thr):
    """Lecture-3 side-band estimate: eps = (Nc - tau*Bc) / (N - tau*B).
    Signal window |E - mu| < 2 sigma; side bands are the rest of the +-HALF window; tau = width ratio."""
    mu, sg = fit["mu"], fit["sigma"]
    w = SIDEBAND_NSIGMA * sg
    x = np.abs(energy - mu)
    sig, side = x < w, (x >= w) & (x < HALF)
    tau = w / (HALF - w)
    cut = score >= thr
    return float((np.sum(sig & cut) - tau * np.sum(side & cut)) / (np.sum(sig) - tau * np.sum(side)))


# --------------------------------------------------------------------------- figures
def fig_spectra(samples, thr, path):
    edges = np.arange(0, 3250 + 5, 5.0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), sharex=True)
    for ax, k in zip(axes.flat, ("A", "B", "C", "Target")):
        s, e = samples[k]
        ax.hist(e, edges, histtype="step", color=COL[k], lw=0.9, label="all events")
        ax.hist(e[s >= thr], edges, histtype="step", color=RED, lw=0.9, label=f"score $\\geq$ {thr}")
        ax.axvline(Q_BB, color=RED, ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{k}  (n = {len(e):,})", loc="left", fontsize=10)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Events / 5 keV")
    for ax in axes[1]:
        ax.set_xlabel("Reconstructed energy (keV)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_calibration(samples, peaks, scan, thr, sig, path):
    fig = plt.figure(figsize=(11, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    for j, (k, c) in enumerate(PEAKS.items()):
        ax = fig.add_subplot(gs[0, j])
        s, e = samples[k]
        edges = np.arange(c - HALF, c + HALF + 0.5, 1.0)
        f = peaks[k]
        ax.hist(e, edges, histtype="step", color=GREY, label="all")
        ax.hist(e[s >= thr], edges, histtype="step", color=RED, label="pass cut")
        xx = np.linspace(c - HALF, c + HALF, 400)
        ax.plot(xx, f["area"] * stats.norm.pdf(xx, f["mu"], f["sigma"]) + f["const"], "--",
                color=COL["Target"], lw=1.2, label="Gauss + const")
        ax.set_title(f"{k}: {c:.0f} keV\n$\\mu$={f['mu']:.2f}, $\\sigma$={f['sigma']:.2f}", fontsize=10)
        ax.set_xlabel("Energy (keV)")
        if j == 0:
            ax.set_ylabel("Events / keV")
        if j == 1:
            ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, :2])
    ax.plot(scan["thr"], scan["tpr"], color=COL["A"], lw=2, label="TPR: 1592 keV peak in A (signal-like)")
    ax.plot(scan["thr"], scan["fpr"], color=COL["B"], lw=2, label="FPR: 2103 keV peak in B (background-like)")
    ax.axvline(thr, color=COL["Target"], ls="--", label=f"cut = {thr}")
    ax.axhline(MIN_TPR, color=GREY, ls=":", lw=1)
    ax.set_xlabel("Score threshold")
    ax.set_ylabel("Fitted peak acceptance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, 2])
    en = [peaks[k]["mu"] for k in PEAKS]
    ax.errorbar(en, [peaks[k]["sigma"] for k in PEAKS], yerr=[peaks[k]["sigma_err"] for k in PEAKS],
                fmt="o", color=COL["Target"], capsize=3, label="fitted $\\sigma$")
    ax.plot([peaks["A"]["mu"], peaks["B"]["mu"]], [peaks["A"]["sigma"], peaks["B"]["sigma"]], color=GREY, lw=1)
    ax.plot(sig["mu"], sig["sigma"], "*", color=RED, ms=14, label=f"2039: {sig['sigma']:.2f}")
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("$\\sigma$ (keV)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_signal_pdf(sig, path):
    xx = np.linspace(2020, 2058, 600)
    y = stats.norm.pdf(xx, sig["mu"], sig["sigma"])
    fig, ax = plt.subplots(figsize=(6.5, 2.75))
    ax.plot(xx, y, color=RED, lw=2)
    ax.fill_between(xx, y, color=RED, alpha=0.15)
    ax.axvline(sig["mu"], color="k", ls=":", lw=1)
    ax.set_title(f"Signal response: mean {sig['mu']:.2f}, sigma {sig['sigma']:.2f} keV")
    ax.set_xlabel("Reconstructed energy (keV)")
    ax.set_ylabel("Density (1/keV)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_templates(t, edges, path):
    w = np.diff(edges)
    fig, ax = plt.subplots(figsize=(8, 2.75))
    for j, k in enumerate("ABC"):
        ax.stairs(t["Ppass"][:, j] / w, edges, color=COL[k], lw=1, label=k)
    ax.set_yscale("log")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Conditional density (1/keV)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- checks using the Step 6 model
def asimov_ul90(pred, idx, cfg):
    """90% UL on the Asimov dataset of the background-only pass+N fit (median-sensitivity cross-check)."""
    t, _, n_p, n_f = setup(pred, idx, cfg)
    th0 = observed(t, n_p, n_f, cfg, "pass+N")["theta_bkg_only"]
    M = S.design(t, "pass+N")
    post = S.Posterior(M, M @ th0, cfg)
    th, _ = post.fit(th0)
    grid, logm, _ = S.s_scan(post, th, npts=241)
    return float(S.summarize_grid(grid, logm)["ul90"])


def systematics(pred, idx, cfg, eps_err, eps_refit, eps_ratio=None):
    """One-at-a-time variants; eps_S is moved by its bootstrap error from the DEP.
    Extra rows: centroid +2 keV (mean test-set offset near 2039 keV in the midterm notebook),
    eps_S equal to the re-fitted DEP acceptance instead of the presentation value, and (if given)
    eps_S scaled by the 2039/1592 keV acceptance ratio measured on the labelled midterm test set
    (classifier_energy_check.py)."""
    mu, sg, eps = cfg["sig_mu"], cfg["sig_sigma"], cfg["eps_s"]
    variants = [("Nominal", {}),
                ("sigma 2.50 keV", dict(sig_sigma=2.50)), ("sigma 3.30 keV", dict(sig_sigma=3.30)),
                ("mu -0.5 keV", dict(sig_mu=mu - 0.5)), ("mu +0.5 keV", dict(sig_mu=mu + 0.5)),
                (f"eps_S {eps - eps_err:.3f}", dict(eps_s=eps - eps_err)),
                (f"eps_S {eps + eps_err:.3f}", dict(eps_s=min(eps + eps_err, 1.0))),
                ("B prior x0.5 width", dict(prior_b=(cfg["prior_b"][0], cfg["prior_b"][1] / 2))),
                ("mu +2.0 keV", dict(sig_mu=mu + 2.0)),
                (f"eps_S DEP re-fit {eps_refit:.4f}", dict(eps_s=eps_refit))]
    if eps_ratio is not None:
        variants.append((f"eps_S x {eps_ratio:.3f} (energy trend) = {eps * eps_ratio:.3f}", dict(eps_s=eps * eps_ratio)))
    rows = []
    for name, over in variants:
        c = dict(cfg, **over)
        t, _, n_p, n_f = setup(pred, idx, c)
        o = observed(t, n_p, n_f, c, "pass+N")
        rows.append(dict(variant=name, map=float(o["map"]), ul90=float(o["ul90"])))
    return rows


def alt_prediction_check(path, idx, cfg, thr):
    """Repeat the cut calibration and the primary fit with predictions from an independent re-run
    of the midterm notebook (same code and seed; the CNN training is not bit-reproducible)."""
    if not path:
        return None
    alt = np.load(path)
    smp = {k: (alt[0, v], alt[1, v]) for k, v in idx.items()}
    tpr = peak_efficiency(*smp["A"], PEAKS["A"], thr)
    out = dict(npass={k: int((s >= thr).sum()) for k, (s, e) in smp.items()}, tpr=float(tpr),
               fpr=float(peak_efficiency(*smp["B"], PEAKS["B"], thr)))
    for name, eps in (("eps_fixed", cfg["eps_s"]), ("eps_refit", tpr)):
        c = dict(cfg, eps_s=float(eps))
        t, _, n_p, n_f = setup(alt, idx, c)
        o = observed(t, n_p, n_f, c, "pass+N")
        out[name] = dict(eps_s=float(eps), map=float(o["map"]), ul90=float(o["ul90"]))
    print("alt predictions:", out)
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--idx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=291)
    ap.add_argument("--energy-check", default=None,
                    help="energy_check.json from classifier_energy_check.py (adds the energy-trend eps_S variant)")
    ap.add_argument("--alt-pred", default=None,
                    help="predictions from an independent re-run of the midterm notebook (CNN retrained)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pred = np.load(args.pred)
    if pred.shape != (2, 35000) or not np.isfinite(pred).all():
        raise ValueError("expected a finite (2, 35000) prediction array")
    with np.load(args.idx) as I:
        idx = {k: I[k] for k in ("A", "B", "C", "Target")}
    allidx = np.concatenate(list(idx.values()))
    if np.unique(allidx).size != allidx.size:
        raise ValueError("cohorts must be disjoint")
    samples = {k: (pred[0, v], pred[1, v]) for k, v in idx.items()}
    sizes = {k: int(v.size) for k, v in idx.items()}
    print("sizes", sizes, "| energy range", float(pred[1].min()), float(pred[1].max()))

    # Step 1
    cfg = dict(S.DEFAULTS)

    # Steps 2-3: peak fits and threshold scan
    peaks = {k: dict(nominal=c, **peak_fit(samples[k][1], c)) for k, c in PEAKS.items()}
    scan = dict(thr=THRESHOLDS.tolist(),
                tpr=[peak_efficiency(*samples["A"], PEAKS["A"], t) for t in THRESHOLDS],
                fpr=[peak_efficiency(*samples["B"], PEAKS["B"], t) for t in THRESHOLDS])
    ok = [t for t, v in zip(THRESHOLDS, scan["tpr"]) if v >= MIN_TPR]
    thr = float(max(ok))
    tpr = peak_efficiency(*samples["A"], PEAKS["A"], thr)
    fpr = peak_efficiency(*samples["B"], PEAKS["B"], thr)
    boot = bootstrap(samples, thr, np.random.default_rng(args.seed))
    for k in PEAKS:
        peaks[k].update(mu_err=boot[k]["mu_err"], sigma_err=boot[k]["sigma_err"])
    fpr_ul90_1evt = float(stats.chi2.ppf(0.90, 4) / 2 / peaks["B"]["area"])   # Poisson UL for 1 observed event
    print(f"cut {thr}: TPR {tpr:.4f} +- {boot['A']['eff_err']:.4f}, FPR {fpr:.5f} +- {boot['B']['eff_err']:.5f}")

    # Step 4: signal response at 2039 keV
    f = (Q_BB - PEAKS["A"]) / (PEAKS["B"] - PEAKS["A"])
    dA, dB = peaks["A"]["mu"] - PEAKS["A"], peaks["B"]["mu"] - PEAKS["B"]
    var = peaks["A"]["sigma"] ** 2 + f * (peaks["B"]["sigma"] ** 2 - peaks["A"]["sigma"] ** 2)
    sig = dict(mu=float(Q_BB + dA + f * (dB - dA)), sigma=float(np.sqrt(var)),
               fwhm=float(2.3548 * np.sqrt(var)), frac=float(f))
    print(f"signal at 2039: mu {sig['mu']:.2f} sigma {sig['sigma']:.3f} FWHM {sig['fwhm']:.2f}")

    # Step 5: acceptances and templates (the fit itself uses step6_fit.py with these settings)
    npass = {k: int((s >= thr).sum()) for k, (s, e) in samples.items()}
    acc = {k: npass[k] / sizes[k] for k in samples}
    acc080 = {k: float((s >= 0.80).mean()) for k, (s, e) in samples.items()}
    edges = S.make_edges(cfg)
    t = S.build_templates({k: samples[k] for k in "ABC"}, cfg, edges)

    fig_spectra(samples, thr, os.path.join(args.out, "fig1_spectra.png"))
    fig_calibration(samples, peaks, scan, thr, sig, os.path.join(args.out, "fig2_calibration.png"))
    fig_signal_pdf(sig, os.path.join(args.out, "signal_pdf.png"))
    fig_templates(t, edges, os.path.join(args.out, "templates.png"))

    # checks
    eps_ratio = None
    if args.energy_check:
        with open(args.energy_check) as fh:
            eps_ratio = json.load(fh)["trend_1000_2600"]["ratio_2039_over_1592"]
    syst = systematics(pred, idx, cfg, boot["A"]["eff_err"], tpr, eps_ratio)
    asimov = asimov_ul90(pred, idx, cfg)
    for r in syst:
        print(f"  {r['variant']:20s} MAP {r['map']:.2f}  UL90 {r['ul90']:.2f}")
    print(f"Asimov background-only UL90 {asimov:.2f}")

    out = dict(sizes=sizes, peaks=peaks, threshold=thr, tpr=tpr, fpr=fpr,
               tpr_err=boot["A"]["eff_err"], fpr_err=boot["B"]["eff_err"],
               tpr_sideband=sideband_efficiency(*samples["A"], peaks["A"], thr),
               fpr_sideband=sideband_efficiency(*samples["B"], peaks["B"], thr),
               fpr_ul90_one_event=fpr_ul90_1evt, scan=scan, signal=sig,
               acceptance=acc, npass=npass, acceptance_cut080=acc080,
               target_pass_cut080=int((samples["Target"][0] >= 0.80).sum()),
               syst=syst, asimov_ul90=asimov, alt_pred=alt_prediction_check(args.alt_pred, idx, cfg, thr),
               notes=dict(signal_efficiency_used_in_fit=cfg["eps_s"],
                          bootstrap=f"{NBOOT} resamples of the events in each +-{HALF:.0f} keV window, seed {args.seed}",
                          sideband=f"signal |E-mu| < {SIDEBAND_NSIGMA:.0f} sigma, side bands rest of +-{HALF:.0f} keV"))
    with open(os.path.join(args.out, "steps1to5.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
