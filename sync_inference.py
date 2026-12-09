#!/usr/bin/env python3
"""Steps 7–8 numbers for slides 12–15, recomputed for a given Step 6 likelihood.

For each model ('pass' reproduces the original slides; 'pass+N' is the new primary):
  * observed posterior summary of theta_S (MAP, mean, 90% UL);
  * sensitivity: background-only Poisson pseudo-experiments (seed 291) generated from the
    model's own background-only fit, refitted with the same model; median and central 68%
    of the toy 90% upper limits;
  * robustness variants: bin width, pseudocount, score cut (signal efficiency at each cut
    re-estimated from the 1592 keV peak in A, as in Step 2).
Also writes the slide-12 and slide-13 figures for the chosen --figure-model.

Usage:
  python sync_inference.py --pred final_project_predictions.npy --idx ../final_cohort_indices.npz --out results_team
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import optimize, stats

import step6_fit as S

PEAK_A = 1592.0
WIN = 22.0


# ------------------------------------------------------------ Step-2-style signal efficiency
def peak_area(e, mu0=PEAK_A, win=WIN, fix=None):
    """Binned Poisson fit (1 keV) of Gaussian + constant in mu0 ± win; returns (area, mu, sigma)."""
    edges = np.arange(mu0 - win, mu0 + win + 0.5, 1.0)
    n = np.histogram(e, edges)[0].astype(float)
    c = 0.5 * (edges[1:] + edges[:-1])

    def model(p):
        a, b = p[0], p[1]
        mu, sg = (fix if fix is not None else (p[2], p[3]))
        g = np.diff(stats.norm.cdf(edges, mu, sg))
        return a * g + b

    def nll(p):
        lam = np.maximum(model(p), 1e-12)
        return lam.sum() - n @ np.log(lam)

    p0 = [max(n.sum() - n[:5].mean() * len(n), 1.0), max(n[:5].mean(), 0.1)]
    bnds = [(0, None), (0, None)]
    if fix is None:
        p0 += [mu0, 2.0]
        bnds += [(mu0 - 5, mu0 + 5), (0.3, 8)]
    r = optimize.minimize(nll, p0, bounds=bnds, method="L-BFGS-B")
    mu, sg = (fix if fix is not None else (r.x[2], r.x[3]))
    return r.x[0], mu, sg


def tpr_at(score_a, energy_a, thr):
    area0, mu, sg = peak_area(energy_a)
    area1, _, _ = peak_area(energy_a[score_a >= thr], fix=(mu, sg))
    return area1 / area0


# ------------------------------------------------------------ helpers
def setup(pred, idx, cfg):
    samples = {k: (pred[0, idx[k]], pred[1, idx[k]]) for k in "ABC"}
    edges = S.make_edges(cfg)
    t = S.build_templates(samples, cfg, edges)
    s_t, e_t = pred[0, idx["Target"]], pred[1, idx["Target"]]
    m = s_t >= cfg["threshold"]
    return t, edges, S.hist(e_t[m], edges), S.hist(e_t[~m], edges)


def observed(t, n_p, n_f, cfg, kind):
    post = S.Posterior(S.design(t, kind), S.observe(n_p, n_f, kind), cfg)
    th, _ = post.fit(S.start_point(cfg))
    grid, logm, _ = S.s_scan(post, th, npts=241)
    sm = S.summarize_grid(grid, logm)
    th0, _ = post.fit(th, fix_s=0.0)
    return dict(theta=th, theta_bkg_only=th0, grid=grid, density=sm["density"],
                map=float(th[3]), mean=sm["mean"], median=sm["median"], ul90=sm["ul90"])


_G = {}


def _init(t, cfg, kind, theta0):
    _G.update(t=t, cfg=cfg, kind=kind, theta0=theta0)


def _toy_ul(seed):
    t, cfg, kind, th0 = _G["t"], _G["cfg"], _G["kind"], _G["theta0"]
    rng = np.random.default_rng(seed)
    lam_p = (t["Ppass"] * t["eps"]) @ th0
    lam_f = (t["Pfail"] * (1 - t["eps"])) @ th0
    n_p, n_f = rng.poisson(lam_p), rng.poisson(lam_f)
    post = S.Posterior(S.design(t, kind), S.observe(n_p, n_f, kind), cfg)
    th, _ = post.fit(th0)
    grid, logm, _ = S.s_scan(post, th, npts=161)
    return S.summarize_grid(grid, logm)["ul90"]


def sensitivity(t, cfg, kind, theta0, ntoy, seed, workers):
    seeds = np.random.SeedSequence(seed).generate_state(ntoy)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(t, cfg, kind, theta0)) as ex:
        uls = np.array(list(ex.map(_toy_ul, [int(s) for s in seeds], chunksize=8)))
    return uls


# ------------------------------------------------------------ figures (slide style)
TEAL, RED, NAVY = "#1B7F8C", "#C0392B", "#142C43"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6ECF0"})
    return plt


def fig_posterior(obs, path):
    plt = _style()
    fig, ax = plt.subplots(figsize=(9.387, 3.96), dpi=150)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.18)
    g, d = np.r_[obs["grid"], 30.0], np.r_[obs["density"], 0.0]  # posterior beyond the grid is ~0
    ax.plot(g, d, color=TEAL, lw=2)
    m = g <= obs["ul90"]
    ax.fill_between(g[m], d[m], color=TEAL, alpha=0.22, lw=0)
    ax.axvline(obs["ul90"], color=RED, ls="--", lw=1.5, label=f"90% upper limit = {obs['ul90']:.2f}")
    ax.axvline(obs["map"], color=NAVY, ls=":", lw=1.3, label=f"posterior mode = {obs['map']:.2f}")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, None)
    ax.set_xlabel("Pre-cut NLDBD yield (events)")
    ax.set_ylabel("Posterior density")
    ax.legend(loc="upper right", fontsize=12)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_sensitivity(uls, obs_ul, path):
    plt = _style()
    fig, ax = plt.subplots(figsize=(9.387, 3.96), dpi=150)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.18)
    ax.hist(uls, bins=np.arange(2.0, max(uls.max(), obs_ul) + 0.6, 0.4), color=TEAL, alpha=0.85)
    med = np.median(uls)
    ax.axvline(med, color=NAVY, ls="--", lw=1.5, label=f"Median = {med:.2f}")
    ax.axvline(obs_ul, color=RED, lw=2, label=f"Observed = {obs_ul:.2f}")
    ax.set_xlabel("90% upper limit (pre-cut events)")
    ax.set_ylabel("Pseudo-experiments")
    ax.legend(loc="upper right", fontsize=12)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--idx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ntoy", type=int, default=300)
    ap.add_argument("--seed", type=int, default=291)
    ap.add_argument("--figure-model", default="pass+N")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    pred = np.load(args.pred)
    with np.load(args.idx) as I:
        idx = {k: I[k] for k in ("A", "B", "C", "Target")}
    sA, eA = pred[0, idx["A"]], pred[1, idx["A"]]
    base = dict(S.DEFAULTS)

    tpr = {thr: tpr_at(sA, eA, thr) for thr in (0.80, 0.875, 0.90)}
    print("signal efficiency from the 1592 keV peak:", {k: round(v, 4) for k, v in tpr.items()},
          "(slides: 0.9173 at 0.875)")

    out = dict(tpr=tpr, models={})
    for kind in ("pass", "pass+N"):
        cfg = dict(base)
        t, edges, n_p, n_f = setup(pred, idx, cfg)
        obs = observed(t, n_p, n_f, cfg, kind)
        uls = sensitivity(t, cfg, kind, obs["theta_bkg_only"], args.ntoy, args.seed, args.workers)
        sens = dict(median=float(np.median(uls)), q16=float(np.quantile(uls, 0.16)),
                    q84=float(np.quantile(uls, 0.84)), frac_below_obs=float((uls < obs["ul90"]).mean()))
        rob = []
        variants = [("Primary: cut .875 / 5 keV", {}),
                    ("10 keV bins", dict(bin_width=10.0)),
                    ("Pseudocount 0.01", dict(pseudocount=0.01)),
                    ("Pseudocount 0.20", dict(pseudocount=0.20)),
                    ("Cut 0.80", dict(threshold=0.80, eps_s=tpr[0.80])),
                    ("Cut 0.90", dict(threshold=0.90, eps_s=tpr[0.90]))]
        for name, over in variants:
            c2 = dict(base, **over)
            t2, _, p2, f2 = setup(pred, idx, c2)
            o2 = observed(t2, p2, f2, c2, kind)
            rob.append(dict(variant=name, map=o2["map"], ul90=o2["ul90"]))
        out["models"][kind] = dict(map=obs["map"], mean=obs["mean"], median=obs["median"], ul90=obs["ul90"],
                                   theta=obs["theta"].tolist(), theta_bkg_only=obs["theta_bkg_only"].tolist(),
                                   sensitivity=sens, robustness=rob, toy_uls=uls.tolist())
        print(f"[{kind}] MAP {obs['map']:.2f} mean {obs['mean']:.2f} UL90 {obs['ul90']:.2f} | "
              f"sensitivity median {sens['median']:.2f} [{sens['q16']:.2f}, {sens['q84']:.2f}] | "
              f"observed UL above {100 * sens['frac_below_obs']:.0f}% of toys")
        for r in rob:
            print(f"     {r['variant']:28s} MAP {r['map']:.2f}  UL90 {r['ul90']:.2f}")
        if kind == args.figure_model:
            fig_posterior(obs, os.path.join(args.out, "slide12_posterior.png"))
            fig_sensitivity(uls, obs["ul90"], os.path.join(args.out, "slide13_sensitivity.png"))

    with open(os.path.join(args.out, "inference_sync.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
