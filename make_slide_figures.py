#!/usr/bin/env python3
"""Slide figures for the Step 6 section (deck slide 11 and the Step 6 backup slide).

Usage:
  python make_slide_figures.py --pred final_project_predictions.npy --idx ../final_cohort_indices.npz \
                               --results results_team/results.json --out results_team
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import step6_fit as S

NAVY, TEAL, ORANGE, PURPLE, RED, GREY = "#142C43", "#1B8A98", "#E08A2E", "#7D6BB0", "#C0392B", "#8A99A8"
COMP_COL = [TEAL, ORANGE, PURPLE, RED]
COMP_LAB = ["A", "B", "C", "NLDBD"]
PRIMARY = "pass+N"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#5B6B7A", "axes.labelcolor": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY, "axes.grid": True,
                     "grid.color": "#E6ECF0", "grid.linewidth": 0.8})


def load(args):
    cfg = dict(S.DEFAULTS)
    pred = np.load(args.pred)
    with np.load(args.idx) as I:
        idx = {k: I[k] for k in ("A", "B", "C", "Target")}
    samples = {k: (pred[0, idx[k]], pred[1, idx[k]]) for k in "ABC"}
    edges = S.make_edges(cfg)
    t = S.build_templates(samples, cfg, edges)
    s_t, e_t = pred[0, idx["Target"]], pred[1, idx["Target"]]
    m = s_t >= cfg["threshold"]
    return cfg, edges, t, S.hist(e_t[m], edges), S.hist(e_t[~m], edges)


def step(ax, edges, y, **kw):
    ax.stairs(y, edges, baseline=None, **kw)


def fig_fit(cfg, edges, t, n_p, n_f, path):
    r = S.full_analysis(t, n_p, n_f, cfg, PRIMARY, npts=41)
    th = r["theta"]
    comp = t["Ppass"] * t["eps"] * th          # expected selected counts per 5 keV bin
    tot = comp.sum(1)
    ctr = 0.5 * (edges[1:] + edges[:-1])

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.973, 4.313), dpi=150,
                               gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.16))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.97, bottom=0.14)
    # left: full range in 25 keV display bins
    k = 5
    e25 = edges[::k]
    c25 = comp.reshape(-1, k, 4).sum(1)
    n25 = n_p.reshape(-1, k).sum(1)
    for j in range(4):
        step(a, e25, np.where(c25[:, j] > 0.02, c25[:, j], np.nan), color=COMP_COL[j], lw=1.3,
             label=f"{COMP_LAB[j]}  (θ = {th[j]:,.0f})" if j < 3 else f"NLDBD  (θ = {th[3]:.2f})")
    step(a, e25, c25.sum(1), color=NAVY, lw=1.6, label="Total fit")
    c = 0.5 * (e25[1:] + e25[:-1])
    pos = n25 > 0
    a.errorbar(c[pos], n25[pos], np.sqrt(n25[pos]), fmt="o", ms=2.6, color="#33475B", lw=0.8,
               label="Target (selected)")
    a.set_yscale("log")
    a.set_ylim(0.05, 400)
    a.set_xlim(0, 3250)
    a.set_xlabel("Reconstructed energy (keV)")
    a.set_ylabel("Events / 25 keV")
    a.legend(fontsize=10, ncol=2, loc="upper right", frameon=False)

    # right: zoom in 5 keV bins, stacked so the signal sits on top of the background
    lo, hi = 2000, 2080
    m = (edges[:-1] >= lo) & (edges[1:] <= hi)
    ez = edges[np.r_[m, False] | np.r_[False, m]]
    bkg = comp[m, :3].sum(1)
    b.fill_between(ez, np.r_[bkg, bkg[-1]], step="post", color="#D5E3EA", lw=0, label="A + B + C")
    b.fill_between(ez, np.r_[bkg, bkg[-1]], np.r_[bkg + comp[m, 3], bkg[-1] + comp[m, 3][-1]],
                   step="post", color=RED, alpha=0.55, lw=0, label="NLDBD")
    step(b, ez, tot[m], color=NAVY, lw=1.6, label="Total fit")
    b.errorbar(ctr[m], n_p[m], np.sqrt(n_p[m]) * (n_p[m] > 0), fmt="o", ms=4, color="#33475B", lw=1,
               label="Target (selected)")
    b.axvline(cfg["sig_mu"], color=RED, ls=":", lw=1.2)
    b.axvspan(cfg["sig_mu"] - 2 * cfg["sig_sigma"], cfg["sig_mu"] + 2 * cfg["sig_sigma"], color=RED, alpha=0.06, lw=0)
    b.set_xlim(lo, hi)
    b.set_ylim(0, max(n_p[m].max() + np.sqrt(n_p[m].max()) + 0.6, 4))
    b.set_xlabel("Reconstructed energy (keV)")
    b.set_ylabel("Events / 5 keV")
    b.legend(fontsize=10, loc="upper left", frameon=False)
    fig.savefig(path, bbox_inches=None, facecolor="white")
    plt.close(fig)
    return r


def fig_validation(cfg, edges, t, n_p, n_f, res_json, path):
    inj = [r for r in res_json["injection"] if r["model"] == PRIMARY]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.13, 5.0), dpi=150, gridspec_kw=dict(wspace=0.2))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.11)

    # left: injection–recovery for the primary model
    ns = sorted({r["n_inj"] for r in inj})
    a.plot([0, 13], [0, 13], color=GREY, ls=":", lw=1.2, label="ideal (fit = injected)")
    for est, mk, col, lab in [("map", "o", NAVY, "MAP (reported)"), ("median", "^", PURPLE, "posterior median"),
                              ("mean", "s", ORANGE, "posterior mean")]:
        for toy, fill in (("parametric", True), ("resampled", False)):
            rows = {r["n_inj"]: r for r in inj if r["toy"] == toy}
            y = [rows[n][f"{est}_mean"] for n in ns]
            a.plot(np.array(ns) + (0.12 if toy == "resampled" else -0.12), y, mk, color=col, ms=6,
                   mfc=col if fill else "white", mew=1.4,
                   label=f"{lab}" if toy == "parametric" else None)
    a.plot([], [], "o", color=GREY, mfc=GREY, label="filled: Poisson toys")
    a.plot([], [], "o", color=GREY, mfc="white", mew=1.4, label="open: resampled-template toys")
    a.set_xlim(-0.6, 12.8)
    a.set_ylim(-0.3, 14.5)
    a.set_xlabel("Injected NLDBD events N")
    a.set_ylabel("Average fitted θ_NLDBD")
    a.set_title("Injection–recovery (pass + rejected-count fit)", fontsize=11.5, color=NAVY)
    a.legend(fontsize=10, loc="upper left", frameon=False)

    # right: posterior of theta_S for the three likelihoods
    styles = {"pass": (GREY, "--", "selected spectrum only"),
              "pass+N": (NAVY, "-", "+ rejected count (primary)"),
              "pass+fail": (RED, "-.", "+ rejected spectrum")}
    for kind in S.MODELS:
        post = S.Posterior(S.design(t, kind), S.observe(n_p, n_f, kind), cfg)
        th, _ = post.fit(S.start_point(cfg))
        grid, logm, _ = S.s_scan(post, th, npts=241)
        sm = S.summarize_grid(grid, logm)
        col, ls, lab = styles[kind]
        b.plot(grid, sm["density"], color=col, ls=ls, lw=1.8,
               label=f"{lab}: MAP {th[3]:.2f}, UL90 {sm['ul90']:.2f}")
        b.axvline(sm["ul90"], color=col, ls=ls, lw=0.9, alpha=0.7)
    b.set_xlim(0, 14)
    b.set_ylim(0, None)
    b.set_xlabel("θ_NLDBD (pre-cut events)")
    b.set_ylabel("Marginal posterior density")
    b.set_title("Likelihood choice: signal posterior is stable", fontsize=11.5, color=NAVY)
    b.legend(fontsize=10, loc="upper right", frameon=False)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--idx", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg, edges, t, n_p, n_f = load(args)
    r = fig_fit(cfg, edges, t, n_p, n_f, os.path.join(args.out, "slide_fit_primary.png"))
    with open(args.results) as fh:
        res = json.load(fh)
    fig_validation(cfg, edges, t, n_p, n_f, res, os.path.join(args.out, "slide_validation.png"))
    th = r["theta"]
    print("primary MAP", np.round(th, 2), "expected after cut", np.round(th * t["eps"], 2),
          "sums", round(th.sum(), 2), round((th * t["eps"]).sum(), 2))


if __name__ == "__main__":
    main()
