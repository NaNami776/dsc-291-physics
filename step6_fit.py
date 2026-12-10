#!/usr/bin/env python3
"""DSC 291 final project, Step 6: four-component fit of the Target energy spectrum.

Three likelihoods are built from the same templates and compared:

  pass       Poisson fit of the post-cut Target spectrum only (the slide-9 model)
  pass+N     pass + one Poisson term for the number of Target events that FAIL the cut
  pass+fail  simultaneous fit of the post-cut and the rejected Target spectra

Every model is parameterised by the pre-cut yields theta = (A, B, C, S).
Component k contributes theta_k * eps_k * p_k^pass to the selected spectrum and
theta_k * (1 - eps_k) * p_k^fail to the rejected one, where eps_k is the whole-sample
cut acceptance. Priors: theta_A ~ N(1350, 100^2), theta_B ~ N(770, 270^2),
flat and non-negative on theta_C and theta_S.

Outputs (in --out): results.json, summary.md and figures.

Usage:
  python step6_fit.py --pred final_project_predictions.npy \
                      --idx ../final_cohort_indices.npz --out results_team
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import optimize, stats

COMPS = ("A", "B", "C", "S")
MODELS = ("pass", "pass+N", "pass+fail")
SCALE = np.array([100.0, 100.0, 100.0, 1.0])  # optimiser units

DEFAULTS = dict(
    threshold=0.875, emin=0.0, emax=3250.0, bin_width=5.0, pseudocount=0.05,
    sig_mu=2039.05, sig_sigma=2.91, eps_s=0.9173,
    prior_a=(1350.0, 100.0), prior_b=(770.0, 270.0),
)


# --------------------------------------------------------------------------- templates
def make_edges(cfg):
    nb = int(round((cfg["emax"] - cfg["emin"]) / cfg["bin_width"]))
    return np.linspace(cfg["emin"], cfg["emax"], nb + 1)


def hist(e, edges):
    return np.histogram(e, bins=edges)[0]


def norm_hist(e, edges, pc):
    h = hist(e, edges) + pc
    return h / h.sum()


def gauss_bins(mu, sig, edges):
    p = np.diff(stats.norm.cdf(edges, mu, sig))
    return p / p.sum()


def build_templates(samples, cfg, edges):
    """samples: {'A','B','C'} -> (score, energy). Pass/fail templates + acceptances."""
    thr, pc = cfg["threshold"], cfg["pseudocount"]
    nb = len(edges) - 1
    Pp, Pf, eps, npass = np.empty((nb, 4)), np.empty((nb, 4)), np.empty(4), {}
    for j, k in enumerate("ABC"):
        s, e = samples[k]
        m = s >= thr
        eps[j], npass[k] = m.mean(), int(m.sum())
        Pp[:, j] = norm_hist(e[m], edges, pc)
        Pf[:, j] = norm_hist(e[~m], edges, pc)
    g = gauss_bins(cfg["sig_mu"], cfg["sig_sigma"], edges)
    Pp[:, 3] = Pf[:, 3] = g          # signal energy shape does not depend on the cut
    eps[3] = cfg["eps_s"]
    return dict(eps=eps, Ppass=Pp, Pfail=Pf, npass=npass)


def design(t, kind):
    Mp = t["Ppass"] * t["eps"]
    Mf = t["Pfail"] * (1.0 - t["eps"])
    if kind == "pass":
        return Mp
    if kind == "pass+N":
        return np.vstack([Mp, Mf.sum(0, keepdims=True)])
    if kind == "pass+fail":
        return np.vstack([Mp, Mf])
    raise ValueError(kind)


def observe(n_pass, n_fail, kind):
    if kind == "pass":
        return n_pass
    if kind == "pass+N":
        return np.append(n_pass, n_fail.sum())
    return np.concatenate([n_pass, n_fail])


# --------------------------------------------------------------------------- posterior
class Posterior:
    """-log posterior for n_i ~ Poisson((M theta)_i) with Gaussian priors on A and B."""

    def __init__(self, M, n, cfg):
        self.M, self.n = M, np.asarray(n, float)
        self.nz = self.n > 0
        self.pm = np.array([cfg["prior_a"][0], cfg["prior_b"][0], 0.0, 0.0])
        self.pw = np.array([cfg["prior_a"][1] ** -2, cfg["prior_b"][1] ** -2, 0.0, 0.0])

    def lam(self, th):
        return np.maximum(self.M @ th, 1e-300)

    def nlp(self, th):
        lam = self.lam(th)
        return (lam.sum() - self.n[self.nz] @ np.log(lam[self.nz])
                + 0.5 * self.pw @ (th - self.pm) ** 2)

    def grad(self, th):
        return self.M.T @ (1.0 - self.n / self.lam(th)) + self.pw * (th - self.pm)

    def hess(self, th):
        lam = self.lam(th)
        return (self.M.T * (self.n / lam ** 2)) @ self.M + np.diag(self.pw)

    def deviance(self, th):
        """Poisson deviance (likelihood-ratio GOF statistic, priors excluded)."""
        lam, n, nz = self.lam(th), self.n, self.nz
        d = lam - n
        d[nz] += n[nz] * np.log(n[nz] / lam[nz])
        return 2.0 * d.sum()

    def fit(self, x0, fix_s=None):
        """MAP (or conditional MAP with theta_S fixed); the problem is convex."""
        th0 = np.array(x0, float)
        if fix_s is not None:
            th0[3] = fix_s
        free = np.arange(3) if fix_s is not None else np.arange(4)
        sc = SCALE[free]

        def f(u):
            th = th0.copy()
            th[free] = u * sc
            return self.nlp(th), self.grad(th)[free] * sc

        r = optimize.minimize(f, np.maximum(th0[free], 1e-3) / sc, jac=True,
                              method="L-BFGS-B", bounds=[(0, None)] * len(free),
                              options=dict(ftol=1e-15, gtol=1e-10, maxiter=5000))
        th = th0.copy()
        th[free] = r.x * sc
        return th, self.nlp(th)


def start_point(cfg):
    return np.array([cfg["prior_a"][0], cfg["prior_b"][0], 1000.0, 2.0])


def s_scan(post, th_map, npts=161, hi=None):
    """Laplace-marginal posterior and profile likelihood of theta_S on a grid."""
    if hi is None:
        try:
            sd = np.sqrt(max(np.linalg.inv(post.hess(th_map))[3, 3], 1.0))
        except np.linalg.LinAlgError:
            sd = 5.0
        # at a boundary MAP (S = 0) the Hessian can give a huge sd; cap the range so the
        # grid keeps enough resolution near zero (posterior tails beyond ~80 are negligible)
        hi = float(np.clip(th_map[3] + 8.0 * sd + 5.0, 25.0, 80.0))
    grid = np.linspace(0.0, hi, npts)
    logm, prof = np.empty(npts), np.empty(npts)
    x = th_map.copy()
    for i, s in enumerate(grid):
        x, v = post.fit(x, fix_s=s)
        _, ld = np.linalg.slogdet(post.hess(x)[:3, :3])
        prof[i], logm[i] = v, -v - 0.5 * ld
    return grid, logm, prof


def summarize_grid(grid, logp):
    p = np.exp(logp - logp.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(grid))])
    z = cdf[-1]
    p, cdf = p / z, cdf / z
    q = lambda a: float(np.interp(a, cdf, grid))
    return dict(mode=float(grid[np.argmax(p)]), mean=float(np.trapezoid(grid * p, grid)),
                median=q(0.5), q16=q(0.16), q84=q(0.84), ul90=q(0.90), ul95=q(0.95),
                density=p)


def profile_limits(grid, prof, nlp_min):
    """Asymptotic profile-likelihood interval (q=1) and one-sided 90% UL (q=1.642)."""
    q = 2.0 * (prof - min(nlp_min, prof.min()))
    i0 = int(np.argmin(q))

    def cross(level, side):
        idx = range(i0, len(q) - 1) if side > 0 else range(i0, 0, -1)
        for i in idx:
            j = i + side
            if q[j] >= level > q[i] or q[i] < level <= q[j]:
                return float(np.interp(level, [q[i], q[j]], [grid[i], grid[j]]))
        return float(grid[0] if side < 0 else grid[-1])

    return dict(lo68=cross(1.0, -1), hi68=cross(1.0, +1), ul90=cross(1.642, +1),
                q0=float(q[0]), Z_local=float(np.sqrt(max(q[0], 0.0))), q=q)


def mcmc(post, th_map, nstep=150_000, burn=20_000, seed=291):
    """Random-walk Metropolis on theta >= 0 (cross-check of the Laplace marginal)."""
    rng = np.random.default_rng(seed)
    x = th_map.copy()
    x[3] = max(x[3], 0.5)
    cov = np.linalg.inv(post.hess(x))
    L = np.linalg.cholesky(cov * 2.38 ** 2 / 4)
    lp, acc = -post.nlp(x), 0
    z, u = rng.standard_normal((nstep, 4)), np.log(rng.random(nstep))
    out = np.empty((nstep, 4))
    for i in range(nstep):
        y = x + L @ z[i]
        if (y >= 0).all():
            ly = -post.nlp(y)
            if u[i] < ly - lp:
                x, lp, acc = y, ly, acc + 1
        out[i] = x
    return out[burn:], acc / nstep


def full_analysis(t, n_pass, n_fail, cfg, kind, npts=161, want_mcmc=False):
    post = Posterior(design(t, kind), observe(n_pass, n_fail, kind), cfg)
    th, v = post.fit(start_point(cfg))
    th0, v0 = post.fit(th, fix_s=0.0)
    grid, logm, prof = s_scan(post, th, npts=npts)
    bay = summarize_grid(grid, logm)
    fq = profile_limits(grid, prof, v)
    out = dict(kind=kind, theta=th, nlp=v, theta_bkg_only=th0, grid=grid, bayes=bay, freq=fq,
               post=post)
    if want_mcmc:
        ch, acc = mcmc(post, th)
        out["mcmc"] = dict(mean=ch.mean(0), sd=ch.std(0), q16=np.quantile(ch, 0.16, 0),
                           q84=np.quantile(ch, 0.84, 0), ul90_S=float(np.quantile(ch[:, 3], 0.9)),
                           median_S=float(np.median(ch[:, 3])), corr=np.corrcoef(ch.T), acc=acc,
                           chain_S=ch[::10, 3])
    return out


# --------------------------------------------------------------------------- toys
def gen_parametric(t, theta, n_sig, cfg, edges, rng):
    lam_p = (t["Ppass"][:, :3] * t["eps"][:3]) @ theta[:3]
    lam_f = (t["Pfail"][:, :3] * (1 - t["eps"][:3])) @ theta[:3]
    n_p, n_f = rng.poisson(lam_p), rng.poisson(lam_f)
    es = rng.normal(cfg["sig_mu"], cfg["sig_sigma"], n_sig)
    ms = rng.random(n_sig) < cfg["eps_s"]
    return t, n_p + hist(es[ms], edges), n_f + hist(es[~ms], edges)


def gen_resampled(samples, theta, n_sig, cfg, edges, rng):
    """Split A/B/C in halves: one half builds the templates, the other supplies toy events.
    Captures template statistical noise (half-size templates: conservative)."""
    tmpl, nb = {}, len(edges) - 1
    n_p, n_f = np.zeros(nb, int), np.zeros(nb, int)
    for j, k in enumerate("ABC"):
        s, e = samples[k]
        perm = rng.permutation(len(s))
        a, b = perm[: len(s) // 2], perm[len(s) // 2:]
        tmpl[k] = (s[a], e[a])
        pick = rng.choice(b, rng.poisson(theta[j]), replace=True)
        m = s[pick] >= cfg["threshold"]
        n_p += hist(e[pick][m], edges)
        n_f += hist(e[pick][~m], edges)
    es = rng.normal(cfg["sig_mu"], cfg["sig_sigma"], n_sig)
    ms = rng.random(n_sig) < cfg["eps_s"]
    n_p += hist(es[ms], edges)
    n_f += hist(es[~ms], edges)
    return build_templates(tmpl, cfg, edges), n_p, n_f


_G = {}


def _init_worker(samples, cfg, edges, t_full, theta_true):
    _G.update(samples=samples, cfg=cfg, edges=edges, t=t_full, theta=theta_true)


def _toy(task):
    kind_toy, n_inj, seed = task
    rng = np.random.default_rng(seed)
    cfg, edges = _G["cfg"], _G["edges"]
    if kind_toy == "parametric":
        t, n_p, n_f = gen_parametric(_G["t"], _G["theta"], n_inj, cfg, edges, rng)
    else:
        t, n_p, n_f = gen_resampled(_G["samples"], _G["theta"], n_inj, cfg, edges, rng)
    row = dict(toy=kind_toy, n_inj=n_inj, seed=seed)
    for kind in MODELS:
        r = full_analysis(t, n_p, n_f, cfg, kind, npts=121)
        b = r["bayes"]
        row[kind] = dict(map=float(r["theta"][3]), mean=b["mean"], median=b["median"],
                         ul90=b["ul90"], A=float(r["theta"][0]), B=float(r["theta"][1]),
                         C=float(r["theta"][2]))
    return row


def gof_toys(res, t, cfg, edges, ntoy, rng, samples=None):
    """Parametric bootstrap of the Poisson deviance at the MAP.

    With `samples`, each toy is also fitted with templates rebuilt from a bootstrap
    resample of A/B/C, so the toy deviance includes the finite-template noise that the
    real data fit has (Poisson-only toys understate it)."""
    post, th, kind = res["post"], res["theta"], res["kind"]
    d_obs = post.deviance(th)
    lam_full_p = design(t, "pass") @ th
    lam_full_f = (t["Pfail"] * (1 - t["eps"])) @ th
    ds = []
    for _ in range(ntoy):
        n_p, n_f = rng.poisson(lam_full_p), rng.poisson(lam_full_f)
        tt = t
        if samples is not None:
            bs = {}
            for k, (s, e) in samples.items():
                j = rng.integers(0, len(s), len(s))
                bs[k] = (s[j], e[j])
            tt = build_templates(bs, cfg, edges)
        p2 = Posterior(design(tt, kind), observe(n_p, n_f, kind), cfg)
        th2, _ = p2.fit(th)
        ds.append(p2.deviance(th2))
    ds = np.array(ds)
    return dict(deviance=float(d_obs), ndof=int(len(post.n) - 4),
                p_value=float((ds >= d_obs).mean()), toy_mean=float(ds.mean()),
                toy_sd=float(ds.std(ddof=1)))


# --------------------------------------------------------------------------- plots
def plot_spectra(res, t, n_p, n_f, edges, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = res["theta"]
    cols = {"A": "#4C72B0", "B": "#DD8452", "C": "#55A868", "S": "#C44E52"}
    comp_p = t["Ppass"] * t["eps"] * th
    comp_f = t["Pfail"] * (1 - t["eps"]) * th
    ctr = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for r, (comp, n, lab) in enumerate([(comp_p, n_p, "passes cut"), (comp_f, n_f, "fails cut")]):
        # full range, 25 keV display bins
        k = 5
        nb = (len(ctr) // k) * k
        cx = ctr[:nb].reshape(-1, k).mean(1)
        cc = comp[:nb].reshape(-1, k, 4).sum(1)
        nn = n[:nb].reshape(-1, k).sum(1)
        a = ax[r, 0]
        a.stackplot(cx, cc.T, colors=[cols[c] for c in COMPS], alpha=0.75, step="mid",
                    labels=[f"{c}: θ={th[i]:.1f}" for i, c in enumerate(COMPS)])
        pos = nn > 0  # empty bins cannot be drawn on a log axis
        a.errorbar(cx[pos], nn[pos], np.sqrt(nn[pos]), fmt="k.", ms=3, lw=0.8, label="Target")
        a.set_yscale("log")
        a.set_ylim(0.3, None)
        a.set_title(f"Target, {lab} ({int(n.sum())} events), 25 keV bins")
        a.set_xlabel("Reconstructed energy (keV)")
        a.set_ylabel("Events / bin")
        a.legend(fontsize=8, loc="upper right")
        # zoom
        a = ax[r, 1]
        m = (ctr > cfg["sig_mu"] - 60) & (ctr < cfg["sig_mu"] + 60)
        a.stackplot(ctr[m], comp[m].T, colors=[cols[c] for c in COMPS], alpha=0.75, step="mid")
        a.errorbar(ctr[m], n[m], np.sqrt(np.maximum(n[m], 1)) * (n[m] > 0), fmt="k.", ms=5)
        a.axvline(cfg["sig_mu"], color="r", ls="--", lw=0.8)
        a.set_title(f"Zoom around {cfg['sig_mu']:.0f} keV, {cfg['bin_width']:.0f} keV bins")
        a.set_xlabel("Reconstructed energy (keV)")
    fig.suptitle(f"Step 6 fit, model '{res['kind']}' (MAP)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_posteriors(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for kind, c, ls in zip(MODELS, ["#888888", "#4C72B0", "#C44E52"], ["-", "--", "-"]):
        r = results[kind]
        b = r["bayes"]
        ax.plot(r["grid"], b["density"], color=c, ls=ls,
                label=f"{kind}: MAP {r['theta'][3]:.2f}, mean {b['mean']:.2f}, UL90 {b['ul90']:.2f}")
        ax.axvline(b["ul90"], color=c, ls=":", lw=1)
        if "mcmc" in r:
            ax.hist(r["mcmc"]["chain_S"], bins=80, density=True, histtype="step", color=c,
                    alpha=0.5, lw=0.8)
    ax.set_xlim(0, max(results[k]["bayes"]["ul95"] for k in MODELS) * 1.3)
    ax.set_xlabel(r"$\theta_{\rm NLDBD}$ (pre-cut events)")
    ax.set_ylabel("Marginal posterior density")
    ax.set_title("Signal yield posterior (lines: Laplace grid, steps: MCMC)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_injection(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    toys = sorted({r["toy"] for r in table})
    fig, ax = plt.subplots(1, len(toys), figsize=(6.2 * len(toys), 4.4), squeeze=False)
    for a, toy in zip(ax[0], toys):
        rows = [r for r in table if r["toy"] == toy]
        ns = np.array(sorted({r["n_inj"] for r in rows}))
        lim = ns.max() + 2
        a.plot([0, lim], [0, lim], "k:", lw=1)
        for kind, c in zip(("pass", "pass+fail"), ["#888888", "#C44E52"]):
            for est, mk, off in [("map", "o", -0.15), ("mean", "s", 0.0), ("median", "^", 0.15)]:
                mu, se = [], []
                for n in ns:
                    v = np.array([r[kind][est] for r in rows if r["n_inj"] == n])
                    mu.append(v.mean())
                    se.append(v.std(ddof=1) / np.sqrt(len(v)))
                a.errorbar(ns + off + (0.05 if kind == "pass+fail" else -0.05), mu, se,
                           fmt=mk, color=c, ms=4, lw=1, mfc="white" if kind == "pass" else c,
                           label=f"{kind} {est}")
        a.set_xlabel("Injected N")
        a.set_ylabel("Mean fitted θ_S over toys")
        a.set_title(f"Injection–recovery ({toy} toys)")
        a.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if k not in ("post", "density", "q", "chain_S", "grid")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--idx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=DEFAULTS["threshold"])
    ap.add_argument("--sig-mu", type=float, default=DEFAULTS["sig_mu"])
    ap.add_argument("--sig-sigma", type=float, default=DEFAULTS["sig_sigma"])
    ap.add_argument("--eps-s", type=float, default=DEFAULTS["eps_s"])
    ap.add_argument("--bin-width", type=float, default=DEFAULTS["bin_width"])
    ap.add_argument("--inject", default="0,1,2,3,5,8,12")
    ap.add_argument("--ntoy-param", type=int, default=150)
    ap.add_argument("--ntoy-resamp", type=int, default=100)
    ap.add_argument("--ntoy-sens", type=int, default=300)
    ap.add_argument("--ntoy-gof", type=int, default=300)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=291)
    args = ap.parse_args()

    cfg = dict(DEFAULTS, threshold=args.threshold, sig_mu=args.sig_mu, sig_sigma=args.sig_sigma,
               eps_s=args.eps_s, bin_width=args.bin_width)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    pred = np.load(args.pred)
    assert pred.shape == (2, 35000) and np.isfinite(pred).all()
    with np.load(args.idx) as I:
        idx = {k: I[k] for k in ("A", "B", "C", "Target")}
    samples = {k: (pred[0, idx[k]], pred[1, idx[k]]) for k in "ABC"}
    s_t, e_t = pred[0, idx["Target"]], pred[1, idx["Target"]]
    edges = make_edges(cfg)
    n_out = {k: int(((pred[1, v] < cfg["emin"]) | (pred[1, v] >= cfg["emax"])).sum()) for k, v in idx.items()}

    t = build_templates(samples, cfg, edges)
    mt = s_t >= cfg["threshold"]
    n_p, n_f = hist(e_t[mt], edges), hist(e_t[~mt], edges)
    print(f"pass counts A/B/C = {t['npass']}, Target pass/fail = {mt.sum()}/{(~mt).sum()}, "
          f"eps = {np.round(t['eps'], 4)}, out-of-range = {n_out}")

    # ---- fits on data
    results = {}
    for kind in MODELS:
        r = full_analysis(t, n_p, n_f, cfg, kind, npts=241, want_mcmc=True)
        results[kind] = r
        b, f, mc = r["bayes"], r["freq"], r["mcmc"]
        print(f"[{kind:9s}] MAP θ = {np.round(r['theta'], 2)}  "
              f"S: mean {b['mean']:.2f} median {b['median']:.2f} UL90 {b['ul90']:.2f} | "
              f"MCMC UL90 {mc['ul90_S']:.2f} acc {mc['acc']:.2f} | profile UL90 {f['ul90']:.2f} Z {f['Z_local']:.2f}")

    # ---- derived diagnostics on data
    rng = np.random.default_rng(args.seed)
    diag = {}
    win = (edges[:-1] >= cfg["sig_mu"] - 2 * cfg["sig_sigma"] - cfg["bin_width"]) & \
          (edges[1:] <= cfg["sig_mu"] + 2 * cfg["sig_sigma"] + cfg["bin_width"])
    for kind, r in results.items():
        th = r["theta"]
        lam_fail = float(((1 - t["eps"]) * th).sum())
        exp_pass_comp = (t["Ppass"] * t["eps"] * th)[win].sum(0)
        diag[kind] = dict(
            gof=gof_toys(r, t, cfg, edges, args.ntoy_gof, rng),
            gof_template_noise=gof_toys(r, t, cfg, edges, args.ntoy_gof, rng, samples=samples),
            expected_pass_total=float((t["eps"] * th).sum()),
            expected_fail_total=lam_fail,
            fail_pull=float((int((~mt).sum()) - lam_fail) / np.sqrt(lam_fail)),
            precut_total=float(th.sum()),
            prior_pull_A=float((th[0] - cfg["prior_a"][0]) / cfg["prior_a"][1]),
            prior_pull_B=float((th[1] - cfg["prior_b"][0]) / cfg["prior_b"][1]),
            window_keV=[float(edges[:-1][win][0]), float(edges[1:][win][-1])],
            window_observed=int(n_p[win].sum()),
            window_expected=dict(zip(COMPS, map(float, exp_pass_comp))),
        )
        print(f"[{kind:9s}] fail expected {lam_fail:.1f} vs observed {(~mt).sum()} "
              f"(pull {diag[kind]['fail_pull']:+.2f}), GOF p = {diag[kind]['gof']['p_value']:.3f} "
              f"(with template noise {diag[kind]['gof_template_noise']['p_value']:.3f})")

    plot_spectra(results["pass+fail"], t, n_p, n_f, edges, cfg, os.path.join(args.out, "fig_step6_fit_passfail.png"))
    plot_spectra(results["pass"], t, n_p, n_f, edges, cfg, os.path.join(args.out, "fig_step6_fit_passonly.png"))
    plot_posteriors(results, os.path.join(args.out, "fig_step6_posterior_S.png"))

    # ---- toys: injection-recovery, sensitivity (N=0), template-noise (resampled)
    theta_true = results["pass+fail"]["theta_bkg_only"].copy()
    n_inj = [int(x) for x in args.inject.split(",")]
    tasks, seed = [], args.seed * 1000
    for n in n_inj:
        for _ in range(args.ntoy_sens if n == 0 else args.ntoy_param):
            tasks.append(("parametric", n, seed)); seed += 1
        for _ in range(args.ntoy_resamp):
            tasks.append(("resampled", n, seed)); seed += 1
    print(f"running {len(tasks)} toys on {args.workers} workers ...")
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(samples, cfg, edges, t, theta_true)) as ex:
        table = list(ex.map(_toy, tasks, chunksize=4))
    plot_injection(table, os.path.join(args.out, "fig_step6_injection.png"))

    inj = []
    for toy in ("parametric", "resampled"):
        for n in n_inj:
            rows = [r for r in table if r["toy"] == toy and r["n_inj"] == n]
            for kind in MODELS:
                d = {est: np.array([r[kind][est] for r in rows]) for est in ("map", "mean", "median", "ul90")}
                inj.append(dict(toy=toy, n_inj=n, model=kind, ntoy=len(rows),
                                **{f"{e}_mean": float(d[e].mean()) for e in ("map", "mean", "median")},
                                **{f"{e}_rmse": float(np.sqrt(((d[e] - n) ** 2).mean())) for e in ("map", "mean", "median")},
                                map_sd=float(d["map"].std(ddof=1)),
                                ul90_coverage=float((d["ul90"] >= n).mean()),
                                ul90_median=float(np.median(d["ul90"])),
                                ul90_q16=float(np.quantile(d["ul90"], 0.16)),
                                ul90_q84=float(np.quantile(d["ul90"], 0.84))))

    out = dict(config=cfg, counts=dict(npass=t["npass"], eps=t["eps"], target_pass=int(mt.sum()),
                                      target_fail=int((~mt).sum()), out_of_range=n_out),
               fits={k: jsonable(v) for k, v in results.items()}, diagnostics=diag,
               theta_true_for_toys=theta_true, injection=inj, toys=table,
               runtime_s=time.time() - t0)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(jsonable(out), fh, indent=1)
    write_summary(out, results, diag, inj, os.path.join(args.out, "summary.md"))
    print(f"done in {time.time() - t0:.0f} s -> {args.out}")


def write_summary(out, results, diag, inj, path):
    L = []
    c = out["counts"]
    L.append("# Step 6 fit summary\n")
    L.append(f"Cut acceptance (whole sample): A {c['eps'][0]:.4f} ({c['npass']['A']}), "
             f"B {c['eps'][1]:.4f} ({c['npass']['B']}), C {c['eps'][2]:.4f} ({c['npass']['C']}), "
             f"signal {c['eps'][3]:.4f}. Target: {c['target_pass']} pass / {c['target_fail']} fail.\n")
    L.append("## Fitted pre-cut yields (MAP; ± = MCMC posterior sd; [16%, 84%] for S)\n")
    L.append("| Model | θ_A | θ_B | θ_C | θ_S (MAP) | θ_S mean | θ_S median | 68% interval | 90% UL (Bayes) | 90% UL (profile) | Σθ |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in MODELS:
        r, mc, b, f = results[k], results[k]["mcmc"], results[k]["bayes"], results[k]["freq"]
        th, sd = r["theta"], mc["sd"]
        L.append(f"| {k} | {th[0]:.0f} ± {sd[0]:.0f} | {th[1]:.0f} ± {sd[1]:.0f} | {th[2]:.0f} ± {sd[2]:.0f} | "
                 f"{th[3]:.2f} | {b['mean']:.2f} | {b['median']:.2f} | [{b['q16']:.2f}, {b['q84']:.2f}] | "
                 f"{b['ul90']:.2f} (MCMC {mc['ul90_S']:.2f}) | {f['ul90']:.2f} | {th.sum():.0f} |")
    L.append("\n## Consistency and goodness of fit\n")
    L.append("| Model | expected fail | pull of fail count | prior pull A | prior pull B | deviance / ndof | toy deviance (Poisson only) | GOF p | toy deviance (+ template noise) | GOF p | local Z (S>0) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in MODELS:
        d, f = diag[k], results[k]["freq"]
        g, gt = d["gof"], d["gof_template_noise"]
        L.append(f"| {k} | {d['expected_fail_total']:.0f} (obs {c['target_fail']}) | {d['fail_pull']:+.2f} | "
                 f"{d['prior_pull_A']:+.2f} | {d['prior_pull_B']:+.2f} | {g['deviance']:.0f} / {g['ndof']} | "
                 f"{g['toy_mean']:.0f} ± {g['toy_sd']:.0f} | {g['p_value']:.3f} | {gt['toy_mean']:.0f} ± {gt['toy_sd']:.0f} | "
                 f"{gt['p_value']:.3f} | {f['Z_local']:.2f} |")
    d = diag["pass+N"]
    L.append(f"\nSignal window {d['window_keV'][0]:.0f}–{d['window_keV'][1]:.0f} keV (pass, primary pass+N fit): observed "
             f"{d['window_observed']}, expected " + ", ".join(f"{k} {v:.2f}" for k, v in d["window_expected"].items()) + "\n")
    L.append("## Correlation matrix (pass+fail, MCMC)\n")
    cm = results["pass+fail"]["mcmc"]["corr"]
    L.append("| | " + " | ".join(COMPS) + " |")
    L.append("|---|" + "---|" * 4)
    for i, a in enumerate(COMPS):
        L.append(f"| {a} | " + " | ".join(f"{cm[i, j]:+.2f}" for j in range(4)) + " |")
    L.append("\n## Injection–recovery (mean fitted θ_S; RMSE; coverage of Bayesian 90% UL)\n")
    L.append("| toys | N | model | MAP | mean | median | RMSE MAP | RMSE mean | RMSE median | UL90 coverage | median UL90 [16–84%] |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in inj:
        L.append(f"| {r['toy']} ({r['ntoy']}) | {r['n_inj']} | {r['model']} | {r['map_mean']:.2f} | {r['mean_mean']:.2f} | "
                 f"{r['median_mean']:.2f} | {r['map_rmse']:.2f} | {r['mean_rmse']:.2f} | {r['median_rmse']:.2f} | "
                 f"{r['ul90_coverage']:.2f} | {r['ul90_median']:.2f} [{r['ul90_q16']:.2f}–{r['ul90_q84']:.2f}] |")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
