"""Calibration-averaged posterior for theta_NLDBD (pre-cut events).

The primary fit holds the signal shape, the signal efficiency and the A/B/C templates fixed.
Here each of those is drawn from its measured uncertainty, the primary pass+N posterior of
theta_NLDBD is recomputed for every draw (nuisance yields A, B, C marginalised by the same
Laplace grid as the primary analysis), and the normalised posteriors are averaged with
equal weights. The result is a mixture of conditional posteriors over a fixed calibration
distribution, not a joint posterior: the Target data do not update the calibration.
With --group, give each group its own --out; the default output file is overwritten.

Draws (seed [291, group flags]):
  mu_S, sigma_S : peak-fit errors of the 1592 and 2103 keV peaks propagated through the
                  linear interpolation of centroid and variance to 2039 keV
  eps_S         : N(0.9144, 0.0432) truncated to (0, 1]  (DEP re-fit and its bootstrap error)
  templates     : bootstrap resample of the A, B, C cohorts (shapes and cut acceptances)
"""
import argparse, json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.special import ndtr

CUT, W, PC = 0.875, 5.0, 0.05
PEAK = {"A": (1592.0, 1592.6577, 0.2835, 1.4857, 0.3748), "B": (2103.0, 2102.9643, 0.3364, 3.0636, 0.3441)}
EPS, EPS_ERR, Q = 0.9144, 0.0432, 2039.0
EDGES = np.arange(0, 3250 + W, W)
GRID = np.linspace(0, 30, 301)
PRIOR, PREC = np.array([1350., 770., 0., 0.]), np.array([1 / 100**2, 1 / 270**2, 0., 0.])


def signal_shape(muA, sA, muB, sB):
    f = (Q - PEAK["A"][0]) / (PEAK["B"][0] - PEAK["A"][0])
    mu = Q + (1 - f) * (muA - PEAK["A"][0]) + f * (muB - PEAK["B"][0])
    return mu, np.sqrt((1 - f) * sA**2 + f * sB**2)


def design(cohorts, mu, sigma, eps):
    cols, effs = [], []
    for s, e in cohorts:
        keep = s >= CUT
        h = np.histogram(e[keep], EDGES)[0] + PC
        cols.append(h / h.sum()); effs.append(keep.mean())
    g = np.diff(ndtr((EDGES - mu) / sigma)); cols.append(g / g.sum()); effs.append(eps)
    effs = np.array(effs)
    return np.vstack([np.array(cols).T * effs, 1 - effs])


def posterior(M, n):
    def obj(x):
        lam = np.maximum(M @ x, 1e-300)
        return (lam - n * np.log(lam)).sum() + .5 * (PREC * (x - PRIOR)**2).sum(), M.T @ (1 - n / lam) + PREC * (x - PRIOR)
    opt = dict(method="L-BFGS-B", jac=True, options=dict(ftol=1e-12, gtol=1e-7))
    best = minimize(obj, [1300., 800., 920., 2.], bounds=[(0, None)] * 4, **opt)
    logs, x0 = [], best.x[:3]
    for s in GRID:
        def cond(x):
            v, g = obj(np.r_[x, s]); return v, g[:3]
        r = minimize(cond, x0, bounds=[(1e-6, None)] * 3, **opt); x0 = r.x
        lam = np.maximum(M @ np.r_[r.x, s], 1e-150)
        H = M[:, :3].T @ ((n / lam**2)[:, None] * M[:, :3]) + np.diag(PREC[:3])
        logs.append(-r.fun - .5 * np.linalg.slogdet(H)[1])
    logs = np.array(logs)
    return best.x, logs


def ul(density, q=0.9):
    c = cumulative_trapezoid(density, GRID, initial=0); return float(np.interp(q, c / c[-1], GRID))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default="final_project_predictions.npy"); ap.add_argument("--idx", default="final_cohort_indices.npz")
    ap.add_argument("--draws", type=int, default=150); ap.add_argument("--out", default="results/systematics/systematics_marginalized.json")
    ap.add_argument("--group", default=None, help="run one group only (signal shape / signal efficiency / templates / all)")
    a = ap.parse_args()
    P = np.load(a.pred, allow_pickle=False); I = np.load(a.idx, allow_pickle=False)
    coh = [P[:, I[k]] for k in "ABC"]
    s, e = P[:, I["Target"]]; keep = s >= CUT
    n = np.r_[np.histogram(e[keep], EDGES)[0], (~keep).sum()]
    mu0, sig0 = signal_shape(PEAK["A"][1], PEAK["A"][3], PEAK["B"][1], PEAK["B"][3])
    nominal_map, nominal_logs = posterior(design(coh, 2039.05, 2.91, 0.9173), n)
    nominal = np.exp(nominal_logs - nominal_logs.max())
    groups = {"signal shape": (1, 0, 0), "signal efficiency": (0, 1, 0), "templates": (0, 0, 1), "all": (1, 1, 1)}
    if a.group: groups = {a.group: groups[a.group]}
    out = {"nominal": {"map": float(nominal_map[3]), "ul90": ul(nominal)}, "inputs": {"mu": mu0, "sigma": sig0, "eps": EPS, "eps_err": EPS_ERR, "draws": a.draws, "seed": "[291, shape, efficiency, templates] per group"}}
    print(f"nominal: MAP {nominal_map[3]:.3f}, UL90 {ul(nominal):.3f}   (interpolated mu {mu0:.2f}, sigma {sig0:.2f})")
    for name, (do_shape, do_eps, do_tmpl) in groups.items():
        rng = np.random.default_rng([291, do_shape, do_eps, do_tmpl])
        acc, maps, uls = np.zeros(len(GRID)), [], []
        for _ in range(a.draws):
            mu, sig, eps, c = 2039.05, 2.91, 0.9173, coh
            if do_shape:
                mu, sig = signal_shape(rng.normal(PEAK["A"][1], PEAK["A"][2]), abs(rng.normal(PEAK["A"][3], PEAK["A"][4])),
                                       rng.normal(PEAK["B"][1], PEAK["B"][2]), abs(rng.normal(PEAK["B"][3], PEAK["B"][4])))
            if do_eps:
                eps = EPS + EPS_ERR * rng.normal()
                while not 0 < eps <= 1: eps = EPS + EPS_ERR * rng.normal()
            if do_tmpl:
                c = [x[:, rng.integers(0, x.shape[1], x.shape[1])] for x in coh]
            m, logs = posterior(design(c, mu, sig, eps), n)
            # average the normalised posteriors: each draw is an equally likely state of the systematics
            d = np.exp(logs - logs.max()); d /= np.trapezoid(d, GRID)
            acc += d; maps.append(m[3]); uls.append(ul(d))
        maps, uls = np.array(maps), np.array(uls)
        out[name] = {"ul90_marginalised": ul(acc), "mode_marginalised": float(GRID[acc.argmax()]),
                     "map_mean": float(maps.mean()), "map_sd": float(maps.std()), "map_16_84": [float(x) for x in np.percentile(maps, [16, 84])],
                     "ul90_per_draw_sd": float(uls.std())}
        print(f"{name:18s}: marginalised UL90 {ul(acc):.3f} | MAP spread {maps.mean():.2f} +- {maps.std():.2f} (16-84%: {np.percentile(maps,16):.2f}-{np.percentile(maps,84):.2f})", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
