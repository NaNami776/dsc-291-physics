"""Signal-width check: is the 2.91 keV width of the 2039 keV signal too wide?

The primary width interpolates the variance between the 1592 keV DEP and the 2103 keV SEP.
The SEP is broadened by the Doppler shift of the escaping annihilation photon, which cancels
in the DEP and is absent for a 0vbb event, so the SEP may overstate the width at 2039 keV.

1. Width at 2039 keV from the saved peak fits (results/steps1to5/steps1to5.json), interpolating
   the variance between the DEP and either the SEP (primary) or the 2615 keV peak.
2. Primary pass+N fit (MAP, Laplace-grid UL90) with each width.
3. The same fit with a flat prior on the width between 1.88 and 2.91 keV (width marginalised).
4. With --toys: split-sample injection toys (cut_choice_toys.py) with a true width of 2.0 or
   2.91 keV, fitted with model widths 2.91, 2.5, 2.07 and 1.9 keV. The Target sample is not used.

Usage:
  python signal_width_check.py --pred final_project_predictions.npy --idx final_cohort_indices.npz
  python signal_width_check.py --pred ... --idx ... --toys 60 --true-sigma 2.0 --seed 1   # writes one toy file
The saved summary combines seeds 1-3 (60 toys each) for each true width.
"""
import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "signal_width")
MODELS = (2.91, 2.5, 2.07, 1.9)


def interpolate(peaks, hi):
    lo = peaks["A"]
    f = (2039.0 - lo["nominal"]) / (hi["nominal"] - lo["nominal"])
    return float(np.sqrt(lo["sigma"] ** 2 + f * (hi["sigma"] ** 2 - lo["sigma"] ** 2)))


def fits(pred, idx):
    import systematics_marginalized as M
    P = np.load(pred, allow_pickle=False); I = np.load(idx, allow_pickle=False)
    coh = [P[:, I[k]] for k in "ABC"]
    s, e = P[:, I["Target"]]; keep = s >= M.CUT
    n = np.r_[np.histogram(e[keep], M.EDGES)[0], (~keep).sum()]
    out = {}
    for sig in (2.91, 2.07, 1.88):
        m, logs = M.posterior(M.design(coh, 2039.05, sig, 0.9173), n)
        d = np.exp(logs - logs.max())
        out[f"{sig:.2f}"] = {"map": float(m[3]), "ul90": M.ul(d)}
        print(f"sigma {sig:.2f} keV: MAP {m[3]:.3f}, UL90 {M.ul(d):.3f}")
    return out


def marginalise(pred, idx, lo=1.88, hi=2.91, npts=9):
    """Posterior of theta_NLDBD with a flat prior on the width between the two interpolation extremes."""
    import systematics_marginalized as M
    P = np.load(pred, allow_pickle=False); I = np.load(idx, allow_pickle=False)
    coh = [P[:, I[k]] for k in "ABC"]
    s, e = P[:, I["Target"]]; keep = s >= M.CUT
    n = np.r_[np.histogram(e[keep], M.EDGES)[0], (~keep).sum()]
    sig = np.linspace(lo, hi, npts); L, maps = [], []
    for x in sig:
        m, logs = M.posterior(M.design(coh, 2039.05, x, 0.9173), n); L.append(logs); maps.append(float(m[3]))
    L = np.array(L); D = np.exp(L - L.max()); Z = np.trapezoid(D, M.GRID, axis=1)
    joint = D.sum(0)            # flat prior on sigma: each width weighted by its marginal likelihood
    out = {"sigma": sig.tolist(), "map": maps, "ul90": [M.ul(d) for d in D], "posterior_weight": (Z / Z.sum()).tolist(),
           "marginal_mode": float(M.GRID[joint.argmax()]), "marginal_ul90": M.ul(joint)}
    print(f"flat prior on sigma in [{lo}, {hi}] keV: mode {out['marginal_mode']:.2f}, UL90 {out['marginal_ul90']:.2f}; "
          f"posterior weight of sigma {out['posterior_weight'][0]:.3f} (narrow) to {out['posterior_weight'][-1]:.3f} (wide)")
    return out


def run_toys(ntoy, true_sigma, seed, pred, idx):
    sys.argv = [sys.argv[0], "0", "0", "0", pred, idx]
    import cut_choice_toys as T
    T.VARIANTS = {f"model sigma {s}": dict(sedges=[.875, 1.0001], w=5, sigma=s) for s in MODELS}
    res = T.run(ntoy, sigma_true=true_sigma, seed=seed)
    os.makedirs(os.path.join(OUT, "toys"), exist_ok=True)
    path = os.path.join(OUT, "toys", f"true{true_sigma}_seed{seed}.json")
    json.dump({nm: {str(N): v for N, v in d.items()} for nm, d in res.items()}, open(path, "w"))
    print("wrote", path)


def summarise_toys():
    summary = {}
    for true in sorted({os.path.basename(f).split("_")[0][4:] for f in glob.glob(os.path.join(OUT, "toys", "true*_seed*.json"))}):
        R = {}
        for f in sorted(glob.glob(os.path.join(OUT, "toys", f"true{true}_seed*.json"))):
            for nm, d in json.load(open(f)).items():
                for N, v in d.items():
                    R.setdefault(nm, {}).setdefault(int(N), []).extend(v)
        ref = R["model sigma 2.91"]; rows = {}
        for nm, d in R.items():
            rows[nm] = {}
            for N in sorted(d):
                v, b = np.array(d[N]), np.array(ref[N]); de = (v - N) ** 2 - (b - N) ** 2
                z = 0.0 if nm == "model sigma 2.91" else float(de.mean() / (de.std(ddof=1) / np.sqrt(len(de))))
                rows[nm][str(N)] = {"bias": round(float(v.mean() - N), 3), "rmse": round(float(np.sqrt(np.mean((v - N) ** 2))), 3),
                                    "paired_z_vs_2.91": round(z, 2)}
        summary[f"true sigma {true}"] = {"toys_per_cell": len(ref[0]), "models": rows}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default="final_project_predictions.npy"); ap.add_argument("--idx", default="final_cohort_indices.npz")
    ap.add_argument("--toys", type=int, default=0); ap.add_argument("--true-sigma", type=float, default=2.0); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.toys:
        run_toys(a.toys, a.true_sigma, a.seed, a.pred, a.idx); return
    peaks = json.load(open(os.path.join(HERE, "results", "steps1to5", "steps1to5.json")))["peaks"]
    widths = {"DEP-SEP (primary)": interpolate(peaks, peaks["B"]), "DEP-FEP": interpolate(peaks, peaks["C"])}
    print({k: round(v, 3) for k, v in widths.items()})
    out = {"sigma_2039_keV": widths, "fits": fits(a.pred, a.idx), "width_marginalised": marginalise(a.pred, a.idx),
           "toys": summarise_toys()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "signal_width.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
