"""Target-blind toy study of the score cut and binning.

Each toy splits A, B and C in half at random. One half builds the templates, the cut
acceptances and the signal score response (side-band-subtracted 1592 keV peak). The other
half supplies a pseudo-Target: background events drawn with yields A ~ N(1350, 100),
B ~ N(770, 270), C = 930 (Poisson), plus exactly N signal-like events with energies from
Gaussian(2039.05, sigma) and scores from the held-out 1592 keV peak. Every variant fits the
same pseudo-Target with the pass + rejected-count likelihood and the Gaussian priors on A, B
(MAP of theta_NLDBD). The real Target sample is never read.

Usage: python cut_choice_toys.py NTOY SIGMA_TRUE SEED PRED IDX   (writes toy_raw_seed<SEED>.json)
The saved summary combines seeds 1-4 with 60 toys each at SIGMA_TRUE = 2.91.
"""
import numpy as np, sys, json, itertools
from scipy.stats import norm
from scipy.optimize import minimize
P = np.load(sys.argv[4]); I = np.load(sys.argv[5])
DEP, EMAX = 1592.65, 3250.0

def dep_score_hist(score, energy, sedges):
    pk = np.abs(energy - DEP) < 4.5
    sb = (np.abs(energy - DEP) > 6) & (np.abs(energy - DEP) < 24)
    h = np.histogram(score[pk], sedges)[0] - np.histogram(score[sb], sedges)[0] * (9.0 / 36.0)
    return np.clip(h, 0, None)

def build(comp, sedges, w, sig_mu, sig_sigma, pc=0.05):
    """comp: dict k -> (score, energy). Returns design matrix (ncat x 4): P(category | component)."""
    eedges = np.arange(0, EMAX + w, w); cols = []
    for k in "ABC":
        s, e = comp[k]
        h = np.histogram2d(s, e, [sedges, eedges])[0] + pc
        rej = (s < sedges[0]).sum() + pc
        v = np.r_[h.ravel(), rej]; cols.append(v / v.sum())
    sA, eA = comp["A"]
    fs = dep_score_hist(sA, eA, np.r_[0.0, sedges]); fs = fs / fs.sum()
    g = np.diff(norm.cdf(eedges, sig_mu, sig_sigma)); g /= g.sum()
    cols.append(np.r_[np.outer(fs[1:], g).ravel(), fs[0]])
    return np.array(cols).T, eedges

def counts(score, energy, sedges, eedges):
    return np.r_[np.histogram2d(score, energy, [sedges, eedges])[0].ravel(), (score < sedges[0]).sum()]

def fit(M, n, use_rej=True, x0=(1300, 800, 900, 2)):
    if not use_rej: M, n = M[:-1], n[:-1]
    keep = M.sum(1) > 0; M, n = M[keep], n[keep]
    prior, prec = np.array([1350., 770, 0, 0]), np.array([1e-4, 1 / 270**2, 0, 0])
    def f(x):
        mu = np.maximum(M @ x, 1e-300)
        return (mu - n * np.log(mu)).sum() + .5 * (prec * (x - prior)**2).sum(), M.T @ (1 - n / mu) + prec * (x - prior)
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * 4, options=dict(ftol=1e-13, gtol=1e-8))
    return r.x

def variant_design(comp, v):
    return build(comp, np.array(v["sedges"]), v["w"], v.get("mu", 2039.05), v["sigma"])

VARIANTS = {
 "baseline cut.875 5keV s2.91":   dict(sedges=[.875, 1.0001], w=5, sigma=2.91),
 "2keV bins":                     dict(sedges=[.875, 1.0001], w=2, sigma=2.91),
 "3keV bins":                     dict(sedges=[.875, 1.0001], w=3, sigma=2.91),
 "cut 0.5":                       dict(sedges=[.5, 1.0001], w=5, sigma=2.91),
 "cut 0.7":                       dict(sedges=[.7, 1.0001], w=5, sigma=2.91),
 "cut 0.8":                       dict(sedges=[.8, 1.0001], w=5, sigma=2.91),
 "cut 0.9":                       dict(sedges=[.9, 1.0001], w=5, sigma=2.91),
 "2D score 2 bins (.5,.875)":     dict(sedges=[.5, .875, 1.0001], w=5, sigma=2.91),
}

def run(ntoy=200, Ns=(0, 2, 5, 10, 20), sigma_true=2.91, seed=0, names=None):
    rng = np.random.default_rng(seed); names = names or list(VARIANTS)
    res = {nm: {N: [] for N in Ns} for nm in names}
    fine = np.linspace(0, 1, 201)
    for t in range(ntoy):
        tmpl, pool = {}, {}
        for k in "ABC":
            idx = rng.permutation(I[k]); h = len(idx) // 2
            tmpl[k] = P[:, idx[:h]]; pool[k] = P[:, idx[h:]]
        designs = {nm: variant_design(tmpl, VARIANTS[nm]) for nm in names}
        fsig = dep_score_hist(pool["A"][0], pool["A"][1], fine); fsig /= fsig.sum()
        nb = [rng.poisson(max(rng.normal(1350, 100), 0)), rng.poisson(max(rng.normal(770, 270), 0)), rng.poisson(930)]
        bs = np.hstack([pool[k][:, rng.integers(0, pool[k].shape[1], m)] for k, m in zip("ABC", nb)])
        for N in Ns:
            b = rng.choice(200, N, p=fsig)
            ss = fine[b] + rng.random(N) / 200; se = rng.normal(2039.05, sigma_true, N)
            s, e = np.r_[bs[0], ss], np.r_[bs[1], se]
            for nm in names:
                M, ee = designs[nm]; v = VARIANTS[nm]
                x = fit(M, counts(s, e, np.array(v["sedges"]), ee), use_rej=not v.get("norej"))
                res[nm][N].append(float(x[3]))
    return res

if __name__ == "__main__":
    ntoy = int(sys.argv[1]); st = float(sys.argv[2]); seed = int(sys.argv[3])
    res = run(ntoy, sigma_true=st, seed=seed)
    json.dump({nm: {str(N): v for N, v in d.items()} for nm, d in res.items()}, open(f"toy_raw_seed{seed}.json", "w"))
