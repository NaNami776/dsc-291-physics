"""Frequentist check of the DSC 291 pass spectrum and rejected-count model.

Profile-likelihood cross-check of the primary pass+N model: best fit and 68% interval,
one-sided 90% CL upper limit (asymptotic, checked with toys), local discovery
significance, and background-only expected limits. The Gaussian priors on A and B
are treated as auxiliary measurements.

Run from anywhere: python frequentist_crosscheck.py
The two course arrays are read from the repository directory. All signal and
background parameters are pre-cut means.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import ndtr
from scipy.stats import binomtest, chi2, norm


HERE = Path(__file__).resolve().parent
DATA = HERE
NAMES = ("A", "B", "C", "signal")
AUX = np.array([1350., 770.])
SD = np.array([100., 270.])
SCALE = np.array([100., 150., 80., 2.])
START = np.array([1300., 810., 915., 2.])
Z90 = norm.ppf(.90)
DELTA68 = chi2.ppf(.68, 1)


def read_design():
    prediction = np.load(DATA / "final_project_predictions.npy", allow_pickle=False)
    if prediction.shape != (2, 35000) or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction array")
    score, energy = prediction
    if not ((score >= 0) & (score <= 1) & (energy >= 0) & (energy <= 3250)).all():
        raise ValueError("Score or energy outside analysis range")
    with np.load(DATA / "final_cohort_indices.npz", allow_pickle=False) as f:
        cohorts = {key: f[key] for key in ("A", "B", "C", "Target")}
    for indices in cohorts.values():
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not indices.size
                or indices.min() < 0 or indices.max() >= score.size):
            raise ValueError("Invalid cohort indices")
    all_indices = np.concatenate(list(cohorts.values()))
    if np.unique(all_indices).size != all_indices.size:
        raise ValueError("Duplicate waveform index")

    edges = np.arange(0, 3251, 5)
    columns = []
    for key, indices in cohorts.items():
        passed = score[indices] >= .875
        histogram = np.histogram(energy[indices][passed], edges)[0]
        if key == "Target":
            counts = np.r_[histogram, (~passed).sum()]
        else:
            efficiency = passed.mean()
            template = histogram + .05
            columns.append(np.r_[efficiency * template / template.sum(), 1 - efficiency])
    signal = np.diff(ndtr((edges - 2039.05) / 2.91))
    columns.append(np.r_[.9173 * signal / signal.sum(), 1 - .9173])
    design = np.ascontiguousarray(np.column_stack(columns))
    np.testing.assert_allclose(design.sum(axis=0), 1., rtol=1e-13)
    return design, counts


class Experiment:
    """Exact extended Poisson NLL, up to a common data-dependent offset."""

    def __init__(self, design, counts, aux, reference=START):
        self.design = design
        self.aux = aux
        occupied = counts > 0
        self.counts = counts[occupied]
        self.rows = design[occupied] * SCALE
        self.total = design.sum(axis=0) * SCALE  # includes all empty bins
        self.reference = reference / SCALE
        self.base = self.rows @ self.reference

    def objective(self, scaled):
        delta = scaled - self.reference
        change = self.rows @ delta
        rate = self.base + change
        if np.any(rate <= 0):
            return np.inf, self.total.copy()
        pull = (scaled[:2] * SCALE[:2] - self.aux) / SD
        value = self.total @ delta - self.counts @ np.log1p(change / self.base) + .5 * (pull @ pull)
        gradient = self.total - (self.counts / rate) @ self.rows
        gradient[:2] += pull * (SCALE[:2] / SD)
        return value, gradient

    def fit(self, signal=None, start=START):
        initial = start.copy() / SCALE
        bounds = [(0., None)] * 4
        if signal is not None:
            initial[3] = signal / SCALE[3]
            bounds[3] = (initial[3], initial[3])
        res = minimize(self.objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"ftol": 2e-14, "gtol": 1e-8, "maxls": 50})
        # A line search can stop at roundoff. Verify the solution of this
        # convex problem directly with the projected first-order conditions.
        value, gradient = self.objective(res.x)
        grad = np.where(res.x > 1e-9, gradient, np.minimum(gradient, 0.))
        if signal is not None:
            grad[3] = 0.
        if not np.isfinite(value) or not np.all(np.abs(grad) <= 3e-5):
            raise RuntimeError(f"Fit failed: {res.message}, projected gradient {grad}")
        return res.x * SCALE, float(value)


class Profile:
    def __init__(self, design, counts, aux):
        self.experiment = Experiment(design, counts, aux)
        self.best, self.minimum = self.experiment.fit()
        self.null, self.null_nll = self.experiment.fit(0., self.best)
        self.q0 = max(0., 2 * (self.null_nll - self.minimum)) if self.best[3] > 0 else 0.
        self.asimov = None

    def lr(self, signal):
        _, value = self.experiment.fit(signal, self.best)
        return max(0., 2 * (value - self.minimum))

    def q_upper(self, signal):
        # Physical denominator (Cowan's tilde q_mu), zero for upward fluctuations.
        return self.lr(signal) if signal > self.best[3] else 0.

    def upper_z(self, signal):
        q = self.q_upper(signal)
        if q == 0:
            return 0.
        # Background Asimov reference with this dataset's null-profile nuisances.
        # Its auxiliary observations equal the generating A and B.
        if self.asimov is None:
            design = self.experiment.design
            self.asimov = Experiment(design, design @ self.null, self.null[:2], self.null)
        _, cost = self.asimov.fit(signal, self.null)
        qa = 2 * cost  # null NLL is exactly zero in this experiment
        if qa <= 0.:
            raise ArithmeticError(f"Nonpositive Asimov separation at signal {signal}")
        if q <= qa:
            return np.sqrt(q)
        return (q + qa) / (2 * np.sqrt(qa))

    def upper_z_at_zero_plus(self):
        if self.best[3] > 1e-8:
            return 0.
        # Right-hand limit at zero: profiled score / sqrt(efficient information).
        design = self.experiment.design
        info = design.T @ (design / (design @ self.null)[:, None])
        info[:2, :2] += np.diag(1 / SD**2)
        efficient = info[3, 3] - info[3, :3] @ np.linalg.solve(info[:3, :3], info[:3, 3])
        grad = self.experiment.objective(self.null / SCALE)[1][3] / SCALE[3]
        return max(0., grad / np.sqrt(efficient))

    def right_root(self, fn):
        low = self.best[3]
        high = low + 8.
        while fn(high) < 0:
            high = low + 2 * (high - low)
        return brentq(fn, low, high, xtol=2e-6)

    def upper_limit(self):
        # mu=0 is retained; a strong downward fluctuation can return [0,0].
        if self.best[3] == 0. and self.upper_z_at_zero_plus() >= Z90:
            return 0.
        def crossing(s):
            z = self.upper_z_at_zero_plus() if s == 0. else self.upper_z(s)
            return z - Z90
        return self.right_root(crossing)

    def interval68(self):
        def crossing(s):
            return self.lr(s) - DELTA68
        lower = brentq(crossing, 0., self.best[3]) if self.q0 > DELTA68 else 0.
        return [lower, self.right_root(crossing)]


def toy(rng, design, truth):
    counts = rng.poisson(design @ truth)
    aux = rng.normal(truth[:2], SD)
    return Profile(design, counts, aux)


def mc_fraction(hits, draws):
    ci = binomtest(hits, draws).proportion_ci(confidence_level=.95, method="wilson")
    p = hits / draws
    return {"hits": hits, "trials": draws, "fraction": p, "mc_se": np.sqrt(p*(1-p)/draws),
            "wilson95": [ci.low, ci.high]}


def calculate(args):
    design, counts = read_design()
    observed = Profile(design, counts, AUX)
    upper = observed.upper_limit()
    q_obs = observed.q_upper(upper)
    q0_obs = observed.q0
    truth_upper, _ = observed.experiment.fit(upper, observed.best)
    streams = np.random.SeedSequence(args.seed).spawn(2)
    null_rng, upper_rng = (np.random.default_rng(s) for s in streams)

    background_limits = []
    larger_q0 = 0
    larger_upper = 0
    reject_upper = 0
    for i in range(args.toys):
        null_toy = toy(null_rng, design, observed.null)
        larger_q0 += int(null_toy.q0 >= q0_obs)
        if i < args.expected_toys:
            background_limits.append(null_toy.upper_limit())
        endpoint_toy = toy(upper_rng, design, truth_upper)
        q = endpoint_toy.q_upper(upper)
        larger_upper += int(q >= q_obs)
        reject_upper += int(endpoint_toy.upper_z(upper) > Z90)
    p0 = mc_fraction(larger_q0, args.toys)
    p0["z"] = float(norm.isf(p0["fraction"]))
    band = np.quantile(background_limits, [.16, .50, .84])
    return {
        "model": {"parameters": list(NAMES), "unit": "pre-cut expected events",
                  "cut_inclusive": .875, "pass_energy_range_keV": [0, 3250], "bin_width_keV": 5,
                  "pseudocount_per_template_bin": .05, "signal_gaussian_keV": [2039.05, 2.91],
                  "efficiencies": (1 - design[-1]).tolist(), "target_pass": int(counts[:-1].sum()),
                  "target_rejected": int(counts[-1]), "auxiliary_observations_AB": AUX.tolist(),
                  "auxiliary_sd_AB": SD.tolist()},
        "inference": {"interval68": "two-sided bounded profile LR, chi2(1) 0.68 quantile",
                      "threshold68": DELTA68,
                      "upper90": "one-sided bounded tilde q_mu, plug-in background Asimov Wald tails, p_mu=0.10 (no CLs)",
                      "z90_squared": Z90**2, "q0": "local discovery test at fixed energy, half-chi-square(1) tail",
                      "toys": "independent Poisson categories and independent Gaussian auxiliary observations; fixed nuisance truths, templates and efficiencies",
                      "seed": args.seed, "rng": "NumPy PCG64, SeedSequence children 0 (null), 1 (upper)"},
        "observed": {"mle": dict(zip(NAMES, observed.best.tolist())), "signal_interval68": observed.interval68(),
                     "upper90": upper, "q_at_upper90": q_obs, "q0": q0_obs, "local_z_asym": np.sqrt(q0_obs),
                     "local_p_asym": norm.sf(np.sqrt(q0_obs)), "local_p_toy": p0},
        "upper_endpoint_check": {"generating_parameters": truth_upper.tolist(),
                                 "toy_tail_at_observed_q": mc_fraction(larger_upper, args.toys),
                                 "toy_rejection_at_nominal_10pct": mc_fraction(reject_upper, args.toys)},
        "background_only": {"generating_parameters": observed.null.tolist(),
                            "expected_limit_trials": len(background_limits),
                            "upper90_q16_median_q84": band.tolist(),
                            "zero_limits": background_limits.count(0.)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2912039)
    parser.add_argument("--toys", type=int, default=4000, help="trials per null and endpoint ensemble")
    parser.add_argument("--expected-toys", type=int, default=2000, help="null trials with a full upper-limit inversion")
    args = parser.parse_args()
    if not 500 <= args.expected_toys <= args.toys:
        parser.error("require 500 <= expected-toys <= toys")
    started = perf_counter()
    result = calculate(args)
    result["runtime_seconds"] = round(perf_counter() - started, 3)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    output = HERE / "results" / "frequentist" / "frequentist_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    o = result["observed"]
    print("Quantity                       Result (pre-cut events for yields)")
    print("A, B, C, signal MLE            " + ", ".join(f"{v:.3f}" for v in o["mle"].values()))
    lo, hi = o["signal_interval68"]
    print(f"Signal 68% profile interval    [{lo:.3f}, {hi:.3f}]")
    print(f"Observed 90% upper limit       {o['upper90']:.3f}")
    print(f"Discovery q0, asymptotic p/Z   {o['q0']:.3f}, {o['local_p_asym']:.4f} / {o['local_z_asym']:.3f}")
    p = o["local_p_toy"]
    print(f"Discovery toy p / Z            {p['fraction']:.4f} +/- {p['mc_se']:.4f} / {p['z']:.3f}")
    for key, label in [("toy_tail_at_observed_q", "Endpoint toy tail"),
                       ("toy_rejection_at_nominal_10pct", "Endpoint toy rejection")]:
        p = result["upper_endpoint_check"][key]
        print(f"{label:30s} {p['fraction']:.4f} +/- {p['mc_se']:.4f}")
    lo, med, hi = result["background_only"]["upper90_q16_median_q84"]
    print(f"Expected 90% UL (68% band)     {med:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"{output.name} written in {result['runtime_seconds']:.1f} s")


if __name__ == "__main__":
    main()
