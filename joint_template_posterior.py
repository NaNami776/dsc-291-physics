"""Joint Bayesian fit of the pass spectrum and the rejected count, with free background templates.

Unlike systematics_marginalized.py, the Target data update the A/B/C template shapes and cut
acceptances (data-augmentation Gibbs sampler). Three configurations: templates fixed (must
reproduce the primary limit), A/B/C shapes and acceptances free, and signal mu, sigma and
efficiency free as well.

Run: python joint_template_posterior.py   (about 6 minutes, single thread; course arrays in the
repository directory, or --pred / --idx). Output: results/joint/joint_template_posterior.json.
All yields are pre-cut event counts.

Conditional on labels z, the Target likelihood is proportional to
  product_k exp(-theta_k) theta_k**(P_k+F_k) eps_k**P_k (1-eps_k)**F_k
            * product_i p_ki**z_ki .
Here P_k = sum_i z_ki and F_k is the allocation of the single rejected count.
The exponential simplifies because each 650-bin pass shape sums to one.
Calibration updates the Dirichlet/Beta parameters once. Every sweep adds the
CURRENT Target labels to those calibration parameters and replaces the shapes
and acceptances. Signal nuisances in the full fit have only their stated
priors and the Target likelihood. See run_chain() for the complete transition.
"""
import sys
sys.dont_write_bytecode = True
import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammainc, gammaln, ndtr, ndtri, xlogy
from scipy.stats import rankdata


EDGES = np.arange(0., 3255., 5.)
CUT, ALPHA, BETA = 0.875, 0.05, 0.5
MU, WIDTH, FIXED_EFF = 2039.05, 2.91, 0.9173
MU_SD, WIDTH_SD, EFF_MEAN, EFF_SD = 0.33, 0.31, 0.9144, 0.0432
AB_MEANS, AB_SDS = (1350., 770.), (100., 270.)
CONFIGS = ("fixed", "background_free", "all_free")
REGION = (EDGES[:-1] >= 2035) & (EDGES[1:] <= 2045)
DEFAULT_DATA = Path(__file__).resolve().parent


@dataclass
class Counts:
    cal_hist: np.ndarray       # 650 pass bins x 3 backgrounds
    cal_fail: np.ndarray       # 3 backgrounds
    target_hist: np.ndarray    # 650 pass bins
    target_fail: int

    @property
    def cal_pass(self):
        return self.cal_hist.sum(axis=0)


def load_counts(pred_path, idx_path):
    pred = np.load(pred_path, allow_pickle=False)
    if pred.ndim != 2 or pred.shape[0] != 2 or not np.isfinite(pred).all():
        raise ValueError("Expected finite score and energy rows in predictions")
    hist, fail, indices = [], [], []
    with np.load(idx_path, allow_pickle=False) as index:
        for name in ("A", "B", "C", "Target"):
            ids = index[name]
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or
                    (ids < 0).any() or (ids >= pred.shape[1]).any()):
                raise ValueError(f"Invalid {name} cohort indices")
            indices.append(ids)
            score, energy = pred[:, ids]
            if ((energy < EDGES[0]) | (energy > EDGES[-1])).any():
                raise ValueError(f"{name} contains events outside the fit range")
            passed = score >= CUT
            hist.append(np.histogram(energy[passed], EDGES)[0])
            fail.append(int((~passed).sum()))
    ids = np.concatenate(indices)
    if np.unique(ids).size != ids.size:
        raise ValueError("Expected disjoint cohorts with unique event indices")
    return Counts(np.column_stack(hist[:3]), np.array(fail[:3]), hist[3], fail[3])


def signal_shape(mu, width):
    # Use the small tail on each side so subtraction near CDF=1 loses no bins.
    tail = ndtr(-np.abs((EDGES - mu) / width))
    mass = np.abs(np.diff(tail))
    right = EDGES.searchsorted(mu)
    if 0 < right < EDGES.size:
        mass[right - 1] = 1. - tail[right - 1] - tail[right]
    return mass / mass.sum()


def signal_prior(rng):
    mu = rng.normal(MU, MU_SD)
    width = rng.normal(WIDTH, WIDTH_SD)
    while width <= 0:
        width = rng.normal(WIDTH, WIDTH_SD)
    eff = rng.normal(EFF_MEAN, EFF_SD)
    while not 0 < eff <= 1:
        eff = rng.normal(EFF_MEAN, EFF_SD)
    return mu, width, eff


def ab_yield(rng, n, mean, sd):
    """Exact draw on theta>=0: Gamma envelope from a tangent to the log prior."""
    var = sd * sd
    linear = 1. - mean / var
    mode = 2. * n / (linear + math.sqrt(linear * linear + 4. * n / var))
    scale = 1. / (1. + (mode - mean) / var)
    while True:
        x = rng.gamma(n + 1., scale)
        # Exact ratio to the envelope is exp(-(x-mode)^2/(2*var)).
        if rng.exponential() >= 0.5 * ((x - mode) / sd) ** 2:
            return x


def draw_shapes(rng, concentration):
    gamma = rng.standard_gamma(concentration)
    return gamma / gamma.sum(axis=0)


def fixed_design(data):
    alpha = data.cal_hist + ALPHA
    p = np.column_stack((alpha / alpha.sum(axis=0), signal_shape(MU, WIDTH)))
    eff = np.r_[data.cal_pass / (data.cal_pass + data.cal_fail), FIXED_EFF]
    return np.vstack((p * eff, 1. - eff))


def fixed_map(data):
    # Fit all four yields directly, independently of the allocation sampler.
    matrix = fixed_design(data)
    n = np.r_[data.target_hist, data.target_fail]
    scale = np.array([100., 100., 100., 1.])

    def objective(u):
        theta = u * scale
        lam = matrix @ theta
        if np.any(lam <= 0):
            return np.inf, np.zeros(4)
        pull = (theta[:2] - AB_MEANS) / AB_SDS
        value = theta.sum() - n @ np.log(lam) + 0.5 * pull @ pull
        grad = matrix.T @ (1. - n / lam)
        grad[:2] += pull / AB_SDS
        return value, grad * scale

    fit = minimize(objective, [13., 8., 9., 2.], jac=True, method="L-BFGS-B",
                   bounds=[(0., None)] * 4, options={"ftol": 1e-15, "gtol": 1e-9})
    if not fit.success:
        raise RuntimeError(fit.message)
    return (fit.x * scale).tolist()


def run_chain(data, config, seed, initial_offset, warmup, draws):
    rng = np.random.default_rng(seed)
    free_bg, free_sig = config != "fixed", config == "all_free"
    occupied = np.flatnonzero(data.target_hist)
    n = np.r_[data.target_hist[occupied], data.target_fail]
    alpha = data.cal_hist + ALPHA
    alpha_obs = alpha[occupied]
    posterior_alpha = alpha.copy()
    cal_pass, cal_fail = data.cal_pass, data.cal_fail
    beta_pass, beta_fail = cal_pass + BETA, cal_fail + BETA
    if free_bg:
        p = draw_shapes(rng, alpha)
        eps_bg = rng.beta(beta_pass, beta_fail)
    else:
        p = alpha / alpha.sum(axis=0)
        eps_bg = cal_pass / (cal_pass + cal_fail)
    mu, width, eps_sig = signal_prior(rng) if free_sig else (MU, WIDTH, FIXED_EFF)
    g = signal_shape(mu, width)[occupied]
    eff = np.r_[eps_bg, eps_sig]
    theta = np.array([1350. + 180. * initial_offset, 770. - 260. * initial_offset,
                      900. + 100. * initial_offset, 2. * np.exp(2. * initial_offset)])
    design = np.empty((len(n), 4))
    design[:-1, :3] = p[occupied] * eff[:3]
    design[:-1, 3] = g * eff[3]
    design[-1] = 1. - eff

    names = ["theta_A", "theta_B", "theta_C", "theta_S"]
    if free_bg:
        names += ["eps_A", "eps_B", "eps_C", "p_A_2035_2045", "p_B_2035_2045", "p_C_2035_2045"]
    if free_sig:
        names += ["mu_keV", "sigma_keV", "eps_S"]
    trace = np.empty((draws, len(names)))
    signal_labels = np.empty(draws, dtype=np.int32)
    accepted = 0
    for i in range(-warmup, draws):
        weights = design * theta
        z = rng.multinomial(n, weights / weights.sum(axis=1, keepdims=True))
        total = z.sum(axis=0)
        failed = z[-1]
        passed = total - failed
        for k in range(2):
            theta[k] = ab_yield(rng, total[k], AB_MEANS[k], AB_SDS[k])
        theta[2:] = rng.gamma(total[2:] + 1.)

        if free_bg:
            posterior_alpha[occupied] = alpha_obs + z[:-1, :3]
            p = draw_shapes(rng, posterior_alpha)
            eff[:3] = rng.beta(beta_pass + passed[:3], beta_fail + failed[:3])
            design[:-1, :3] = p[occupied] * eff[:3]
        if free_sig:
            # Independence Metropolis: the proposal equals the signal prior.
            # Only allocated Target events contribute to the likelihood ratio.
            new_mu, new_width, new_eff = signal_prior(rng)
            new_g = signal_shape(new_mu, new_width)[occupied]
            assigned = z[:-1, 3] > 0
            if np.all(new_g[assigned] > 0):
                log_ratio = (z[:-1, 3][assigned] @ (np.log(new_g[assigned]) - np.log(g[assigned]))
                             + passed[3] * (math.log(new_eff) - math.log(eff[3]))
                             + failed[3] * (math.log1p(-new_eff) - math.log1p(-eff[3])))
                if rng.exponential() > -log_ratio:
                    mu, width, eff[3], g = new_mu, new_width, new_eff, new_g
                    design[:-1, 3] = g * eff[3]
                    accepted += int(i >= 0)
        design[-1] = 1. - eff
        if i >= 0:
            trace[i, :4] = theta
            if free_bg:
                trace[i, 4:7] = eff[:3]
                trace[i, 7:10] = p[REGION].sum(axis=0)
            if free_sig:
                trace[i, 10:] = mu, width, eff[3]
            signal_labels[i] = total[3]
    return names, trace, signal_labels, accepted / draws if free_sig else None


def split_rhat(values):
    """Maximum of rank-normalized and folded rank-normalized split R-hat."""
    half = values.shape[1] // 2
    split = np.concatenate((values[:, :half], values[:, -half:]), axis=0)

    def ranked_rhat(x):
        z = ndtri((rankdata(x).reshape(x.shape) - 0.375) / (x.size + 0.25))
        within = z.var(axis=1, ddof=1).mean()
        if within == 0:
            raise ValueError("No within-chain variation in a monitored parameter")
        return float(np.sqrt((half - 1.) / half + z.mean(axis=1).var(ddof=1) / within))

    return max(ranked_rhat(split), ranked_rhat(np.abs(split - np.median(split))))


def signal_summary(labels):
    # Rao-Blackwellization: S | z ~ Gamma(1 + allocated signal count, rate=1).
    # Use these exact conditional distributions for density, quantiles and MCSE.
    freq = np.bincount(labels.ravel()) / labels.size
    counts = np.arange(len(freq))
    log_factorial = gammaln(counts + 1)

    def density(x):
        return float(freq @ np.exp(xlogy(counts, x) - x - log_factorial))

    def quantile(q, weights):
        def residual(x):
            return weights @ gammainc(counts + 1, x) - q
        hi = max(10., 2. * len(weights))
        while residual(hi) < 0:
            hi *= 2.
        return float(brentq(residual, 0., hi))

    # Each component is decreasing to the right of its integer mode.
    grid = np.linspace(0., counts[-1], max(2, 20 * counts[-1] + 1))
    f = np.array([density(x) for x in grid])
    candidates = [0., grid[-1]]
    for j in np.flatnonzero((f[1:-1] >= f[:-2]) & (f[1:-1] > f[2:])) + 1:
        result = minimize_scalar(lambda x: -density(x), bounds=grid[[j-1, j+1]], method="bounded")
        candidates.append(result.x)
    q16, median, q84, ul90 = [quantile(q, freq) for q in (0.16, 0.50, 0.84, 0.90)]
    # Non-overlapping batch means of conditional CDFs at pooled UL, within
    # each chain. Convert CDF error to quantile error by dividing by f(UL).
    per_chain = 20
    batch_size = labels.shape[1] // per_chain
    cdf_samples = gammainc(counts + 1, ul90)[labels[:, :batch_size * per_chain]]
    batches = cdf_samples.reshape(-1, batch_size).mean(axis=1)
    mcse = batches.std(ddof=1) / (np.sqrt(batches.size) * density(ul90))
    chain_uls = [quantile(0.9, np.bincount(c, minlength=len(freq)) / c.size) for c in labels]
    return dict(marginal_mode=float(max(candidates, key=density)), median=median,
                equal_tail_68=[q16, q84], ul90=ul90, ul90_mcse=float(mcse),
                batch_length=batch_size, total_batches=int(batches.size), chain_ul90=chain_uls)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred", type=Path, default=DEFAULT_DATA / "final_project_predictions.npy")
    parser.add_argument("--idx", type=Path, default=DEFAULT_DATA / "final_cohort_indices.npz")
    parser.add_argument("--seed", type=int, default=291)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2000, help="sweeps discarded per chain")
    parser.add_argument("--draws", type=int, default=24000, help="sweeps kept per chain")
    args = parser.parse_args()
    if args.chains < 2 or args.draws < 100 or args.warmup < 0 or args.seed < 0:
        parser.error("need >=2 chains, >=100 retained draws, nonnegative warmup and seed")
    t0 = perf_counter()
    data = load_counts(args.pred, args.idx)
    out = dict(
        inputs={k: {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for k, path in (("predictions", args.pred), ("cohort_indices", args.idx))},
        software={"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        sampler=dict(seed=args.seed, generator="PCG64", seed_sequence="[seed, zero-based config, zero-based chain]",
                     config_order=list(CONFIGS), chains=args.chains, warmup_per_chain=args.warmup,
                     retained_per_chain=args.draws, thinning=1, threads=1),
        model=dict(threshold_inclusive=CUT, bin_edges_keV=[0, 3250], bin_width_keV=5, n_bins=650,
                   likelihood="Independent Poisson per Target pass bin and one Poisson for all rejected events",
                   components=["A", "B", "C", "S"], yield_units="pre-cut events",
                   yield_priors="A,B nonnegative normals (1350,100), (770,270) [mean,sd]; C,S flat >=0",
                   background_dirichlet_per_bin=ALPHA, background_acceptance_beta=[BETA, BETA],
                   fixed_background="(h+alpha)/sum(h+alpha) for pass shapes; empirical pass fractions",
                   fixed_signal_mu_sigma_eff=[MU, WIDTH, FIXED_EFF],
                   free_signal_priors={"family": "independent normals [mean, sd]; sigma>0, 0<eff<=1",
                                       "mu_keV": [MU, MU_SD], "sigma_keV": [WIDTH, WIDTH_SD],
                                       "eff": [EFF_MEAN, EFF_SD]}),
        data=dict(cal_pass_ABC=data.cal_pass.tolist(), cal_fail_ABC=data.cal_fail.tolist(),
                  target_pass=int(data.target_hist.sum()), target_fail=data.target_fail,
                  occupied_target_pass_bins=int(np.count_nonzero(data.target_hist))),
        estimates=dict(signal="Mode and equal-tail quantiles of pooled Gamma(1+allocated S, rate=1) mixture",
                       mcse="Batch means of conditional CDF at UL90, divided by marginal density at UL90",
                       rhat="Rank-normalized folded split R-hat (maximum of rank and folded versions)"),
        fixed_joint_map_ABCS=fixed_map(data), results={})
    offsets = np.linspace(-1., 1., args.chains)
    for j, config in enumerate(CONFIGS):
        start = perf_counter()
        chains, label_chains, accept = [], [], []
        for c, offset in enumerate(offsets):
            names, trace, labels, acc = run_chain(data, config, [args.seed, j, c], offset,
                                                  args.warmup, args.draws)
            chains.append(trace)
            label_chains.append(labels)
            if acc is not None:
                accept.append(acc)
            print(f"{config} chain {c+1}/{args.chains} finished ({perf_counter()-start:.1f}s)", flush=True)
        traces = np.stack(chains)
        diagnostics = {name: split_rhat(traces[:, :, k]) for k, name in enumerate(names)}
        row = signal_summary(np.stack(label_chains))
        row.update(signal_rhat=diagnostics["theta_S"], rhat=diagnostics, max_monitored_rhat=max(diagnostics.values()),
                   posterior_means=dict(zip(names, traces.mean(axis=(0, 1)).tolist())),
                   raw_signal_ul90=float(np.quantile(traces[:, :, 3], 0.9)),
                   elapsed_seconds=perf_counter()-start)
        if accept:
            row["signal_prior_proposal_MH_acceptance_by_chain"] = accept
        out["results"][config] = row
    fixed = out["results"]["fixed"]
    out["fixed_ul90_check"] = dict(reference_laplace_grid=6.849, difference=fixed["ul90"]-6.849,
                                   difference_in_mcse=(fixed["ul90"]-6.849) / fixed["ul90_mcse"])
    out["elapsed_seconds"] = perf_counter() - t0
    out_path = Path(__file__).resolve().parent / "results" / "joint" / "joint_template_posterior.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print("\nmodel               mode   median    68% equal-tail       UL90     MCSE   R-hat(S)")
    for name, row in out["results"].items():
        lo, hi = row["equal_tail_68"]
        print(f"{name:18} {row['marginal_mode']:6.3f} {row['median']:7.3f}  [{lo:6.3f}, {hi:6.3f}]"
              f"  {row['ul90']:8.4f} {row['ul90_mcse']:8.4f}   {row['signal_rhat']:.5f}")
    print(f"Fixed joint MAP(S) {out['fixed_joint_map_ABCS'][3]:.4f}. Total {out['elapsed_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
