"""Independent reproduction of the report's fixed-calibration pass+N fit.
Cross-check only; the main analysis is step6_fit.py / sync_inference.py.
"""
import argparse
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.special import ndtr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', default='final_project_predictions.npy')
    parser.add_argument('--indices', default='final_cohort_indices.npz')
    args = parser.parse_args()
    p = np.load(args.predictions, allow_pickle=False)
    if p.shape != (2, 35000) or not np.isfinite(p).all():
        raise ValueError('Expected a finite 2 x 35000 array')
    if np.any((p[0] < 0) | (p[0] > 1)) or np.any((p[1] < 0) | (p[1] > 3250)):
        raise ValueError('Scores or energies outside the analysis range')
    with np.load(args.indices, allow_pickle=False) as f:
        indices = {k: f[k] for k in ('A', 'B', 'C', 'Target')}
    for k, idx in indices.items():
        if idx.ndim != 1 or idx.dtype.kind not in 'iu' or np.any((idx < 0) | (idx >= p.shape[1])):
            raise ValueError(f'Invalid indices for {k}')
    all_indices = np.concatenate(list(indices.values()))
    if np.unique(all_indices).size != all_indices.size:
        raise ValueError('Cohorts must be disjoint with no duplicate indices')

    edges = np.arange(0, 3251, 5)
    efficiencies, templates = [], []
    histograms, rejected = {}, {}
    for k, idx in indices.items():
        score, energy = p[:, idx]
        keep = score >= 0.875
        histograms[k] = np.histogram(energy[keep], edges)[0]
        rejected[k] = int((~keep).sum())
        print(f'{k}: {keep.sum()}/{idx.size} pass ({keep.mean():.6f})')
        if k != 'Target':
            efficiencies.append(keep.mean())
            template = histograms[k] + 0.05
            templates.append(template / template.sum())
    # Fixed inputs from the report, not independently refitted calibration values.
    efficiencies = np.array(efficiencies + [0.9173])
    signal = np.diff(ndtr((edges - 2039.05) / 2.91))
    templates.append(signal / signal.sum())
    design = np.vstack([np.array(templates).T * efficiencies, 1 - efficiencies])
    counts = np.r_[histograms['Target'], rejected['Target']]
    prior = np.array([1350., 770., 0., 0.])
    precision = np.array([1 / 100**2, 1 / 270**2, 0., 0.])

    def objective(x):
        mu = np.maximum(design @ x, 1e-300)
        nlp = (mu - counts * np.log(mu)).sum() + 0.5 * (precision * (x - prior)**2).sum()
        gradient = design.T @ (1 - counts / mu) + precision * (x - prior)
        return nlp, gradient

    def optimize(fun, x0):
        result = minimize(fun, x0, jac=True, method='L-BFGS-B',
                          bounds=[(0, None)] * len(x0), options={'ftol': 1e-12, 'gtol': 1e-7, 'maxls': 50})
        if not result.success:
            raise RuntimeError(result.message)
        return result

    fit = optimize(objective, [1300., 800., 920., 2.])
    print('Pre-cut MAP [A, B, C, signal]:', fit.x)
    # Marginalize nuisance yields by Laplace approximation at each grid point.
    grid = np.linspace(0., 24., 241)
    logs, x0 = [], fit.x[:3]
    for s in grid:
        def conditional(x):
            value, gradient = objective(np.r_[x, s])
            return value, gradient[:3]
        r = optimize(conditional, x0)
        x0 = r.x
        mu = np.maximum(design @ np.r_[r.x, s], 1e-150)
        hessian = design[:, :3].T @ ((counts / mu**2)[:, None] * design[:, :3]) + np.diag(precision[:3])
        sign, logdet = np.linalg.slogdet(hessian)
        if sign <= 0:
            raise RuntimeError('Nuisance Hessian not positive definite')
        logs.append(-r.fun - 0.5 * logdet)
    density = np.exp(logs - np.max(logs))
    cdf = cumulative_trapezoid(density, grid, initial=0.)
    cdf /= cdf[-1]
    q16, median, q84, ul90, ul95 = np.interp([.16, .50, .84, .90, .95], cdf, grid)
    print(f'68% interval: [{q16:.3f}, {q84:.3f}]; median: {median:.3f}')
    print(f'90% credible upper limit: {ul90:.3f}; 95%: {ul95:.3f}')
    window = (edges[:-1] >= 2030) & (edges[1:] <= 2045)
    pred = design[:-1][window] * fit.x
    print('Signal-window observed:', histograms['Target'][window].sum())
    print('Signal-window expected background:', pred[:, :3].sum())
    print('Signal-window expected total:', pred.sum())


if __name__ == '__main__':
    main()
