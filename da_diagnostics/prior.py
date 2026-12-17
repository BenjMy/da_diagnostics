"""Is the prior centred on the truth, and how far can a finite ensemble mean be from it anyway?

A prior whose NOMINAL equals the truth is not necessarily centred: what the filter starts from is the SAMPLED ensemble.
  * bounded normal priors sampled as truncated normals move the mean (sigma = nominal, lower bound nominal/100: mean x ~1.29);
  * lognormal priors centred on the median have mean = nominal * exp(sigma^2 / 2);
  * one scalar prior for a layered truth is off-centre in every layer.
Even with a centred prior, the mean of N members is off by sigma/sqrt(N) (and by sigma/sqrt(N_eff) after a resampling collapse).

    sample_prior(sampling, mean, sigma, lo, hi, n)   draw like the usual DA perturbation codes (normal / truncated / lognormal / uniform)
    offset_in_sigma(x, truth, sigma, scale)         offset of the sample mean from the truth in prior sigmas ('log' or 'physical')
    prior_offset_row(...)                           one table row: nominal / mean / median / geometric mean over truth, offset, flag
    finite_n_offset(n)                              expected |offset| and 95 % bound of the mean of n draws, in sigmas
    finite_n_table(ns, n_effs)                      the same for several N and collapsed N_eff
Reading rule: an offset smaller than finite_n_offset(N)[1] cannot be seen in ONE run of N members; only the sampled prior can show it.
"""
import numpy as np
import pandas as pd


def sample_prior(sampling, mean, sigma, lo=None, hi=None, n=200_000, rng=None, lognormal_center='median'):
    """Draw n values: truncated normal when bounded (plain normal otherwise), lognormal centred on the median (default) or
    the mean (`sigma` in natural-log units), uniform with the same sd. sigma = 0 gives the clipped mean."""
    rng = np.random.default_rng(0) if rng is None else rng
    if sampling == 'lognormal':
        mu = np.log(mean) - (0.5 * sigma ** 2 if lognormal_center == 'mean' else 0.0)
        return rng.lognormal(mu, sigma, n)
    if sampling == 'uniform':
        h = np.sqrt(3.0) * sigma
        return rng.uniform(mean - h, mean + h, n)
    if sigma == 0:
        return np.full(n, float(np.clip(mean, -np.inf if lo is None else lo, np.inf if hi is None else hi)))
    a = -np.inf if lo is None else (lo - mean) / sigma
    b = np.inf if hi is None else (hi - mean) / sigma
    if a == -np.inf and b == np.inf:
        return rng.normal(mean, sigma, n)
    from scipy.stats import truncnorm
    return truncnorm(a, b, loc=mean, scale=sigma).rvs(n, random_state=rng)


def offset_in_sigma(x, truth, sigma=None, scale='physical'):
    """Offset of the mean of the draws x from the truth, in prior sigmas, on the scale the filter works on:
    'log' -> (mean(ln x) - ln truth) / sd(ln x); 'physical' -> (mean(x) - truth) / sigma (sd of x if sigma is None)."""
    x = np.asarray(x, float)
    if scale == 'log':
        lx = np.log(x)
        return float((lx.mean() - np.log(truth)) / lx.std())
    s = x.std() if sigma is None else sigma
    return float((x.mean() - truth) / s)


def prior_offset_row(name, truth, nominal, sigma, x, scale='physical', tol=0.2, **keys):
    """One row of a prior-centring table (extra keyword arguments are copied as columns, e.g. case, scenario, group)."""
    x = np.asarray(x, float)
    b = offset_in_sigma(x, truth, sigma, scale)
    geo = float(np.exp(np.log(x).mean())) if np.all(x > 0) else np.nan
    r = (lambda v: v / truth if truth else np.nan)
    return dict(**keys, param=name, truth=truth, nominal=nominal, sigma=sigma, scale=scale,
                nominal_over_truth=r(nominal), mean_over_truth=r(x.mean()), median_over_truth=r(np.median(x)),
                geomean_over_truth=r(geo), bias_sigma=b, flag=bool(abs(b) > tol))


def finite_n_offset(n):
    """Offset of the mean of n independent draws from the truth, in sigmas: (expected |offset|, 95 % bound)."""
    n = np.asarray(n, dtype=float)
    return np.sqrt(2.0 / np.pi) / np.sqrt(n), 1.96 / np.sqrt(n)


def finite_n_table(ns, n_effs=()):
    rows = [dict(kind='N (independent members)', n=int(n), expected_abs_sigma=finite_n_offset(n)[0],
                 bound95_sigma=finite_n_offset(n)[1]) for n in ns]
    rows += [dict(kind='N_eff / founders (collapsed)', n=int(n), expected_abs_sigma=finite_n_offset(n)[0],
                  bound95_sigma=finite_n_offset(n)[1]) for n in n_effs]
    return pd.DataFrame(rows)
