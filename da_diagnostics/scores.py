"""Probabilistic scores of an ensemble against a reference (truth of a twin experiment, or independent data).

Array convention: ``ens`` is (time, member, node) and ``y`` is (time, node). NaN members (dead / rejected) are ignored.

    crps_ensemble      CRPS per (time, node)
    ensemble_scores    per time: rmse of the mean, bias, spread, spread/rmse, central-interval coverage, CRPS (node-averaged)
    summarize_run      one summary row (means over times >= t_from) + skill against an open loop matched BY TIME
    align_on_time      open-loop scores at the DA times (nearest instant within a tolerance, else NaN)
    split_means        mean of the per-time scores before / after a boundary (training vs held-out period)
    spread_skill_target  expected spread/rmse of a calibrated ensemble of N members, sqrt(N / (N + 1))

Reading rules (checked on a synthetic twin, see the tests):
  * a calibrated ensemble of N members reaches coverage ``compare.coverage_nominal(N)`` = 0.9 (N-1)/(N+1) of the 5-95 % band, not 0.9;
  * spread / rmse of the ensemble mean is sqrt(N/(N+1)) when the truth is exchangeable with the members;
  * when the truth is the CENTRE of the prior (unbiased twin open loop), spread / rmse is about sqrt(N) instead: too wide is expected.
"""
import numpy as np
import pandas as pd

SCORE_COLS = ('rmse', 'bias', 'spread', 'spread_skill', 'coverage', 'crps')


def crps_ensemble(ens, y):
    """CRPS of an ensemble (member axis 1), NaN members ignored: mean|x-y| - 0.5 E|X-X'| (sorted form)."""
    x = np.sort(np.asarray(ens, float), axis=1)             # NaN last
    y = np.asarray(y, float)
    m = np.sum(~np.isnan(x), axis=1)                         # members per (t, node)
    t1 = np.nansum(np.abs(x - y[:, None, :]), axis=1) / m
    i = np.arange(1, x.shape[1] + 1)[None, :, None]
    t2 = np.nansum((2 * i - m[:, None, :] - 1) * x, axis=1) / m ** 2
    return t1 - t2


def ensemble_scores(ens, y, lo=0.05, hi=0.95, index=None):
    """Per time: rmse of the ensemble mean, bias, spread (rms of the member sd), spread/rmse, coverage of the [lo, hi]
    interval and CRPS, all averaged over nodes. DataFrame indexed by `index` (e.g. time in hours) or the time position."""
    ens, y = np.asarray(ens, float), np.asarray(y, float)
    if ens.ndim != 3 or y.shape != (ens.shape[0], ens.shape[2]):
        raise ValueError(f"ens must be (time, member, node) and y (time, node), got {ens.shape} and {y.shape}")
    mean = np.nanmean(ens, axis=1)
    err = mean - y
    sd = np.nanstd(ens, axis=1, ddof=1)
    q_lo, q_hi = np.nanquantile(ens, lo, axis=1), np.nanquantile(ens, hi, axis=1)
    rmse = np.sqrt(np.nanmean(err ** 2, axis=1))
    spread = np.sqrt(np.nanmean(sd ** 2, axis=1))
    out = pd.DataFrame(dict(rmse=rmse, bias=np.nanmean(err, axis=1), spread=spread,
                            spread_skill=spread / np.where(rmse > 0, rmse, np.nan),
                            coverage=np.nanmean((y >= q_lo) & (y <= q_hi), axis=1),
                            crps=np.nanmean(crps_ensemble(ens, y), axis=1)))
    if index is not None:
        out.index = pd.Index(np.asarray(index, float))
    return out


def spread_skill_target(nens):
    """spread / rmse of the ensemble mean for a calibrated ensemble of nens members (truth exchangeable with them)."""
    n = np.asarray(nens, float)
    return np.sqrt(n / (n + 1.0))


def align_on_time(sc_ol, t_target, tol=0.01):
    """Per-time scores of the open loop at the times of t_target (nearest instant within tol, else NaN).

    The open loop is a separate run with its own number of cycles (finished, crashed or still running), so it must be
    matched by time, never by position."""
    s = sc_ol.sort_index()
    return s.reindex(pd.Index(np.asarray(t_target, float)), method='nearest', tolerance=tol)


def summarize_run(sc_da, sc_ol=None, t_from=None, t=None, tol=0.01):
    """One row of a summary table from per-time scores (mean over times >= t_from).

    sc_da / sc_ol are indexed by time. The open loop is matched to the DA times (align_on_time): DA times without an
    open-loop value at the same instant are left out of rmse_ol (NaN-mean). Adds the calibration of the open loop itself
    (coverage_ol, spread_skill_ol, crps_ol) and skill_vs_ol = 1 - rmse / rmse_ol."""
    sel = np.ones(len(sc_da), bool) if t_from is None else np.asarray(t) >= t_from
    row = {k: float(sc_da[k][sel].mean()) for k in ('rmse', 'bias', 'spread_skill', 'coverage', 'crps')}
    row['rmse_final'] = float(sc_da['rmse'].iloc[-1])
    if sc_ol is not None:
        t_da = sc_da.index.values if t is None else np.asarray(t)
        ol_all = align_on_time(sc_ol, t_da, tol)
        ol = ol_all['rmse'].to_numpy()[sel]
        row['rmse_ol'] = float(np.nanmean(ol)) if np.isfinite(ol).any() else np.nan
        row['skill_vs_ol'] = 1.0 - row['rmse'] / row['rmse_ol'] if row['rmse_ol'] > 0 else np.nan
        for k in ('coverage', 'spread_skill', 'crps'):
            v = ol_all[k].to_numpy()[sel]
            row[f'{k}_ol'] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    return row


def split_means(sc, boundary, cols=('rmse', 'coverage', 'crps', 'spread_skill')):
    """Mean of the per-time scores (DataFrame indexed by time) before / after the boundary: {col_train, col_val}."""
    t = np.asarray(sc.index, float)
    out = {}
    for k in cols:
        out[f'{k}_train'] = float(sc[k][t < boundary].mean()) if (t < boundary).any() else np.nan
        out[f'{k}_val'] = float(sc[k][t >= boundary].mean()) if (t >= boundary).any() else np.nan
    return out
