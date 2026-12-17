"""Particle-filter diagnostics: effective sample size and genealogy (inbreeding) of a resampling filter.

A resampling filter copies some members and drops others at each analysis. After a few cycles every member can descend
from one or two FOUNDERS (members of the first cycle): static parameters then come from two or three initial draws and the
ensemble spread is no longer an uncertainty. This module measures that from the states alone.

    n_eff(weights)                      1 / sum(w^2) of normalised weights
    parents_from_states(fc, an)         parent[j] = forecast member closest to analysed member j (exact copy without jitter)
    genealogy(cycles, frac)             per analysis cycle: founders left, founders ESS, distinct states, spread loss; verdict
    genealogy_ds(ds, frac)              same from the sequential contract (contract.from_cycles); uses `parent` when stored
    plot_genealogy(df, n, path)

`cycles` is a list of (cycle, forecast[n_state, N], analysis[n_state, N], is_analysis) tuples (a 5-tuple with a
`rejected` mask in 4th position is accepted too, for readers of pyCATHY's StateStore chunks).
Verdict INBREEDING when the final number of founders is <= frac x N.
Limits: two bit-identical forecast states make the parent ambiguous (counted in `ties`, lowest index taken). With state
jitter or an EnKF-type update the analysed state is not a copy: the nearest column is used and `match_err` shows how far
it is; pass the true parent indices (`parents=`) when the filter can store them.
"""
import numpy as np
import pandas as pd


def n_eff(weights, axis=-1):
    """Effective sample size 1 / sum(w^2) of weights normalised along `axis`."""
    w = np.asarray(weights, float)
    w = w / np.sum(w, axis=axis, keepdims=True)
    return 1.0 / np.sum(w ** 2, axis=axis)


def n_unique_columns(a, tol=0.0):
    """Number of distinct columns of a [n_state, N] (exact when tol = 0)."""
    a = np.asarray(a, float)
    if tol == 0:
        return np.unique(np.ascontiguousarray(a.T), axis=0).shape[0]
    keep = []
    for j in range(a.shape[1]):
        if not any(np.max(np.abs(a[:, j] - a[:, k])) <= tol for k in keep):
            keep.append(j)
    return len(keep)


def parents_from_states(forecast, analysis):
    """parent[j] = column of `forecast` closest (max-abs distance) to analysis[:, j]; also (max distance, number of ties)."""
    f, a = np.asarray(forecast, float), np.asarray(analysis, float)
    n = f.shape[1]
    d = np.empty((n, n))
    for j in range(n):
        d[j] = np.max(np.abs(f - a[:, [j]]), axis=0)
    par = d.argmin(axis=1)
    best = d[np.arange(n), par]
    ties = int(np.sum((d <= best[:, None] + 1e-12).sum(axis=1) > 1))
    return par, float(best.max()), ties


def _unpack(c):
    if len(c) == 5:                                   # (cycle, psi, analysis, rejected, is_analysis): StateStore chunks
        return c[0], c[1], c[2], c[4]
    return c[0], c[1], c[2], c[3]


def genealogy(cycles, frac=0.25, parents=None):
    """DataFrame (one row per cycle that has an analysis) and a verdict dict. parents: optional {cycle: parent indices}."""
    first = _unpack(cycles[0])
    n = np.asarray(first[1]).shape[1]
    founder = np.arange(n)                            # founder of each forecast member
    rows = []
    for c in cycles:
        cyc, fc, an, is_an = _unpack(c)
        if not is_an:
            continue
        fc, an = np.asarray(fc, float), np.asarray(an, float)
        if parents is not None and cyc in parents:
            par, err, ties = np.asarray(parents[cyc], int), 0.0, 0
        else:
            par, err, ties = parents_from_states(fc, an)
        founder = founder[par]                        # member j of the next cycle is the forward run of analysed member j
        cnt = np.bincount(founder, minlength=n) / n
        rows.append(dict(
            cycle=cyc, resampled=bool(np.any(par != np.arange(n))), n_unique_before=n_unique_columns(fc),
            n_unique_after=n_unique_columns(an), n_parents=len(np.unique(par)),
            max_offspring=int(np.bincount(par, minlength=n).max()), n_founders=int(np.count_nonzero(cnt)),
            founders_ess=float(1.0 / np.sum(cnt ** 2)), spread_before=float(np.nanmean(np.std(fc, axis=1))),
            spread_after=float(np.nanmean(np.std(an, axis=1))), match_err=err, ties=ties))
    df = pd.DataFrame(rows)
    final = int(df.n_founders.iloc[-1]) if len(df) else n
    verdict = dict(nens=n, n_analysis_cycles=len(df), resampled_cycles=int(df.resampled.sum()) if len(df) else 0,
                   final_founders=final, final_founders_ess=float(df.founders_ess.iloc[-1]) if len(df) else float(n),
                   inbreeding=bool(final <= frac * n))
    return df, verdict


def genealogy_ds(ds, frac=0.25):
    """genealogy() from the sequential layout of contract.from_cycles (uses ds['parent'] when present)."""
    cyc = np.asarray(ds['cycle'].values)
    f, a, isa = ds['forecast'].values, ds['analysis'].values, ds['is_analysis'].values
    cycles = [(cyc[k], f[k], a[k], bool(isa[k])) for k in range(len(cyc))]
    parents = {cyc[k]: ds['parent'].values[k] for k in range(len(cyc))} if 'parent' in ds else None
    df, v = genealogy(cycles, frac, parents)
    if 'weights' in ds and len(df):
        ne = n_eff(ds['weights'].values)
        df['n_eff'] = [float(ne[list(cyc).index(c)]) for c in df['cycle']]
    return df, v


def plot_genealogy(df, n, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(df.cycle, df.n_founders, 'o-', label='distinct founders')
    ax[0].plot(df.cycle, df.founders_ess, 's--', label='founders ESS')
    ax[0].plot(df.cycle, df.n_unique_after, '^:', label='distinct analysed states')
    if 'n_eff' in df:
        ax[0].plot(df.cycle, df.n_eff, 'x-', label='N_eff of the weights')
    ax[0].axhline(n, color='gray', lw=.5)
    ax[0].set(xlabel='cycle', ylabel='members', title='genealogy', ylim=(0, n * 1.05))
    ax[0].legend(fontsize=8)
    ax[1].plot(df.cycle, df.spread_before, 'o-', label='before analysis')
    ax[1].plot(df.cycle, df.spread_after, 's-', label='after analysis')
    ax[1].set(xlabel='cycle', ylabel='mean std of the state', title='spread')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
