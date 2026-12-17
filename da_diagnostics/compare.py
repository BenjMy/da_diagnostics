"""Paired-seed comparison of variants: BETTER / WORSE / INCONCLUSIVE.

The rule (decide): a variant is BETTER (WORSE) than the base only if there are >= MIN_SEEDS seeds, the per-seed difference has the same
sign in EVERY seed, and the mean difference is larger than the seed-to-seed sd (and than `min_effect`, a negligible but consistent
difference is not a finding). Anything else is INCONCLUSIVE. Input: a long DataFrame with one row per (variant, seed[, scenario]).
"""
import numpy as np
import pandas as pd

MIN_SEEDS = 3


def coverage_nominal(nens, level=0.9):
    """Coverage of the 5-95 % band that a PERFECTLY calibrated ensemble of nens members reaches: level (nens-1)/(nens+1).
    N=16: 0.794, N=32: 0.845, N=64: 0.872 (checked on the synthetic twin truth, tests/test_hyp_framework.py)."""
    n = pd.to_numeric(nens, errors='coerce')
    return level * (n - 1) / (n + 1)


def lower_better(x, kind, target=None):
    """Transform a metric so that lower is better: 'lower' as is, 'higher' negated, 'closer' = |x - target|."""
    x = pd.to_numeric(x, errors='coerce')
    if kind == 'lower':
        return x
    if kind == 'higher':
        return -x
    assert kind == 'closer' and target is not None, f"unknown kind {kind!r}"
    return (x - target).abs()


def per_key(df, col, group_col, key=('scenario', 'seed')):
    """DataFrame [key] x group values of col (mean if a key repeats)."""
    return df.groupby(list(key) + [group_col])[col].mean().unstack(group_col)


def decide(diffs, min_seeds=MIN_SEEDS, min_effect=0.0):
    """diffs = per-seed (other - base) of a metric where lower is better. -> (verdict, mean, std, n).
    verdict: 'better' / 'worse' / 'inconclusive' (too few seeds, mixed signs, mean within the seed spread, or
    |mean| below min_effect: a consistent but negligible difference is not a finding)."""
    d = pd.Series(diffs).dropna().to_numpy(float)
    n = len(d)
    if n == 0:
        return 'inconclusive', np.nan, np.nan, 0
    mean, std = float(d.mean()), float(d.std(ddof=1)) if n > 1 else np.nan
    if n < min_seeds or not np.isfinite(std):
        return 'inconclusive', mean, std, n
    big = abs(mean) > std and abs(mean) >= min_effect
    if np.all(d < 0) and big:
        return 'better', mean, std, n
    if np.all(d > 0) and big:
        return 'worse', mean, std, n
    return 'inconclusive', mean, std, n


def compare(df, col, kind, group_col, base, other, target=None, key=('scenario', 'seed'), min_effect=0.0):
    """decide() on the per-seed difference other - base of `col` between two groups of rows."""
    if col not in df.columns or df.empty:
        return 'inconclusive', np.nan, np.nan, 0
    if isinstance(target, str):                                     # name of a column (e.g. 'cov_target': nominal coverage of that N)
        target = pd.to_numeric(df[target], errors='coerce')
    t = per_key(df.assign(**{col: lower_better(df[col], kind, target)}), col, group_col, key)
    if base not in t.columns or other not in t.columns:
        return 'inconclusive', np.nan, np.nan, 0
    return decide((t[other] - t[base]).dropna(), min_effect=min_effect)


def agg_table(df, by, cols):
    """mean, std, n over seeds of the available cols, per group."""
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return pd.DataFrame()
    g = df.groupby(by)
    out = g[cols].mean().add_suffix('_mean').join(g[cols].std(ddof=1).add_suffix('_std'))
    out['n_seeds'] = g['seed'].nunique()
    return out.reset_index()


def compact(tab, digits=3, strip_prefix=''):
    """agg_table output -> one 'mean +- std' cell per metric (readable in a terminal); keys and n_seeds stay as they are.
    strip_prefix: removed from the column names (e.g. a common 'sw_all_')."""
    if tab is None or tab.empty:
        return tab
    keys = [c for c in tab.columns if not c.endswith(('_mean', '_std'))]
    out = tab[keys].copy()
    for c in [c for c in tab.columns if c.endswith('_mean')]:
        b = c[:-5]
        sd = tab.get(b + '_std')
        short = b[len(strip_prefix):] if strip_prefix and b.startswith(strip_prefix) else b
        out[short] = [f'{m:.{digits}f}' + ('' if pd.isna(e) else f' +- {e:.{digits}f}') for m, e in zip(tab[c], sd if sd is not None else [np.nan] * len(tab))]
    cols = [c for c in out.columns if c != 'n_seeds'] + (['n_seeds'] if 'n_seeds' in out.columns else [])
    return out[cols]


def md_table(df, digits=3):
    if df is None or df.empty:
        return '(no data)'
    f = lambda v: f'{v:.{digits}f}' if isinstance(v, (float, np.floating)) else str(v)
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '---|' * len(df.columns)
    return head + '\n' + '\n'.join('| ' + ' | '.join(f(v) for v in r) + ' |' for r in df.itertuples(index=False))


def accept_within_spread(base, light, cols, keys=(), k=1.0, tol=0.0):
    """Is a cheaper setting as good as the baseline? base / light: one row per seed (and per key). For each key and score column,
    accepted when |mean_light - mean_base| <= max(k * std_base, tol), std over the baseline seeds (ddof=1, >= 2 seeds needed).
    Returns (all accepted, table: keys, column, base_mean, base_std, light_mean, diff, limit, ok)."""
    cols = [c for c in cols if c in base.columns and c in light.columns]
    if not cols:
        raise ValueError("none of the score columns is in both tables")
    keys = [c for c in keys if c in base.columns and c in light.columns]
    groups = base.groupby(keys, dropna=False) if keys else [((), base)]
    rows = []
    for key, gb in groups:
        key = key if isinstance(key, tuple) else (key,)
        gl = light
        for kname, kval in zip(keys, key):
            gl = gl[gl[kname] == kval]
        if not len(gl):
            continue
        for c in cols:
            b = gb[c].astype(float).dropna()
            lv = gl[c].astype(float).dropna()
            if len(b) < 2 or not len(lv):
                continue
            sd = float(b.std(ddof=1))
            diff = float(lv.mean() - b.mean())
            lim = max(k * sd, tol)
            rows.append(dict(zip(keys, key), column=c, base_mean=float(b.mean()), base_std=sd,
                             light_mean=float(lv.mean()), diff=diff, limit=lim, ok=bool(abs(diff) <= lim)))
    tab = pd.DataFrame(rows)
    if tab.empty:
        raise ValueError("no key of the lighter setting matches a baseline with >= 2 seeds")
    return bool(tab['ok'].all()), tab
