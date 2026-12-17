"""Generic hypotheses. Subclass one, set its attributes (and `variants`), and it gives the verdict, table and figure.

A metric is a tuple (column, kind, target, label): kind 'lower' / 'higher' is better, or 'closer' to target (a number or
the name of a column, e.g. 'cov_target' = the nominal coverage of each run's N). The label's text before ' (' is used in
the verdict lines.

    Pairwise             A vs B on one column (filter EnKF vs PF, prior layer vs scalar...), per value of `split_col`
    VsBaseline           many variants vs one baseline (remedies of a collapse: N, inflation, jitter, localisation...)
    Ladder               ordered levels (more and more parameters updated): the first level that clearly loses
    CentredPriorCalibratedOpenLoop   static prior-centring table + open-loop calibration (truth = prior centre)
"""
import os

import numpy as np
import pandas as pd

from ..compare import MIN_SEEDS, agg_table, compare
from .base import Hypothesis, diff_text, item, raw_diff, short
from .framework import plot_groups


def _metrics_plot(metrics):
    return [dict(col=c, label=lab, target=t) for c, _, t, lab in metrics]


class Pairwise(Hypothesis):
    """Is `other` better than `base` (values of `group_col`)? One verdict per value of `split_col` (None: one overall).
    The overall verdict is the winner on the `primary` metric (the first one by default)."""
    group_col = 'da'
    base, other = 'enkf', 'pf'
    split_col = 'scenario'
    metrics = []
    primary = None
    table_extra = []
    plot_name = 'plot_pairwise.png'
    plot_metrics = None                          # metrics of the figure (default: metrics)

    def _primary(self):
        return self.primary or self.metrics[0][0]

    def verdict(self, df, o, rdir):
        items, prim = [], []
        splits = sorted(df[self.split_col].unique()) if (len(df) and self.split_col) else ([None] if len(df) else [])
        for sp in splits:
            d = df if sp is None else df[df[self.split_col] == sp]
            for col, kind, target, label in self.metrics:
                res, _, _, n = compare(d, col, kind, self.group_col, self.base, self.other, target)
                m, s, k = raw_diff(d, col, self.group_col, self.base, self.other)
                win = {'better': self.other, 'worse': self.base}.get(res, 'INCONCLUSIVE')
                items.append(item(f'{sp}: {label}' if sp is not None else label, win,
                                  f"({self.other} - {self.base}: {diff_text(m, s, k)})"))
                if col == self._primary():
                    prim.append(f"{sp}: {win}" if sp is not None else win)
        lab = short([m[3] for m in self.metrics if m[0] == self._primary()][0])
        return dict(overall=('; '.join(prim) + f' (on {lab})') if prim else 'INCONCLUSIVE: no scored runs yet', items=items)

    def table(self, df):
        by = ([self.split_col] if self.split_col else []) + [self.group_col]
        return agg_table(df, by, [m[0] for m in self.metrics] + list(self.table_extra))

    def plot(self, df, o, rdir):
        if df.empty:
            return []
        multi = self.split_col and df[self.split_col].nunique() > 1
        fr = df.assign(group=df[self.split_col].astype(str) + ':' + df[self.group_col].astype(str) if multi else df[self.group_col])
        return [plot_groups(fr, _metrics_plot(self.plot_metrics or self.metrics), os.path.join(rdir, self.plot_name),
                            f'H{self.id} {self.title} (one point per seed, bar = mean)')]


class VsBaseline(Hypothesis):
    """Every variant against `baseline` (values of `group_col`), per value of `split_col`. A variant is a candidate when it is
    BETTER on the primary metric and not WORSE on the `guard` metric (e.g. skill against the open loop)."""
    group_col = 'variant'
    baseline = 'baseline'
    split_col = 'da'
    metrics = []
    primary = None
    guard = None
    min_effect = {}                              # {column: smallest difference that can be called a finding}
    table_extra = []
    plot_name = 'plot_vs_baseline.png'
    plot_metrics = None

    def verdict(self, df, o, rdir):
        items, cands = [], []
        if df.empty or self.baseline not in set(df[self.group_col]):
            return dict(overall='INCONCLUSIVE: no scored baseline yet', items=[])
        primary = self.primary or self.metrics[0][0]
        for var in [v for v in dict.fromkeys(df[self.group_col]) if v != self.baseline]:
            for sp in sorted(df.loc[df[self.group_col] == var, self.split_col].unique()):
                d = df[(df[self.split_col] == sp) & df[self.group_col].isin([self.baseline, var])]
                res = {col: compare(d, col, kind, self.group_col, self.baseline, var, t, min_effect=self.min_effect.get(col, 0.0))
                       for col, kind, t, _ in self.metrics}
                prim = res[primary][0]
                lost = self.guard is not None and res[self.guard][0] == 'worse'
                parts = []
                for col, _, _, lab in self.metrics:
                    m, s, k = raw_diff(d, col, self.group_col, self.baseline, var)
                    parts.append(f"{short(lab)} {m:+.3g}" if k else f"{short(lab)} n/a")
                verdict = {'better': 'BETTER', 'worse': 'WORSE'}.get(prim, 'INCONCLUSIVE')
                items.append(item(f'{var} ({sp})', verdict + (' (loses skill)' if lost else ''),
                                  f"vs {self.baseline}: {', '.join(parts)}; n={res[primary][3]}"))
                if prim == 'better' and not lost:
                    cands.append(f'{var} ({sp})')
        lab = short([m[3] for m in self.metrics if m[0] == primary][0])
        overall = ('candidates: ' + ', '.join(cands)) if cands else f'no variant clearly better than the {self.baseline} (on {lab}, seed rule)'
        return dict(overall=overall, items=items)

    def table(self, df):
        return agg_table(df, [self.group_col, self.split_col], [m[0] for m in self.metrics] + list(self.table_extra))

    def plot(self, df, o, rdir):
        if df.empty:
            return []
        fr = df.assign(group=df[self.group_col].astype(str) + ':' + df[self.split_col].astype(str))
        return [plot_groups(fr, _metrics_plot(self.plot_metrics or self.metrics), os.path.join(rdir, self.plot_name),
                            f'H{self.id} {self.title} (one point per seed, bar = mean)')]


class Ladder(Hypothesis):
    """Ordered levels of `level_col` (e.g. scenarios with more and more updated parameters). For each value of `split_col`,
    every level is compared with the previous one on the primary metric (seed rule, key = seed only); the first level that
    is clearly WORSE is reported. Levels without runs are skipped."""
    level_col = 'scenario'
    split_col = 'da'
    levels = []
    metrics = []
    primary = None
    min_effect = 0.0
    table_extra = []
    plot_name = 'plot_ladder.png'
    plot_metrics = None

    def order(self, df, o):
        present = set(df[self.level_col])
        return [s for s in self.levels if s in present] + sorted(present - set(self.levels))

    def verdict(self, df, o, rdir):
        if df.empty:
            return dict(overall='INCONCLUSIVE: no scored runs yet', items=[])
        primary = self.primary or self.metrics[0]
        col, kind, target = primary[:3]
        order = self.order(df, o)
        items, breaks = [], []
        for sp in sorted(df[self.split_col].unique()):
            d = df[df[self.split_col] == sp]
            hit = None
            for prev, cur in zip(order[:-1], order[1:]):
                dd = d[d[self.level_col].isin([prev, cur])]
                res, _, _, n = compare(dd, col, kind, self.level_col, prev, cur, target, key=('seed',), min_effect=self.min_effect)
                parts = []
                for c, _, _, lab in self.metrics:
                    m, _s, k = raw_diff(dd, c, self.level_col, prev, cur, key=('seed',))
                    parts.append(f"{short(lab)} {m:+.3g}" if k else f"{short(lab)} n/a")
                verdict = {'worse': 'WORSE', 'better': 'BETTER'}.get(res, 'INCONCLUSIVE') if n else 'NOT RUN'
                items.append(item(f'{cur} vs {prev} ({sp})', verdict, f"{', '.join(parts)}; n={n}"))
                if res == 'worse' and hit is None:
                    hit = cur
            breaks.append(f"{sp}: " + (f"first clear loss at {hit}" if hit else 'no rung clearly worse than the previous one'))
        return dict(overall='; '.join(breaks) + f' ({short(primary[3])}, seed rule; missing rungs are skipped)', items=items)

    def _rank(self):
        return {s: i for i, s in enumerate(self.levels)}

    def table(self, df):
        t = agg_table(df, [self.level_col, self.split_col], [m[0] for m in self.metrics] + list(self.table_extra))
        if t.empty:
            return t
        rank = self._rank()
        return t.sort_values([self.split_col, self.level_col],
                             key=lambda c: c.map(rank).fillna(99) if c.name == self.level_col else c).reset_index(drop=True)

    def plot(self, df, o, rdir):
        if df.empty:
            return []
        fr = df.assign(group=df[self.level_col].astype(str) + ':' + df[self.split_col].astype(str),
                       _r=df[self.level_col].map(self._rank()).fillna(99)).sort_values([self.split_col, '_r'])
        return [plot_groups(fr, _metrics_plot(self.plot_metrics or self.metrics), os.path.join(rdir, self.plot_name),
                            f'H{self.id} {self.title} (one point per seed, bar = mean)')]


class CentredPriorCalibratedOpenLoop(Hypothesis):
    """Two checks of an 'unbiased' twin set-up.
    static: the prior table `prior_bias.csv` in the report folder (columns param, group, bias_sigma; see prior.prior_offset_row),
            written by a static command of the study: every |bias_sigma| <= prior_tol_sigma;
    dynamic: the open loop covers the truth: coverage >= nominal - ol_coverage_tol, spread/RMSE >= ol_spread_skill_frac * sqrt(N)
             (the truth is the prior CENTRE, not a draw: only the sampling noise of the mean is left, so a wide ensemble is fine).
    Columns read: `prefix` + coverage_ol / spread_skill_ol (and the DA columns for context), cov_target, nens, seed, scenario, da."""
    prefix = ''
    prior_tol_sigma = 0.2
    ol_coverage_tol = 0.05
    ol_spread_skill_frac = 0.5
    prior_csv = 'prior_bias.csv'

    def _static(self, rdir):
        p = os.path.join(rdir, self.prior_csv)
        if not os.path.isfile(p):
            return item('static prior check', 'INCONCLUSIVE', f'({self.prior_csv} missing: run the hypothesis first)')
        d = pd.read_csv(p)
        if {'param', 'group'} <= set(d.columns):                   # the same prior can appear in several scenarios
            d = d.drop_duplicates(['param', 'group'])
        if 'bias_sigma' not in d.columns:
            return item('static prior check', 'INCONCLUSIVE', f'(no bias_sigma column in {p})')
        b = d['bias_sigma'].abs()
        worst = d.loc[b.idxmax()] if len(d) else None
        tol = self.prior_tol_sigma
        bad = d[b > tol]
        grp = (lambda g: '' if pd.isna(g) else f"[{int(g)}]") if 'group' in d.columns else (lambda g: '')
        label = (str(worst['param']) + grp(worst.get('group', np.nan))) if worst is not None else ''
        if len(bad):
            return item('static prior check', 'FAIL', f"{len(bad)} of {len(d)} entries off-centre by more than {tol} sigma (largest {b.max():.3f}: {label})")
        return item('static prior check', 'PASS', f"largest |offset| {b.max():.3f} sigma ({label}) <= {tol}; noise floor of one N=32 run is about 0.35 sigma")

    def _dynamic(self, df):
        need = [self.prefix + 'coverage_ol', self.prefix + 'spread_skill_ol']
        if df.empty:
            return item('open-loop calibration', 'INCONCLUSIVE', '(no scored runs yet)')
        if any(c not in df.columns for c in need):
            return item('open-loop calibration', 'INCONCLUSIVE',
                        '(the scores have no open-loop calibration columns: rerun, finished runs are only re-scored)')
        ol = df.drop_duplicates(['scenario', 'seed']) if 'scenario' in df.columns else df.drop_duplicates(['seed'])
        cov, ss, n = ol[need[0]].mean(), ol[need[1]].mean(), ol['seed'].nunique()
        nom = float(ol['cov_target'].mean()) if 'cov_target' in ol.columns else 0.9
        N = float(ol['nens'].mean()) if 'nens' in ol.columns else np.nan
        exp_ss = float(np.sqrt(N)) if np.isfinite(N) else np.nan
        lo_ss = self.ol_spread_skill_frac * exp_ss
        why = []
        if cov < nom - self.ol_coverage_tol:
            why.append(f"coverage {cov:.3f} < nominal {nom:.3f} - {self.ol_coverage_tol} (truth not covered: too narrow or biased)")
        if np.isfinite(lo_ss) and ss < lo_ss:
            why.append(f"spread/RMSE {ss:.3f} < {lo_ss:.2f} = {self.ol_spread_skill_frac} sqrt(N) (error of the mean above sampling noise: too narrow or biased)")
        note = '' if n >= MIN_SEEDS else f" (indicative: {n} < {MIN_SEEDS} seeds)"
        return item('open-loop calibration', ('PASS' if not why else 'FAIL') + note,
                    f"coverage {cov:.3f} (nominal {nom:.3f}; above it is expected: truth = prior centre), "
                    f"spread/RMSE {ss:.3f} (expected about sqrt(N) = {exp_ss:.2f}), n seeds {n}" + ('' if not why else '; ' + '; '.join(why)))

    def verdict(self, df, o, rdir):
        s, d = self._static(rdir), self._dynamic(df)
        items = [s, d]
        if len(df) and 'da' in df.columns and self.prefix + 'coverage' in df.columns:
            for da, g in df.groupby('da'):
                items.append(item(f'{da} coverage (context)', 'INFO',
                                  f"{g[self.prefix + 'coverage'].mean():.3f}, spread/RMSE {g[self.prefix + 'spread_skill'].mean():.3f}"))
        v = [s['verdict'].split()[0], d['verdict'].split()[0]]
        overall = ('PASS: prior centred and open loop calibrated' if v == ['PASS', 'PASS'] else
                   'FAIL: ' + ', '.join(i['item'] for i in (s, d) if i['verdict'].startswith('FAIL')) if 'FAIL' in v else
                   'INCONCLUSIVE: ' + ', '.join(i['item'] for i in (s, d) if i['verdict'].startswith('INCONCLUSIVE')))
        return dict(overall=overall, items=items)

    def table(self, df):
        P = self.prefix
        return agg_table(df, [c for c in ('scenario', 'da') if c in df.columns],
                         [P + c for c in ('coverage', 'spread_skill', 'crps', 'skill_vs_ol')] + [P + c + '_ol' for c in ('coverage', 'spread_skill', 'rmse')])

    def plot(self, df, o, rdir):
        P, out = self.prefix, []
        if len(df):
            ol = (df.drop_duplicates(['scenario', 'seed']) if 'scenario' in df.columns else df.drop_duplicates(['seed'])).assign(group='open loop')
            out.append(plot_groups(ol, [dict(col=P + 'coverage_ol', label='open-loop 90 % coverage', target='cov_target'),
                                        dict(col=P + 'spread_skill_ol', label='open-loop spread / RMSE', target=1.0),
                                        dict(col=P + 'rmse_ol', label='open-loop RMSE', target=None)],
                                   os.path.join(rdir, 'plot_open_loop_calibration.png'), f'H{self.id} open loop, unbiased prior'))
            if 'da' in df.columns:
                out.append(plot_groups(df.assign(group=df['da']), [dict(col=P + 'coverage', label='DA 90 % coverage', target='cov_target'),
                                                                  dict(col=P + 'spread_skill', label='DA spread / RMSE', target=1.0),
                                                                  dict(col=P + 'skill_vs_ol', label='skill vs open loop', target=0.0)],
                                       os.path.join(rdir, 'plot_da_calibration.png'), f'H{self.id} DA runs, unbiased prior'))
        out += self._plot_offsets(rdir)
        return out

    def _plot_offsets(self, rdir):
        p = os.path.join(rdir, self.prior_csv)
        if not os.path.isfile(p):
            return []
        d = pd.read_csv(p)
        if {'param', 'group'} <= set(d.columns):
            d = d.drop_duplicates(['param', 'group'])
        if 'bias_sigma' not in d.columns or d.empty:
            return []
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        lab = d['param'].astype(str) + (d['group'].map(lambda g: '' if pd.isna(g) else f'[{int(g)}]') if 'group' in d.columns else '')
        fig, ax = plt.subplots(figsize=(6, 0.28 * len(d) + 1.2))
        ax.barh(lab, d['bias_sigma'])
        ax.axvspan(-self.prior_tol_sigma, self.prior_tol_sigma, color='gray', alpha=0.2)
        ax.set_xlabel('offset of the sampled prior mean / prior sigma')
        ax.set_title(f'H{self.id} static prior check (gray = tolerance)', fontsize=10)
        fig.tight_layout()
        out = os.path.join(rdir, 'plot_prior_offsets.png')
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return [out]
