"""A complete Study with no simulator: the sequential linear-Gaussian twin of toy.run_sequential.

It shows what a study has to write (see examples/04_own_study.py), and it lets the tests run the whole framework.
A variant runs `filters` x seeds in-process; each run is scored against the truth AND against an open loop of the same
seed, and one row per run is appended to <variant>/scores.csv (the default Study.collect reads it).

Variant settings: filters (list of 'enkf' / 'pf'), nens, and any keyword of toy.run_sequential (inflation, jitter, ...).
Score columns: rmse, coverage, spread_skill, crps, skill_vs_ol, coverage_ol, spread_skill_ol, rmse_ol, cov_target,
final_founders (PF), da, seed, nens.
"""
import os

import pandas as pd

from ..compare import coverage_nominal
from ..pf import genealogy_ds
from ..scores import summarize_run
from ..toy import run_sequential
from .study import Study

TOY_KEYS = ('n_state', 'n_obs', 'n_cycles', 'sigma', 'model_sd', 'prior_sd', 'inflation', 'jitter', 'resample_frac')


class ToyStudy(Study):
    name = 'toy sequential twin'
    presets = {'quick': dict(nens=16, seeds=[1]), 'standard': dict(nens=32, seeds=[1, 2, 3])}

    def describe(self, o):
        return f"toy twin | seeds {o.seeds}"

    def plan(self, o, v, vdir):
        done = self._done(vdir)
        nens = v.nens or o.nens
        return [(self.run_name(da, nens, s), 'finished' if self.run_name(da, nens, s) in done else 'none')
                for da in v.settings.get('filters', ['enkf']) for s in o.seeds]

    @staticmethod
    def run_name(da, nens, seed):
        return f'{da}_N{nens}_s{seed}'

    @staticmethod
    def _done(vdir):
        p = os.path.join(vdir, 'scores.csv')
        return set(pd.read_csv(p)['run']) if os.path.isfile(p) else set()

    def run_variant(self, o, v, vdir):
        nens = v.nens or o.nens
        kw = {k: v.settings[k] for k in TOY_KEYS if k in v.settings}
        done = set() if o.force else self._done(vdir)
        rows = []
        for da in v.settings.get('filters', ['enkf']):
            for s in o.seeds:
                name = self.run_name(da, nens, s)
                if name in done:
                    continue
                ds, _truth, sc = run_sequential(da=da, n_ens=nens, seed=s, **kw)
                _, _, ol = run_sequential(da='none', n_ens=nens, seed=s, **{k: x for k, x in kw.items() if k not in ('inflation', 'jitter')})
                row = dict(run=name, da=da, seed=s, nens=nens, **summarize_run(sc, ol))
                row['cov_target'] = float(coverage_nominal(nens))
                if da == 'pf':
                    row['final_founders'] = genealogy_ds(ds)[1]['final_founders']
                rows.append(row)
        p = os.path.join(vdir, 'scores.csv')
        if rows:
            old = pd.read_csv(p) if os.path.isfile(p) and not o.force else pd.DataFrame()
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(p, index=False)
        return 0, '', []

    def collect(self, sdir):
        df = super().collect(sdir)
        if len(df):
            df['scenario'] = 'toy'
        return df
