"""Building blocks of a hypothesis: Variant, Hypothesis, verdict items, paired differences."""
import os

import numpy as np

from ..compare import per_key


class Variant:
    """One setting to run (scenarios x filters x seeds, with one thing changed). The library only uses name, label, note,
    unverified and nens; every other keyword is kept in `settings` (and readable as an attribute) for the study to interpret."""

    def __init__(self, name, label=None, note='', unverified=False, nens=None, **settings):
        assert name and os.sep not in name, f"bad variant name {name!r}"
        self.name, self.label, self.note, self.unverified, self.nens = name, label or name, note, unverified, nens
        self.settings = settings

    def __getattr__(self, k):                        # only called when normal lookup fails
        s = self.__dict__.get('settings', {})
        if k in s:
            return s[k]
        raise AttributeError(k)

    def __repr__(self):
        return f"Variant({self.name!r}, {self.settings})"


class Hypothesis:
    """One question tested by a few variants compared per seed. Subclass it (or a template of `templates.py`)."""
    id = 0
    slug = ''
    title = ''
    question = ''
    default_scenarios = []

    def variants(self, o):
        raise NotImplementedError

    def static_commands(self, o, rdir):          # [(name, argv, csv)] checks that need no simulation
        return []

    def verdict(self, df, o, rdir):              # {'overall': str, 'items': [{'item','verdict','detail'}]}
        raise NotImplementedError

    def table(self, df):                         # aggregated DataFrame shown in the report
        raise NotImplementedError

    def plot(self, df, o, rdir):                 # list of png paths
        return []

    def scenarios(self, o):
        sc = getattr(o, 'scenarios', None)
        return list(sc) if sc else list(self.default_scenarios)


def item(name, verdict, detail=''):
    return dict(item=name, verdict=verdict, detail=detail)


def raw_diff(df, col, group_col, base, other, key=('scenario', 'seed')):
    """(mean, std, n) over the keys of the raw difference other - base of col."""
    if df.empty or col not in df.columns:
        return np.nan, np.nan, 0
    t = per_key(df, col, group_col, key)
    if base not in t.columns or other not in t.columns:
        return np.nan, np.nan, 0
    d = (t[other] - t[base]).dropna()
    return (float(d.mean()) if len(d) else np.nan, float(d.std(ddof=1)) if len(d) > 1 else np.nan, len(d))


def diff_text(m, s, n):
    """Readable difference: no pair / one seed (no spread) / mean +- seed std."""
    if n == 0 or not np.isfinite(m):
        return 'no paired runs'
    return f'{m:+.3g}, one seed (no spread)' if n == 1 or not np.isfinite(s) else f'{m:+.3g} +- {s:.2g}, n={n}'


def short(label):
    """'CRPS sw (primary)' -> 'CRPS sw'."""
    return label.split(' (')[0]
