"""What a study has to provide to the hypothesis framework: how to run a variant and where its scores are.

Subclass `Study` and override what your study needs. The defaults describe a study that runs nothing (scores already
exist) and keeps its results in `--out-root`.

    presets                {name: dict(nens=, seeds=, ...)}: extra keys are passed to extra_opts
    strip_prefix           common prefix of the score columns, dropped in the report tables
    add_arguments(g, verb) study options on the command line (argparse group)
    extra_opts(a, preset)  {name: value} added to the options namespace `o`
    explicit(a)            True when a study flag selects a particular study (like --nens)
    study_tag(o)           folder name of one study (results of other N / settings never mix)
    out_root(o)            folder of all hypothesis studies
    describe(o)            one line printed by `run` (e.g. case, seeds)
    preflight(o)           (ok, message) before running anything
    plan(o, v, vdir)       [(run name, status)] as the runner will plan them ('finished' = skipped unless --force)
    command(o, v, vdir)    the command that runs a variant (printed by --dry-run, run by run_variant)
    run_variant(o, v, vdir) -> (return code, error text, [dict(run=, reason=)] failed runs)
    run_static(o, argv, log) -> (return code, error text) of a static check (Hypothesis.static_commands)
    estimate_minutes(o, n_runs, nens)  or None
    collect(sdir)          DataFrame, one row per scored run of every variant folder of a study; needs 'variant' and 'seed'
    run_hint(h)            what to run first (shown when a study has no result yet)
"""
import os
import shlex
import subprocess
import sys

import pandas as pd


class Study:
    name = 'study'
    presets = {'quick': dict(nens=16, seeds=[1]), 'standard': dict(nens=32, seeds=[1, 2, 3])}
    default_preset = 'standard'
    strip_prefix = ''                            # common prefix of score columns, dropped in the report tables

    def add_arguments(self, g, verb):
        pass

    def extra_opts(self, a, preset):
        return {}

    def explicit(self, a):
        return False

    def study_tag(self, o):
        return f"N{o.nens}"

    def out_root(self, o):
        if not getattr(o, 'out_root', None):
            raise SystemExit(f"{self.name}: give --out-root (folder of the hypothesis studies)")
        return os.path.abspath(o.out_root)

    def describe(self, o):
        return f"seeds {o.seeds}"

    def preflight(self, o):
        return True, 'no preflight check'

    def plan(self, o, v, vdir):
        return []

    def command(self, o, v, vdir):
        return []

    def run_variant(self, o, v, vdir):
        cmd = self.command(o, v, vdir)
        if not cmd:
            return 0, '', []
        try:
            return subprocess.call(cmd), '', []
        except OSError as e:
            return -1, f'{type(e).__name__}: {e}', []

    def run_static(self, o, argv, log):
        try:
            with open(log, 'w') as fh:
                return subprocess.call([sys.executable, *argv], stdout=fh, stderr=subprocess.STDOUT), ''
        except OSError as e:
            return -1, f'{type(e).__name__}: {e}'

    def estimate_minutes(self, o, n_runs, nens):
        return None

    def collect(self, sdir):
        """Default: every <variant>/scores.csv of the study folder, with a 'variant' column added."""
        frames = []
        for v in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
            p = os.path.join(sdir, v, 'scores.csv')
            if os.path.isfile(p):
                frames.append(pd.read_csv(p).assign(variant=v))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['variant', 'seed'])

    def run_hint(self, h):
        return f"run the hypothesis first (run stage of H{h.id})"

    @staticmethod
    def quote(cmd):
        return ' '.join(map(shlex.quote, map(str, cmd)))
