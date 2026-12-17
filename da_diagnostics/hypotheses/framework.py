"""Hypothesis framework: plan -> run -> collect -> verdict -> table / plots, for any study (see study.py).

Layout of the results (under Study.out_root):
    <root>/hyp02_algo/latest.json              study read by summarise / plot when no study is given
    <root>/hyp02_algo/<study tag>/<variant>/   one folder per variant (what the study writes)
    <root>/hyp02_algo/<study tag>/report/      summary_table.csv, verdict.json, report.md, *.png
    <root>/hyp02_algo/<study tag>/status.json  return codes and failed runs (shown in the report)

Decisions are per seed: a difference is only called BETTER / WORSE when there are >= MIN_SEEDS seeds, it has the same
sign in every seed and its mean exceeds the seed-to-seed std (compare.decide). A failed run is reported, never dropped.
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..compare import MIN_SEEDS, compact, md_table  # noqa: F401


# -----------------------------------------------------------------------------
# options and paths
# -----------------------------------------------------------------------------
def make_opts(study, a):
    """Namespace of resolved options from parsed args (preset first, flags override)."""
    name = getattr(a, 'preset', None) or study.default_preset
    p = study.presets[name]
    nens = a.nens if getattr(a, 'nens', None) is not None else p['nens']
    seeds = list(a.seeds) if getattr(a, 'seeds', None) else list(p['seeds'])
    assert nens >= 2, f"--nens must be >= 2, got {nens}"
    assert all(s >= 0 for s in seeds), f"seeds must be >= 0, got {seeds}"
    explicit = any(x is not None and x is not False for x in (getattr(a, 'preset', None), getattr(a, 'nens', None))) or study.explicit(a)
    o = SimpleNamespace(
        nens=nens, seeds=seeds, out_root=getattr(a, 'out_root', None), study=getattr(a, 'study', None), explicit=explicit,
        stage=getattr(a, 'stage', 'all'), dry_run=getattr(a, 'dry_run', False), force=getattr(a, 'force', False),
        stop_on_fail=getattr(a, 'stop_on_fail', False), skip_preflight=getattr(a, 'skip_preflight', False),
        include_unverified=getattr(a, 'include_unverified', False), variants=getattr(a, 'variants', None))
    for k, v in study.extra_opts(a, p).items():
        setattr(o, k, v)
    return o


def hyp_dir(study, o, h):
    return os.path.join(study.out_root(o), f'hyp{h.id:02d}_{h.slug}')


def study_dir(study, o, h, tag):
    return os.path.join(hyp_dir(study, o, h), tag)


def latest_study(study, o, h):
    return (read_json(os.path.join(hyp_dir(study, o, h), 'latest.json'), {}) or {}).get('study')


def resolve_study(study, o, h):
    """--study if given; else the tag of the explicit flags; else the last study run."""
    if o.study and o.study != 'latest':
        return o.study
    if o.explicit:
        return study.study_tag(o)
    return latest_study(study, o, h)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=1, default=str)


def read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# -----------------------------------------------------------------------------
# running
# -----------------------------------------------------------------------------
def select_variants(h, o):
    variants = [v for v in h.variants(o) if o.include_unverified or not v.unverified]
    if getattr(o, 'variants', None):
        names = {v.name for v in variants}
        assert set(o.variants) <= names, f"unknown variant(s) {sorted(set(o.variants) - names)}; available: {sorted(names)}"
        variants = [v for v in variants if v.name in o.variants]
    return variants


def do_run(study, h, o):
    tag = study.study_tag(o)
    sdir = study_dir(study, o, h, tag)
    rdir = os.path.join(sdir, 'report')
    print(f"=== H{h.id} {h.title}\n    {h.question}\n    study {tag} | {study.describe(o)} | {sdir}")
    variants = select_variants(h, o)
    skipped = [v.name for v in h.variants(o) if v.unverified and not o.include_unverified]
    if skipped:
        print(f"    skipped (settings not verified, see --include-unverified): {', '.join(skipped)}")
    if not o.dry_run and not o.skip_preflight:
        ok, msg = study.preflight(o)
        print('    preflight:', msg)
        if not ok:
            return 2
    status = read_json(os.path.join(sdir, 'status.json'), {}) or {}
    n_fail = 0
    for name, argv, csv in h.static_commands(o, rdir):
        print(f"  static check {name}: python {study.quote(argv)}")
        if not o.dry_run:
            os.makedirs(rdir, exist_ok=True)
            log = os.path.join(rdir, f'static_{name}.log')
            rc, err = study.run_static(o, argv, log)
            ok = os.path.isfile(csv) and rc in (0, 1)          # a check that FLAGS entries exits 1: that is a result
            status[f'static_{name}'] = dict(rc=0 if ok else (rc or 1), error=err, csv=csv, time=time.strftime('%Y-%m-%d %H:%M:%S'))
            n_fail += not ok
            print(f"    {'ok' if ok else 'FAILED rc=%s %s (log: %s)' % (rc, err, log)} -> {csv}")
    for v in variants:
        vdir = os.path.join(sdir, v.name)
        plan = study.plan(o, v, vdir)
        todo = [n for n, st in plan if st != 'finished' or o.force]
        est = study.estimate_minutes(o, len(todo), v.nens or o.nens)
        print(f"  variant {v.name}: {len(plan)} runs, {len(plan) - len(todo)} finished, {len(todo)} to run"
              + (f", about {est:.0f} min" if est else '') + (f"  [{v.note}]" if v.note else ''))
        if o.dry_run:
            for n, st in plan:
                print(f"      {n}  ({st})")
            cmd = study.command(o, v, vdir)
            if cmd:
                print("      " + study.quote(cmd))
            continue
        if o.stage == 'report':
            continue
        os.makedirs(vdir, exist_ok=True)
        t0 = time.time()
        rc, err, bad = study.run_variant(o, v, vdir)
        status[v.name] = dict(rc=rc, error=err, minutes=round((time.time() - t0) / 60, 1), failed=bad,
                              time=time.strftime('%Y-%m-%d %H:%M:%S'))
        n_fail += (rc != 0) + len(bad)
        print(f"    rc={rc}, {len(bad)} failed run(s)")
    if o.dry_run:
        return 0
    write_json(os.path.join(sdir, 'status.json'), status)
    write_json(os.path.join(hyp_dir(study, o, h), 'latest.json'), dict(study=tag, updated=time.strftime('%Y-%m-%d %H:%M:%S')))
    if o.stage in ('all', 'report'):
        for fn in (do_summarise, do_plot):
            try:
                fn(study, h, SimpleNamespace(**{**vars(o), 'study': tag, 'explicit': True}))
            except Exception as e:                                # a report problem never hides the runs
                print(f"    [report] {fn.__name__} failed: {type(e).__name__}: {e}")
                n_fail += 1
    return 1 if n_fail else 0


# -----------------------------------------------------------------------------
# summarise / plot
# -----------------------------------------------------------------------------
def locate(study, h, o):
    tag = resolve_study(study, o, h)
    if not tag:
        raise SystemExit(f"H{h.id}: no study yet. {study.run_hint(h)}")
    sdir = study_dir(study, o, h, tag)
    if not os.path.isdir(sdir):
        raise SystemExit(f"H{h.id}: study folder not found: {sdir}")
    return tag, sdir, os.path.join(sdir, 'report')


def do_summarise(study, h, o):
    tag, sdir, rdir = locate(study, h, o)
    df = study.collect(sdir)
    v = h.verdict(df, o, rdir)
    tab = h.table(df)
    status = read_json(os.path.join(sdir, 'status.json'), {}) or {}
    fails = [dict(variant=k, run=f.get('run'), reason=f.get('reason')) for k, s in status.items() for f in (s.get('failed') or [])]
    fails += [dict(variant=k, run=k, reason=f"rc={s['rc']} {s.get('error', '')}") for k, s in status.items()
              if k.startswith('static_') and s.get('rc')]
    os.makedirs(rdir, exist_ok=True)
    tab.to_csv(os.path.join(rdir, 'summary_table.csv'), index=False)
    out = dict(hypothesis=h.id, title=h.title, study=tag, n_scored_runs=int(len(df)), failures=fails, **v)
    write_json(os.path.join(rdir, 'verdict.json'), out)
    lines = [f"# H{h.id}: {h.title}", f"_{h.question}_", f"study `{tag}`, {len(df)} scored run(s)", '',
             f"**Verdict: {v['overall']}**", '']
    lines += [f"- {i['item']}: **{i['verdict']}** {i['detail']}" for i in v['items']]
    lines += ['', '## Mean +- std over seeds (full table: summary_table.csv)', md_table(compact(tab, strip_prefix=getattr(study, 'strip_prefix', '')))]
    if fails:
        lines += ['', '## Failures'] + [f"- {f['variant']} / {f['run']}: {f['reason']}" for f in fails]
    text = '\n'.join(lines)
    with open(os.path.join(rdir, 'report.md'), 'w') as fh:
        fh.write(text + '\n')
    print(text + f"\n\n(report: {rdir})")
    return out


def do_plot(study, h, o):
    tag, sdir, rdir = locate(study, h, o)
    os.makedirs(rdir, exist_ok=True)
    paths = h.plot(study.collect(sdir), o, rdir)
    for p in paths:
        print('figure:', p)
    if not paths:
        print(f"H{h.id}: nothing to plot yet (no scored runs in {sdir})")
    return paths


def plot_groups(frame, metrics, out_png, title):
    """Small multiples: one panel per metric, one column of points per group (one point per seed), mean as a bar.
    frame has 'group', 'seed' and the metric columns; metrics = [{'col', 'label', 'target'}] (target: number or column name)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys(frame['group'])) if len(frame) else []
    seeds = sorted(frame['seed'].unique()) if len(frame) else []
    colors = {s: plt.cm.tab10(i % 10) for i, s in enumerate(seeds)}
    fig, axs = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics) + 1, 3.8), squeeze=False)
    for ax, m in zip(axs[0], metrics):
        ax.set_title(m['label'], fontsize=9)
        if m['col'] not in frame.columns or not groups:
            ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
            continue
        for i, g in enumerate(groups):
            sub = frame[frame['group'] == g]
            for _, r in sub.iterrows():
                if np.isfinite(r[m['col']]):
                    ax.scatter(i + (list(seeds).index(r['seed']) - len(seeds) / 2) * 0.05, r[m['col']], s=26,
                               color=colors[r['seed']], zorder=3)
            v = sub[m['col']].dropna()
            if len(v):
                ax.hlines(v.mean(), i - 0.3, i + 0.3, color='k', lw=1.5, zorder=2)
        tg = m.get('target')
        if isinstance(tg, str):
            tg = float(pd.to_numeric(frame[tg], errors='coerce').mean()) if tg in frame.columns else None
        if tg is not None and np.isfinite(tg):
            ax.axhline(tg, ls='--', color='gray', lw=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=30, ha='right', fontsize=8)
        ax.grid(alpha=0.25)
    if seeds:
        axs[0][0].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=colors[s], label=f'seed {s}') for s in seeds],
                         fontsize=7, loc='best')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


# -----------------------------------------------------------------------------
# command line
# -----------------------------------------------------------------------------
EXAMPLES = """examples:
  {prog} --dry-run                    # what would be run, finished or not, estimated minutes
  {prog}                              # default preset
  {prog} --preset quick               # a first look, not a decision
  {prog} --seeds 1 2 3 4 5            # finished seeds are skipped (resume), new ones run
  {prog} --stage runs                 # simulations only; --stage report = summarise + plot only
"""

DESCRIPTIONS = {
    'run': "Run the variants of the hypothesis, then summarise and plot (--stage).",
    'summarise': "Print the verdict and the mean/std table of the last study (writes report.md, verdict.json, summary_table.csv).",
    'plot': "Write the figures of the last study (one point per seed, mean as a bar, targets dashed).",
    'all': "Run several hypotheses in turn.",
}


def build_parser(study, prog, verb, driver=False, h=None):
    desc = (f"H{h.id} {h.title}: {h.question}\n" if h else '') + DESCRIPTIONS[verb]
    ap = argparse.ArgumentParser(prog=prog, description=desc, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=EXAMPLES.format(prog=prog) if verb in ('run', 'all') else None)
    g = ap.add_argument_group('study (what is compared)')
    g.add_argument('--preset', choices=sorted(study.presets), default=None,
                   help=' | '.join(f"{k}: {v}" for k, v in study.presets.items()) + f" (default {study.default_preset})")
    g.add_argument('--nens', type=int, default=None, help='ensemble size N (>= 2); overrides the preset')
    g.add_argument('--seeds', nargs='+', type=int, default=None, help=f'seeds (>= {MIN_SEEDS} needed for a verdict); overrides the preset')
    g.add_argument('--variants', nargs='+', default=None,
                   help='only these variants (names as printed by --dry-run); default: all. The report compares what has run')
    g.add_argument('--out-root', default=None, help='folder of the hypothesis studies')
    study.add_arguments(g, verb)
    if verb in ('summarise', 'plot'):
        ap.add_argument('--study', default=None, help="study tag (default: the last study run; the study flags also select it)")
    if verb in ('run', 'all'):
        r = ap.add_argument_group('running')
        r.add_argument('--stage', choices=['runs', 'report', 'all'], default='all',
                       help='runs = simulations + scoring only; report = summarise + plot only (no simulation); all = both')
        r.add_argument('--dry-run', action='store_true', help='list the runs, their state (finished or not) and estimated minutes; run nothing')
        r.add_argument('--force', action='store_true', help='rerun finished runs')
        r.add_argument('--stop-on-fail', action='store_true', help='stop a variant at its first failed run')
        r.add_argument('--skip-preflight', action='store_true', help="do not run the study's preflight check")
        r.add_argument('--include-unverified', action='store_true',
                       help='also run variants whose setting is not verified (listed in the output when skipped)')
    if driver:
        d = ap.add_argument_group('selection')
        d.add_argument('--list', action='store_true', help='list the hypotheses and exit')
        d.add_argument('--only', nargs='+', type=int, default=None, help='hypothesis numbers to run (default: all)')
        d.add_argument('--skip', nargs='+', type=int, default=[], help='hypothesis numbers to leave out')
    return ap


def main(study, hyps, verb, hyp_id, argv=None, prog=None):
    """Entry point of one hypothesis: verb = run | summarise | plot. hyps = {id: Hypothesis}."""
    assert hyp_id in hyps, f"unknown hypothesis {hyp_id}; available: {sorted(hyps)}"
    h = hyps[hyp_id]
    a = build_parser(study, prog or f'{verb} H{hyp_id}', verb, h=h).parse_args(argv)
    o = make_opts(study, a)
    if verb == 'run':
        return do_run(study, h, o)
    return 0 if (do_summarise if verb == 'summarise' else do_plot)(study, h, o) is not None else 1


def main_all(study, hyps, argv=None, prog='run_all_hypotheses'):
    a = build_parser(study, prog, 'all', driver=True).parse_args(argv)
    o = make_opts(study, a)
    if a.list:
        for i, h in sorted(hyps.items()):
            print(f"H{i}  {h.title}\n     {h.question}\n     variants: {', '.join(v.name for v in h.variants(o))}"
                  + (f" | scenarios: {', '.join(h.scenarios(o))}" if h.scenarios(o) else ''))
        return 0
    todo = [i for i in sorted(hyps) if (a.only is None or i in a.only) and i not in a.skip]
    assert todo, "no hypothesis selected"
    codes = {i: do_run(study, hyps[i], o) for i in todo}
    print('\n=== summary')
    for i in todo:
        print(f"H{i} {hyps[i].title}: {'ok' if codes[i] == 0 else 'problems (code %s)' % codes[i]}")
    return 1 if any(codes.values()) else 0
