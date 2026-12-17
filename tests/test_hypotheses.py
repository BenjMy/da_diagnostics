"""The hypothesis framework end to end on the toy study (no simulator), and the templates on hand-made score tables."""
import json
import os
import runpy

import numpy as np
import pandas as pd
import pytest

from da_diagnostics.checks import check_cycles
from da_diagnostics.hypotheses import (CentredPriorCalibratedOpenLoop, Ladder, Pairwise, Study, Variant, VsBaseline,
                                       framework as F)
from da_diagnostics.hypotheses.toy_study import ToyStudy
from da_diagnostics.toy import run_sequential

EX = runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples', '04_own_study.py'),
                    run_name='example')
HYPS = EX['HYPS']


def _opts(study, out, *argv, verb='run'):
    return F.make_opts(study, F.build_parser(study, 't', verb).parse_args(['--out-root', str(out), *argv]))


def test_dry_run_plans_and_creates_nothing(tmp_path, capsys):
    o = _opts(ToyStudy(), tmp_path, '--dry-run')
    assert F.do_run(ToyStudy(), HYPS[2], o) == 0
    out = capsys.readouterr().out
    assert 'pf_N32_s3  (none)' in out and 'variant resample05' in out
    assert os.listdir(tmp_path) == []


def test_end_to_end_run_summarise_plot_and_resume(tmp_path, capsys):
    st = ToyStudy()
    o = _opts(st, tmp_path, '--seeds', '1', '2', '3', '--nens', '16')
    assert F.do_run(st, HYPS[1], o) == 0
    rdir = tmp_path / 'hyp01_filter' / 'N16' / 'report'
    v = json.load(open(rdir / 'verdict.json'))
    assert v['n_scored_runs'] == 6 and 'on CRPS' in v['overall']
    assert (rdir / 'report.md').is_file() and (rdir / 'plot_pairwise.png').stat().st_size > 1000
    capsys.readouterr()
    F.do_run(st, HYPS[1], _opts(st, tmp_path, '--seeds', '1', '2', '3', '--nens', '16', '--dry-run'))
    assert '6 finished, 0 to run' in capsys.readouterr().out                  # resume: nothing left
    o2 = _opts(st, tmp_path, verb='summarise')                                # no flag: the latest study
    assert F.resolve_study(st, o2, HYPS[1]) == 'N16'


def test_summarise_without_study_says_what_to_run(tmp_path):
    with pytest.raises(SystemExit) as e:
        F.do_summarise(ToyStudy(), HYPS[1], _opts(ToyStudy(), tmp_path, verb='summarise'))
    assert 'no study yet' in str(e.value)


def test_variants_option_and_unverified():
    class H(VsBaseline):
        def variants(self, o):
            return [Variant('baseline'), Variant('a'), Variant('b', unverified=True)]
    st = ToyStudy()
    o = _opts(st, '/x', '--variants', 'a')
    assert [v.name for v in F.select_variants(H(), o)] == ['a']
    assert [v.name for v in F.select_variants(H(), _opts(st, '/x'))] == ['baseline', 'a']
    assert [v.name for v in F.select_variants(H(), _opts(st, '/x', '--include-unverified'))] == ['baseline', 'a', 'b']
    with pytest.raises(AssertionError):
        F.select_variants(H(), _opts(st, '/x', '--variants', 'zzz'))


def test_variant_settings_are_attributes():
    v = Variant('x', filters=['pf'], jitter=0.1)
    assert v.jitter == 0.1 and v.settings['filters'] == ['pf'] and v.label == 'x'
    with pytest.raises(AttributeError):
        v.nothing


def _rows(groups, seeds=(1, 2, 3), **cols):
    """One row per (group value, seed); cols: {column: {group: [value per seed]}}."""
    out = []
    for g in groups:
        for i, s in enumerate(seeds):
            out.append(dict(g=g, seed=s, scenario='t', da='enkf', nens=32, cov_target=0.845,
                            **{c: v[g][i] for c, v in cols.items()}))
    return pd.DataFrame(out)


def test_pairwise_template():
    class H(Pairwise):
        group_col, base, other, split_col = 'g', 'a', 'b', None
        metrics = [('crps', 'lower', None, 'CRPS (primary)')]
    df = _rows('ab', crps={'a': [1, 1.1, 0.9], 'b': [0.5, 0.6, 0.4]})
    assert H().verdict(df, None, None)['overall'] == 'b (on CRPS)'
    assert 'INCONCLUSIVE' in H().verdict(df[df.seed < 3], None, None)['overall']
    assert 'no scored runs' in H().verdict(df.iloc[:0], None, None)['overall']


def test_vs_baseline_guard_excludes_a_variant_that_loses_skill():
    class H(VsBaseline):
        group_col, baseline, split_col = 'g', 'base', 'da'
        metrics = [('cov', 'closer', 'cov_target', 'coverage (primary)'), ('skill', 'higher', None, 'skill')]
        guard = 'skill'
    df = _rows(['base', 'good', 'lossy'], cov={'base': [.3, .31, .29], 'good': [.8, .81, .79], 'lossy': [.8, .82, .8]},
               skill={'base': [.6, .6, .6], 'good': [.61, .6, .62], 'lossy': [.1, .12, .11]})
    v = H().verdict(df, None, None)
    by = {i['item']: i['verdict'] for i in v['items']}
    assert by['good (enkf)'] == 'BETTER' and by['lossy (enkf)'] == 'BETTER (loses skill)'
    assert v['overall'] == 'candidates: good (enkf)'


def test_ladder_template_finds_the_first_clear_loss_and_skips_missing_levels():
    class H(Ladder):
        level_col, split_col, levels = 'g', 'da', ['l0', 'l1', 'l2', 'l3']
        metrics = [('crps', 'lower', None, 'CRPS (primary)')]
        min_effect = 0.05
    df = _rows(['l0', 'l1', 'l3'], crps={'l0': [.1, .11, .1], 'l1': [.12, .12, .13], 'l3': [.5, .52, .51]})
    v = H().verdict(df, None, None)
    assert 'first clear loss at l3' in v['overall']                         # l1 +0.02 < min_effect: not a finding
    assert [i['item'] for i in v['items']] == ['l1 vs l0 (enkf)', 'l3 vs l1 (enkf)']


def test_centred_prior_open_loop_template(tmp_path):
    class H(CentredPriorCalibratedOpenLoop):
        id = 1
    pd.DataFrame(dict(param=['k', 'ic'], group=[0, 0], bias_sigma=[0.01, -0.05])).to_csv(tmp_path / 'prior_bias.csv', index=False)
    good = _rows(['x'], coverage_ol={'x': [.95] * 3}, spread_skill_ol={'x': [5.5] * 3})
    assert H().verdict(good, None, str(tmp_path))['overall'].startswith('PASS')
    narrow = _rows(['x'], coverage_ol={'x': [.2] * 3}, spread_skill_ol={'x': [.3] * 3})
    v = H().verdict(narrow, None, str(tmp_path))
    assert v['overall'].startswith('FAIL') and 'too narrow' in v['items'][1]['detail']
    pd.DataFrame(dict(param=['k'], group=[0], bias_sigma=[1.8])).to_csv(tmp_path / 'prior_bias.csv', index=False)
    assert H().verdict(good, None, str(tmp_path))['items'][0]['verdict'] == 'FAIL'
    assert len(H().plot(good, None, str(tmp_path))) == 3                     # open loop, DA runs, prior offsets


def test_default_study_collect_and_out_root(tmp_path):
    st = Study()
    with pytest.raises(SystemExit):
        st.out_root(F.make_opts(st, F.build_parser(st, 't', 'run').parse_args([])))
    (tmp_path / 'v1').mkdir()
    pd.DataFrame(dict(seed=[1], crps=[0.1])).to_csv(tmp_path / 'v1' / 'scores.csv', index=False)
    df = st.collect(str(tmp_path))
    assert list(df['variant']) == ['v1']


def test_sequential_toy_and_checks():
    _, truth_e, sc_e = run_sequential('enkf', seed=4)
    _, truth_n, sc_n = run_sequential('none', seed=4)
    assert np.allclose(truth_e, truth_n)                                     # same truth for every filter of a seed
    assert sc_e['rmse'].mean() < 0.6 * sc_n['rmse'].mean()                  # the EnKF beats the open loop
    st = {r['check']: r['status'] for r in check_cycles(run_sequential('pf', seed=4)[0])}
    assert st['inbreeding'] == 'WARN'
    st = {r['check']: r['status'] for r in check_cycles(run_sequential('enkf', seed=4)[0])}
    assert 'inbreeding' not in st and st['spread_kept'] == 'PASS'
