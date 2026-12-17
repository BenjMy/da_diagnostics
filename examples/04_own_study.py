"""Your own study in ~40 lines: three hypotheses on a toy sequential twin, run end to end with the framework.

    python examples/04_own_study.py run 1 --out-root /tmp/hyp --dry-run
    python examples/04_own_study.py run 1 --out-root /tmp/hyp           # EnKF vs PF: runs, verdict, report, figures
    python examples/04_own_study.py run 2 --out-root /tmp/hyp           # remedies of the PF / EnKF collapse vs baseline
    python examples/04_own_study.py summarise 2 --out-root /tmp/hyp
    python examples/04_own_study.py all --out-root /tmp/hyp --list

For a real study, replace ToyStudy by a subclass of `Study` that launches your simulator (command / run_variant) and
reads its scores (collect). The hypotheses below do not change.
"""
import sys

from da_diagnostics.hypotheses import Ladder, Pairwise, Variant, VsBaseline, framework
from da_diagnostics.hypotheses.toy_study import ToyStudy

METRICS = [('crps', 'lower', None, 'CRPS (primary)'), ('coverage', 'closer', 'cov_target', '90 % coverage'),
           ('spread_skill', 'closer', 1.0, 'spread / RMSE'), ('skill_vs_ol', 'higher', None, 'skill vs open loop')]


class FilterChoice(Pairwise):
    id, slug, title = 1, 'filter', 'EnKF vs particle filter'
    question = 'Which filter gives the better calibrated and more accurate ensemble, paired by seed?'
    group_col, base, other, split_col = 'da', 'enkf', 'pf', None
    metrics = METRICS

    def variants(self, o):
        return [Variant('both', filters=['enkf', 'pf'])]


class Remedies(VsBaseline):
    id, slug, title = 2, 'remedies', 'Remedies of the collapse'
    question = 'Does inflation (EnKF), state jitter or a lower resampling threshold (PF) improve calibration without losing skill?'
    metrics = [('coverage', 'closer', 'cov_target', '90 % coverage (primary)')] + METRICS[:1] + METRICS[2:]
    guard = 'skill_vs_ol'

    def variants(self, o):
        return [Variant('baseline', filters=['enkf', 'pf']), Variant('infl12', filters=['enkf'], inflation=1.2),
                Variant('jitter', filters=['pf'], jitter=0.2), Variant('resample05', filters=['pf'], resample_frac=0.5)]


class ObsDensity(Ladder):
    id, slug, title = 3, 'obs_density', 'Fewer observations'
    question = 'Going from 20 to 10 to 4 observed nodes, when does the EnKF clearly lose accuracy?'
    level_col, split_col, levels = 'variant', 'da', ['obs20', 'obs10', 'obs4']
    metrics = [('crps', 'lower', None, 'CRPS (primary)'), ('coverage', 'closer', 'cov_target', '90 % coverage')]

    def variants(self, o):
        return [Variant(f'obs{n}', filters=['enkf'], n_obs=n) for n in (20, 10, 4)]


HYPS = {h.id: h for h in (FilterChoice(), Remedies(), ObsDensity())}

if __name__ == '__main__':
    verb = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if verb == 'all':
        sys.exit(framework.main_all(ToyStudy(), HYPS, sys.argv[2:], prog='04_own_study.py all'))
    sys.exit(framework.main(ToyStudy(), HYPS, verb, int(sys.argv[2]), sys.argv[3:], prog=f'04_own_study.py {verb} {sys.argv[2]}'))
