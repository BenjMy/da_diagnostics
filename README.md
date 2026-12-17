# da_diagnostics

Simulator-independent diagnostics and hypothesis tests for ensemble data assimilation (ES-MDA, EnKF, particle filters).
It answers questions like "is this run healthy?", "is EnKF or PF better calibrated here?", "is my particle filter inbred?",
"is the prior really centred on the truth?", "which parameters can the data constrain?", for any simulator and any type of
observation (built for geophysical data such as time-lapse ERT, but nothing in it is ERT- or hydrology-specific).

Dependencies: numpy, pandas, xarray, netcdf4, scipy, matplotlib. No simulator.

```bash
pip install git+https://github.com/BenjMy/da_diagnostics        # or: git clone ... && pip install -e da_diagnostics
python -m pytest da_diagnostics/tests -q
```

## What is in it

| Module | What it does |
|---|---|
| `contract` | the two data layouts the library reads: ES-MDA / iterative runs (`from_arrays`) and sequential filters (`from_cycles`: forecast, analysis, weights, parents) |
| `checks` | PASS / WARN / FAIL health check of one run. `check_dataset` (ES-MDA): members alive, members differ, **updates reach the model**, member input files differ, misfit level / trend, collapse, members vs parameters, distance to the truth, held-out misfit. `check_cycles` (sequential): members alive, spread kept, inbreeding |
| `scores` | CRPS, coverage, spread/skill, bias, RMSE per time; one summary row per run with skill against an open loop matched **by time**; training vs held-out means |
| `compare` | paired-seed verdict BETTER / WORSE / INCONCLUSIVE (`decide`, `compare`); nominal coverage of an N-member ensemble; acceptance of a cheaper setting within the seed spread (`accept_within_spread`) |
| `pf` | N_eff, genealogy of a resampling filter (founders left, founders ESS, distinct states), from the states alone or from stored parent indices |
| `prior` | sampling like the usual perturbation codes (truncated normal, lognormal, uniform), prior offset from the truth in prior sigmas, finite-N noise floor |
| `identifiability` | linear identifiability of parameters from the prior ensemble (cross-fitted regression, shuffled-member null) |
| `hypotheses` | plan -> run -> collect -> verdict -> report for a set of variants; templates `Pairwise`, `VsBaseline`, `Ladder`, `CentredPriorCalibratedOpenLoop`; a study plugs in through `Study` |
| `toy` | linear-Gaussian twins with injectable failures: `run_esmda` (frozen updates, unestimable error field, dead members) and `run_sequential` (EnKF, PF with or without jitter, open loop) |
| `cli` | `da-checks run_params.nc [--truth a=1,b=2] [--hash-glob 'run/member_*/input/soil']` |

## Rules the verdicts follow

- **Seed rule.** A variant is BETTER (WORSE) than another only with >= 3 paired seeds, the same sign of the difference in
  every seed, and a mean difference larger than the seed-to-seed sd (and than `min_effect`). Anything else is INCONCLUSIVE.
- **Coverage target.** A calibrated ensemble of N members covers the truth with its 5-95 % band at 0.9 (N-1)/(N+1), not 0.9
  (N=16: 0.794, N=32: 0.845, N=64: 0.872); spread / RMSE of the ensemble mean is sqrt(N/(N+1)).
- **Truth at the prior centre.** In an "unbiased" twin the truth is the prior centre, not a draw: the open loop then has
  spread / RMSE about sqrt(N) and a coverage above nominal. Wide is expected there, narrow is a failure.
- **Thresholds** (`checks.THRESH`, template attributes) are first guesses from one study, not standards: set them from your runs.

## Using it in your own study

A study writes one adapter (`hypotheses.Study`): how to run a variant (`command` or `run_variant`) and where its scores are
(`collect`, one row per run with `variant`, `seed` and the score columns). The hypotheses are then a few lines each:

```python
from da_diagnostics.hypotheses import Pairwise, Variant, framework

class FilterChoice(Pairwise):
    id, slug, title = 1, 'filter', 'EnKF vs particle filter'
    question = 'Which filter gives the better calibrated ensemble, paired by seed?'
    group_col, base, other, split_col = 'da', 'enkf', 'pf', None
    metrics = [('crps', 'lower', None, 'CRPS (primary)'), ('coverage', 'closer', 'cov_target', '90 % coverage')]
    def variants(self, o):
        return [Variant('both', filters=['enkf', 'pf'])]

framework.main(MyStudy(), {1: FilterChoice()}, 'run', 1)    # run, then verdict + report.md + figures
```

`examples/04_own_study.py` is a complete study on the toy twin (filter choice, collapse remedies, observation density),
runnable as is. A real study: [tmpCATHY_ERT_DA_real](https://github.com/BenjMy/tmpCATHY_ERT_DA_real) (`notebook/hyp_common.py`
= the CATHY / ERT adapter, `notebook/hyp_specs.py` = its five hypotheses).

## Examples

```bash
python examples/01_healthy_vs_broken_run.py     # ES-MDA run checks: healthy, frozen updates, error field, tiny ensemble
python examples/02_compare_variants.py          # paired-seed verdict
python examples/03_identifiability.py           # which parameters the data constrain
python examples/04_own_study.py all --out-root /tmp/hyp --list
python examples/04_own_study.py run 1 --out-root /tmp/hyp
```

## Not in it (on purpose)

Analysis algorithms (EnKF / PF updates, localisation) belong to the DA code (e.g. pyCATHY); this package only reads what a
run wrote. The toy filters exist to test the diagnostics, not to be used.
