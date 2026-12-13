# da_diagnostics

Simulator-independent health checks and paired-seed comparisons for ensemble data-assimilation runs (ES-MDA first).
No CATHY/pyCATHY dependency: only numpy, pandas, xarray, netcdf4, matplotlib. Meant to be moved to its own repository.

| Module | What it does |
|---|---|
| `contract.py` | the dataset layout the checks read (`from_arrays` builds it from plain arrays) |
| `checks.py` | `check_dataset(ds, truth=None, hashes=None)` -> PASS/WARN/FAIL rows (valid members, members differ, **updates reach the model**, member input files differ, misfit level/trend, collapse, members vs parameters, truth distance) |
| `compare.py` | `compare(...)` / `decide(...)`: BETTER / WORSE / INCONCLUSIVE over paired seeds (same sign in every seed, effect > seed scatter, >= 3 seeds) |
| `identifiability.py` | linear identifiability of parameters from the ensemble (cross-fitted, shuffled-member null) |
| `toy.py` | linear-Gaussian ES-MDA with failure injection (frozen predictions, unestimable error field, tiny ensemble, dead members) |
| `cli.py` | `da-checks run_params.nc [--truth a=1,b=2] [--hash-glob 'run/cathy_*/input/soil']` |

```
cd da_diagnostics && pip install -e .     # or: PYTHONPATH=da_diagnostics
python examples/01_healthy_vs_broken_run.py
python examples/02_compare_variants.py
python examples/03_identifiability.py
python -m pytest tests -q
```

Thresholds (`checks.THRESH`) are set from our own runs, not standards: pass `th=` to override.
Study scripts `notebook/run_checks.py`, `notebook/identifiability_from_esmda.py` and the statistics of `notebook/hyp_common.py` are thin users of this package.
