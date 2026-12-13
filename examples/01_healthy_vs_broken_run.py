"""A healthy run and three broken ones, with no simulator. Run: python examples/01_healthy_vs_broken_run.py"""
from da_diagnostics import check_dataset, summarise
from da_diagnostics.toy import run_esmda

cases = {'healthy': {}, 'frozen (updates never reach the model)': dict(frozen=True),
         'unestimable error field': dict(field_sigma=0.3), 'tiny ensemble': dict(n_ens=6)}
for name, kw in cases.items():
    ds, truth = run_esmda(**kw)
    rows = check_dataset(ds, truth=truth)
    print(f'{name:40s} -> {summarise(rows)}   ' + ', '.join(f"{r['check']}={r['status']}" for r in rows if r['status'] != 'PASS'))
