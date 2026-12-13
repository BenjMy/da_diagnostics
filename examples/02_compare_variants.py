"""Is variant B better than A? Paired seeds, same sign everywhere, effect > seed scatter. Run: python examples/02_compare_variants.py"""
import pandas as pd

from da_diagnostics import compare
from da_diagnostics.toy import run_esmda

rows = []
for seed in range(4):
    for variant, kw in {'A_field': dict(field_sigma=0.2), 'B_nofield': {}}.items():
        ds, _ = run_esmda(seed=seed, **kw)
        rows.append(dict(variant=variant, seed=seed, scenario='toy', misfit=float(ds['misfit'].values[-1])))
df = pd.DataFrame(rows)
print(compare(df, 'misfit', 'closer', 'variant', base='A_field', other='B_nofield', target=1.0))
