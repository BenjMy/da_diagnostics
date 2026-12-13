"""da-checks <params.nc> [--truth Ks0=2.1e-6,...] [--hash-glob 'run/cathy_*/input/soil']  ->  PASS / WARN / FAIL per check; exit 1 on FAIL."""
import argparse
import json
import os
import sys

from .checks import THRESH, check_dataset, file_hashes, summarise


def main(argv=None, default_hash_glob=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('params', help='path of the params .nc (layout: see contract.py)')
    ap.add_argument('--truth', default='', help='optional, e.g. Ks0=2.1e-6,Ks1=2.3e-6 (physical units)')
    ap.add_argument('--hash-glob', default=default_hash_glob, help='glob of one input file per member, e.g. run/cathy_*/input/soil')
    a = ap.parse_args(argv)
    import xarray as xr
    truth = {k: float(v) for k, v in (p.split('=') for p in a.truth.split(',') if p)} if a.truth else None
    hashes = file_hashes(a.hash_glob.replace('{run}', os.path.dirname(os.path.abspath(a.params)))) if a.hash_glob else None
    rows = check_dataset(xr.open_dataset(a.params), truth=truth, hashes=hashes)
    print(a.params)
    for r in rows:
        print(f"  [{r['status']:4s}] {r['check']:18s} {r['detail']}")
    summ = summarise(rows)
    print(f'  => {summ}')
    json.dump(dict(params=os.path.basename(a.params), summary=summ, checks=rows, thresholds=THRESH),
              open(a.params.rsplit('.', 1)[0] + '_checks.json', 'w'), indent=1)
    return 1 if summ == 'FAIL' else 0


if __name__ == '__main__':
    sys.exit(main())
