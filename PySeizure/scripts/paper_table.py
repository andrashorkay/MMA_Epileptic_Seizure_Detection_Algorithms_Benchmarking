"""Merges the CHB-MIT and SzCORE tables of the paper's metrics into one CSV.

    python scripts/paper_table.py results/chbmit/paper_comparison.csv \
        results/szcore/*/rescore/paper_*.csv -o results/paper_comparison_all.csv
"""
import argparse
import csv


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('chbmit_csv', help='CSV of npz_metrics.py --paper-metrics')
    p.add_argument('szcore_csvs', nargs='+',
                   help='paper_<dataset>.csv files of szcore_rescore.py')
    p.add_argument('-o', '--output', default='results/paper_comparison_all.csv')
    args = p.parse_args()

    with open(args.chbmit_csv) as f:
        rows = list(csv.DictReader(f))
    cols = [c for c in rows[0] if c not in ('model', 'variant')]
    out = [{'dataset': 'chbmit-test', **r} for r in rows]
    for path in args.szcore_csvs:
        with open(path) as f:
            for r in csv.DictReader(f):
                missing = [c for c in cols if c not in r]
                if missing:
                    raise SystemExit(f'{path}: no column(s) {missing}')
                out.append(r)
    with open(args.output, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'model', 'variant']
                           + cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(out)
    print(f'{len(out)} rows -> {args.output}')


if __name__ == '__main__':
    main()
