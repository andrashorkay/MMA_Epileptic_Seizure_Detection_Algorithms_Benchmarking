"""Our PySeizure models compared on the SzCORE datasets.

    python scripts/szcore_compare.py results/szcore [-o OUT.csv]

Reads the summary_<dataset>.json of szcore_rescore.py and writes one row per
dataset, model and output (raw / post) with the SzCORE event and sample
metrics and the window ROC AUC.
"""
import argparse
import csv
import json
from pathlib import Path

DATASETS = ['siena', 'tuh', 'seizeit', 'dianalund']
METRICS = [('event', 'sensitivity'), ('event', 'precision'), ('event', 'f1'),
           ('event', 'fpRate'), ('sample', 'sensitivity'),
           ('sample', 'precision'), ('sample', 'f1'), ('sample', 'fpRate')]


def flat(result):
    """SzCORE evaluation JSON -> {'event_f1': ..., ...}"""
    return {f'{kind}_{m}': result[f'{kind}_results'][m]
            for kind, m in METRICS}


def load_ours(root):
    rows = {}
    for ds in DATASETS:
        summaries = sorted(Path(root).rglob(f'summary_{ds}.json'),
                           key=lambda p: p.stat().st_mtime)
        if summaries:                       # newest one
            for r in json.load(open(summaries[-1])):
                model, variant = r['variant'].rsplit('_', 1)
                rows.setdefault(ds, []).append(
                    {'dataset': ds, 'source': 'ours',
                     'algorithm': f'PySeizure {model} ({variant})',
                     'model': model, 'output': variant,
                     # no ROC AUC for 0/1 outputs (post-processed)
                     'win_roc_auc': (r['win_roc_auc']
                                     if r.get('win_roc_auc') == r.get(
                                         'win_roc_auc') else ''),
                     **{f'{k}_{m}': r[f'{k}_{m}'] for k, m in METRICS}})
            continue
        # no rescore: the szcore stage's vote-mean (post) only
        official = [p for p in Path(root).rglob(f'{ds}.json')
                    if 'rescore' not in p.parts]
        if official:
            rows.setdefault(ds, []).append(
                {'dataset': ds, 'source': 'ours (szcore stage)',
                 'algorithm': 'PySeizure vote-mean (post)',
                 'model': 'vote-mean', 'output': 'post', 'win_roc_auc': '',
                 **flat(json.load(open(official[0])))})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('ours', help='folder with the rescore outputs')
    p.add_argument('-o', '--output',
                   default='results/szcore/szcore_comparison.csv')
    args = p.parse_args()

    ours = load_ours(args.ours)
    order = {m: i for i, m in enumerate(
        ['LR', 'MLP', 'XGB', 'CNN', 'EEGNET', 'CONVLSTM',
         'CONVTRANSFORMER', 'vote-binary', 'vote-mean'])}
    out = []
    for ds in DATASETS:
        rows = sorted(ours.get(ds, []),
                      key=lambda r: (r['output'] != 'post',
                                     order.get(r['model'], 99)))
        if not rows:
            print(f'\n{ds}: no PySeizure result found, skipped')
            continue
        out += rows
        print(f'\n{ds}')
        print(f'{"algorithm":<44}{"ev sens":>8}{"ev prec":>8}{"ev F1":>7}'
              f'{"FP/24h":>9}{"smp F1":>8}{"ROC AUC":>8}')
        for r in rows:
            auc = r.get('win_roc_auc', '')
            auc = f'{auc:8.3f}' if isinstance(auc, float) else f'{"":8}'
            print(f'{r["algorithm"][:44]:<44}'
                  f'{r["event_sensitivity"]:8.3f}{r["event_precision"]:8.3f}'
                  f'{r["event_f1"]:7.3f}{r["event_fpRate"]:9.1f}'
                  f'{r["sample_f1"]:8.3f}{auc}')

    cols = (['dataset', 'algorithm', 'model', 'output', 'source']
            + [f'{k}_{m}' for k, m in METRICS] + ['win_roc_auc'])
    with open(args.output, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, restval='',
                           extrasaction='ignore')
        w.writeheader()
        w.writerows(out)
    print(f'\n-> {args.output}')


if __name__ == '__main__':
    main()
