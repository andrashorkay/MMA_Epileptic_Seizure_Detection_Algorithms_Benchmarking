"""Metrics of the CHB-MIT test predictions saved by the train stage.

    python scripts/npz_metrics.py PRED_DIR [--csv OUT.csv] [--paper-metrics]

Scores each model and the two votes, raw and post-processed.
--paper-metrics uses PySeizure's definitions and adds the paper's Table B4
("Sensitivity" = accuracy, "Specificity" = balanced accuracy).
"""
import argparse
import glob
import os
import sys

import numpy as np
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             mean_squared_error, precision_recall_curve,
                             precision_score, roc_auc_score, roc_curve)

# paper Table B4: CHB-MIT, no post-processing, mean (std) over 3 folds
PAPER_CHBMIT = {
    'LR': [(0.1345, 0.0610), (0.8675, 0.0913), (0.8163, 0.0907),
           (0.5391, 0.0245), (0.5167, 0.0642), (0.3522, 0.0407),
           (0.8163, 0.0907), (0.7990, 0.0471)],
    'XGB': [(0.0297, 0.0102), (0.8769, 0.0395), (0.9695, 0.0114),
            (0.6490, 0.0291), (0.7070, 0.0392), (0.5462, 0.0549),
            (0.9695, 0.0114), (0.8605, 0.0627)],
    'MLP': [(0.0898, 0.0204), (0.9266, 0.0536), (0.8906, 0.0260),
            (0.5505, 0.0103), (0.5624, 0.0242), (0.4534, 0.0382),
            (0.8906, 0.0260), (0.8574, 0.0640)],
    'CNN': [(0.132, 0.149), (0.886, 0.057), (0.802, 0.232),
            (0.525, 0.028), (0.478, 0.115), (0.108, 0.088),
            (0.802, 0.232), (0.765, 0.079)],
    'EEGNet': [(0.080, 0.080), (0.806, 0.065), (0.902, 0.102),
               (0.526, 0.031), (0.515, 0.069), (0.188, 0.155),
               (0.902, 0.102), (0.724, 0.066)],
    'ConvLSTM': [(0.058, 0.053), (0.907, 0.041), (0.929, 0.069),
                 (0.540, 0.050), (0.543, 0.087), (0.245, 0.174),
                 (0.929, 0.069), (0.757, 0.098)],
    'ConvTransformer': [(0.107, 0.093), (0.785, 0.056), (0.831, 0.169),
                        (0.512, 0.013), (0.471, 0.071), (0.051, 0.040),
                        (0.831, 0.169), (0.682, 0.015)],
    'vote-binary': [(0.0316, 0.0235), (0.5829, 0.0530), (0.9684, 0.0235),
                    (0.6914, 0.1414), (0.5763, 0.0775), (0.2966, 0.1480),
                    (0.9684, 0.0235), (0.5829, 0.0530)],
    'vote-mean': [(0.0382, 0.0258), (0.9044, 0.0586), (0.9752, 0.0142),
                  (0.7139, 0.1243), (0.6034, 0.0739), (0.3802, 0.1874),
                  (0.9752, 0.0142), (0.6309, 0.0998)],
}
PAPER_COLS = ['MSE', 'ROC', 'Accuracy', 'Precision', 'F1', 'PRAUC',
              'Sens(paper)', 'Spec(paper)']


def paper_metrics(y_score, y_true):
    """PySeizure's own definitions (pyseizure/helpers/metrics.py), in the
    order of PAPER_COLS; sklearn only, no torch needed."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_hat = y_score.round()
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    prec, rec, _ = precision_recall_curve(y_true, y_score, pos_label=1)
    acc = accuracy_score(y_true, y_hat)
    return [mean_squared_error(y_true, y_score), auc(fpr, tpr), acc,
            precision_score(y_true, y_hat, average='macro',
                            zero_division=0.0),
            f1_score(y_true, y_hat, average='macro'),
            auc(rec, prec),
            acc,                                       # "sensitivity"
            balanced_accuracy_score(y_true, y_hat)]    # "specificity"


def metrics(y_score, y_true, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_hat = (y_score >= threshold).astype(int)
    tp = int(((y_hat == 1) & (y_true == 1)).sum())
    tn = int(((y_hat == 0) & (y_true == 0)).sum())
    fp = int(((y_hat == 1) & (y_true == 0)).sum())
    fn = int(((y_hat == 0) & (y_true == 1)).sum())

    def div(a, b):
        return a / b if b else float('nan')

    sens = div(tp, tp + fn)
    spec = div(tn, tn + fp)
    prec = div(tp, tp + fp)
    both = len(np.unique(y_true)) == 2
    return {
        'sensitivity': sens,
        'specificity': spec,
        'precision': prec,
        'f1': div(2 * prec * sens, prec + sens),
        'balanced_acc': (sens + spec) / 2,
        'roc_auc': roc_auc_score(y_true, y_score) if both else float('nan'),
        'pr_auc': (average_precision_score(y_true, y_score)
                   if both else float('nan')),
        'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp,
    }


def post_process(y_score, y_true):
    """Threshold at 0.5, then drop 1-window detections and fill 1-window
    gaps (no labels used)."""
    from pyseizure.helpers.metrics import PostProcessor
    binary = (np.asarray(y_score) >= 0.5).astype(int)
    return PostProcessor(None, binary).process(tolerance=1,
                                               array=binary).astype(float)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('pred_dir', help='folder with *_chbmit.npz')
    parser.add_argument('--exclude', default='',
                        help='comma-separated models left out of the vote, '
                             'e.g. LR')
    parser.add_argument('--no-post', action='store_true',
                        help='skip PySeizure post-processing (needs the '
                             'pyseizure package importable)')
    parser.add_argument('--csv', help='also write the table to this CSV')
    parser.add_argument('--paper-metrics', action='store_true',
                        help="PySeizure's metric definitions (the paper's "
                             "tables), next to the paper's CHB-MIT results")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.pred_dir, '*.npz')))
    if not files:
        sys.exit(f'no .npz files in {args.pred_dir}')

    preds = {}
    for f in files:
        d = np.load(f)
        name = os.path.basename(f).split('_')[0]
        preds[name] = (np.asarray(d['y_pred'], dtype=float).ravel(),
                       np.asarray(d['y_true']).astype(int).ravel())
    n = min(len(y) for _, y in preds.values())
    if len({len(y) for _, y in preds.values()}) > 1:
        print(f'note: different lengths, all cut to {n} windows')
    preds = {k: (p[:n], y[:n]) for k, (p, y) in preds.items()}
    y_true = next(iter(preds.values()))[1]
    for k, (_, y) in preds.items():
        if not np.array_equal(y, y_true):
            print(f'WARNING: {k} has different y_true: windows not aligned, '
                  'the vote is not meaningful')

    print(f'test windows: {n}  seizure: {int(y_true.sum())}  '
          f'background: {int((1 - y_true).sum())}\n')

    # median score per class
    print('median score   seizure  background')
    for k, (p, y) in preds.items():
        print(f'  {k:<10} {np.median(p[y == 1]):9.3f} '
              f'{np.median(p[y == 0]):11.3f}')
    print()

    rows = []
    voters = [k for k in preds if k not in args.exclude.split(',')]
    variants = [('raw', lambda p, y: p)]
    if not args.no_post:
        try:
            post_process(*next(iter(preds.values())))
            variants.append(('post', post_process))
        except Exception as e:  # pyseizure not importable, etc.
            print(f'post-processing skipped: {e}\n')

    scored = []   # (name, variant, scores)
    for variant, fn in variants:
        scores = {k: fn(p, y) for k, (p, y) in preds.items()}
        for k, sc in scores.items():
            scored.append((k, variant, sc))
        if len(voters) > 1:
            stack = np.array([scores[k] for k in voters])
            tag = '+'.join(voters)
            # as PySeizure._vote: median of 0/1 votes, mean of probabilities
            scored.append((f'vote-binary({tag})', variant,
                           np.median((stack + 1e-9).round(), axis=0)))
            scored.append((f'vote-mean({tag})', variant, stack.mean(axis=0)))

    if args.paper_metrics:
        print_paper_table(scored, y_true, args.csv)
        return
    rows = [(n, v, metrics(sc, y_true)) for n, v, sc in scored]

    cols = ['sensitivity', 'specificity', 'precision', 'f1', 'balanced_acc',
            'roc_auc', 'pr_auc']
    w = max(len(r[0]) for r in rows) + 2
    print(f'{"model":<{w}}{"":6}' + ''.join(f'{c[:11]:>12}' for c in cols)
          + '      TP    FN      TN      FP')
    for name, variant, m in rows:
        print(f'{name:<{w}}{variant:<6}'
              + ''.join(f'{m[c]:12.4f}' for c in cols)
              + f'{m["TP"]:8d}{m["FN"]:6d}{m["TN"]:8d}{m["FP"]:8d}')

    if args.csv:
        import csv
        with open(args.csv, 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['model', 'variant'] + cols + ['TP', 'FN', 'TN', 'FP'])
            for name, variant, m in rows:
                wr.writerow([name, variant] + [m[c] for c in cols]
                            + [m['TP'], m['FN'], m['TN'], m['FP']])
        print(f'\nwritten: {args.csv}')


def print_paper_table(scored, y_true, csv_path=None):
    print("PySeizure's metric definitions (as in the paper's tables). "
          '"Sens(paper)" = accuracy, "Spec(paper)" = balanced accuracy;\n'
          'ROC/PRAUC of vote-binary are computed from 0/1 votes. '
          'paper = Table B4, CHB-MIT, mean (std), no post-processing, '
          '7-model votes.\n')
    w = max(len(n) for n, _, _ in scored) + 2
    head = f'{"model":<{w}}{"":7}' + ''.join(f'{c:>13}' for c in PAPER_COLS)
    print(head)
    out = []
    for name, variant, sc in scored:
        vals = paper_metrics(sc, y_true)
        out.append((name, variant, vals))
        print(f'{name:<{w}}{variant:<7}'
              + ''.join(f'{v:13.4f}' for v in vals))
        key = name.split('(')[0]
        if variant == 'raw' and key in PAPER_CHBMIT:
            print(f'{"  paper":<{w}}{"":7}' + ''.join(
                f'{f"{m:.3f}({sd:.3f})":>13}' for m, sd in PAPER_CHBMIT[key]))
    if csv_path:
        import csv
        with open(csv_path, 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['model', 'variant'] + PAPER_COLS)
            for name, variant, vals in out:
                wr.writerow([name, variant] + list(vals))
            for key, ref in PAPER_CHBMIT.items():
                wr.writerow([f'paper:{key}', 'raw'] + [m for m, _ in ref])
                wr.writerow([f'paper:{key}', 'std'] + [sd for _, sd in ref])
        print(f'\nwritten: {csv_path}')


if __name__ == '__main__':
    main()
