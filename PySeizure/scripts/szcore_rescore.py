"""Scores each PySeizure output from the probabilities saved by the szcore stage.

    python scripts/szcore_rescore.py REFERENCE_BIDS PRED_DIR OUT_DIR [--nproc N]

Rebuilds each model and the binary / mean votes, raw and post-processed,
from the per-second probabilities (*.tsv.npz), without running the models
again. Each output is scored with szcore-evaluation, plus window metrics
with the paper's definitions.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

THRESHOLD = 0.5
RECS = []   # shared with the forked workers


def load_recording(npz: Path, pred_dir: Path, ref_dir: Path):
    import pandas as pd
    rel = npz.relative_to(pred_dir).with_suffix('')       # ..._events.tsv
    ref = pd.read_csv(ref_dir / rel, sep='\t')
    duration = float(ref['recordingDuration'].iloc[0])
    saved = np.load(npz)
    probs = {k: saved[k].astype('f') for k in saved.files if k != 'score'}
    n = len(next(iter(probs.values())))
    # window i covers [i, i + 1) s: seizure if its centre is in an event
    centre = np.arange(n) + 0.5
    y = np.zeros(n, dtype=bool)
    for _, ev in ref.iterrows():
        if str(ev['eventType']).lower().startswith('sz'):
            y |= ((centre >= ev['onset'])
                  & (centre < ev['onset'] + ev['duration']))
    return {'rel': rel, 'duration': duration, 'probs': probs, 'y': y,
            'subject': rel.parts[0]}


def decisions(rec, model, post):
    """0/1 per window and a continuous score for ROC (None: no ROC)."""
    from pyseizure.helpers.metrics import PostProcessor
    p = rec['probs']
    if model == 'vote-mean':
        score = np.mean([p[m] for m in sorted(p)], axis=0)
        binary = (score >= THRESHOLD).astype(int)
    elif model == 'vote-binary':
        votes = np.array([p[m] >= THRESHOLD for m in sorted(p)])
        score = votes.mean(axis=0)
        binary = (votes.sum(axis=0) * 2 > len(votes)).astype(int)
    else:
        score = p[model]
        binary = (score >= THRESHOLD).astype(int)
    if post:
        binary = PostProcessor(None, binary).process(tolerance=1,
                                                     array=binary)
        score = None
    return np.asarray(binary).astype(int), score


def window_metrics(y, binary, score):
    from sklearn.metrics import roc_auc_score
    tp = int(np.sum(binary & y))
    fp = int(np.sum(binary & ~y))
    fn = int(np.sum(~binary & y))
    tn = int(np.sum(~binary & ~y))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    out = {
        'win_sensitivity': sens, 'win_specificity': spec,
        'win_precision': prec,
        'win_f1': 2 * prec * sens / max(prec + sens, 1e-12),
        'win_roc_auc': (roc_auc_score(y, score)
                        if score is not None and 0 < y.sum() < len(y)
                        else float('nan')),
        'paper_sensitivity_accuracy': (tp + tn) / max(len(y), 1),
        'paper_specificity_balanced_acc': (sens + spec) / 2,
        'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp,
    }
    return out


def run_variant(args):
    model, post, out_dir, ref_dir, dataset = args
    from szcore_predict import to_events_tsv
    from szcore_evaluate import evaluate
    name = f'{model}_{"post" if post else "raw"}'
    hyp = Path(out_dir) / name / 'hyp'
    ys, bins, scores = [], [], []
    for rec in RECS:
        binary, score = decisions(rec, model, post)
        n_sec = int(rec['duration'])
        mask = np.zeros(n_sec, dtype=int)
        k = min(n_sec, len(binary))
        mask[:k] = binary[:k]
        to_events_tsv(mask, rec['duration'], str(hyp / rec['rel']))
        ys.append(rec['y'])
        bins.append(binary.astype(bool))
        if score is not None:
            scores.append(score)
    result = evaluate(ref_dir, hyp, Path(out_dir) / name / f'{dataset}.json',
                      verbose=False)
    row = {'variant': name}
    for kind in ('event_results', 'sample_results'):
        for k, v in result[kind].items():
            row[f'{kind.split("_")[0]}_{k}'] = v
    y_all, bin_all = np.concatenate(ys), np.concatenate(bins)
    row.update(window_metrics(y_all, bin_all,
                              np.concatenate(scores) if scores else None))
    # paper's definitions: on the probabilities, or on 0/1 if there are none
    from npz_metrics import PAPER_COLS, paper_metrics
    paper_score = (np.concatenate(scores)
                   if scores and model != 'vote-binary'
                   else bin_all.astype(float))
    for c, v in zip(PAPER_COLS, paper_metrics(paper_score, y_all)):
        row[f'paper_{c}'] = float(v)
    print(f'done {name}', flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('reference')
    p.add_argument('predictions')
    p.add_argument('out')
    p.add_argument('--nproc', type=int, default=4)
    args = p.parse_args()
    mp.set_start_method('fork', force=True)

    ref_dir, pred_dir = Path(args.reference), Path(args.predictions)
    dataset = ref_dir.name
    npzs = sorted(pred_dir.glob('sub-*/**/*_events.tsv.npz'))
    n_ref = len(list(ref_dir.glob('sub-*/**/*_events.tsv')))
    print(f'{dataset}: {len(npzs)} recordings with saved probabilities, '
          f'{n_ref} in the reference')
    # no reference file: not scored by SzCORE either (Dianalund)
    no_ref = [f for f in npzs
              if not (ref_dir / f.relative_to(pred_dir).with_suffix('')
                      ).exists()]
    if no_ref:
        npzs = [f for f in npzs if f not in set(no_ref)]
        print(f'skipped {len(no_ref)} recordings without a reference '
              f'events file (not scored by SzCORE either); '
              f'{len(npzs)} used')
    with mp.Pool(args.nproc) as pool:
        RECS.extend(pool.starmap(load_recording,
                                 [(f, pred_dir, ref_dir) for f in npzs]))
    models = sorted(RECS[0]['probs'])
    print(f'models: {", ".join(models)}; '
          f'{sum(len(r["y"]) for r in RECS)} windows, '
          f'{sum(int(r["y"].sum()) for r in RECS)} seizure windows')

    jobs = [(m, post, args.out, str(ref_dir), dataset)
            for post in (False, True)
            for m in models + ['vote-binary', 'vote-mean']]
    with mp.Pool(min(args.nproc, len(jobs))) as pool:
        rows = pool.map(run_variant, jobs)

    os.makedirs(args.out, exist_ok=True)
    out_csv = Path(args.out) / f'summary_{dataset}.csv'
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f'\n{dataset}: SzCORE (event / sample, mean over subjects) and '
          'window-level metrics (1 s windows, pooled)')
    head = (f'{"variant":<18}{"ev sens":>8}{"ev prec":>8}{"ev F1":>7}'
            f'{"FP/24h":>8}{"smp F1":>8} |{"win sens":>9}{"win spec":>9}'
            f'{"ROC AUC":>8}{"acc*":>7}{"bal.acc*":>9}')
    print(head)
    for r in rows:
        print(f'{r["variant"]:<18}{r["event_sensitivity"]:8.3f}'
              f'{r["event_precision"]:8.3f}{r["event_f1"]:7.3f}'
              f'{r["event_fpRate"]:8.1f}{r["sample_f1"]:8.3f} |'
              f'{r["win_sensitivity"]:9.3f}{r["win_specificity"]:9.3f}'
              f'{r["win_roc_auc"]:8.3f}'
              f'{r["paper_sensitivity_accuracy"]:7.3f}'
              f'{r["paper_specificity_balanced_acc"]:9.3f}')
    print("* the paper's 'Sensitivity' (= accuracy) and 'Specificity' "
          '(= balanced accuracy), as computed by PySeizure')
    print(f'-> {out_csv}')
    json.dump(rows, open(Path(args.out) / f'summary_{dataset}.json', 'w'),
              indent=1)
    # same columns as paper_comparison.csv
    from npz_metrics import PAPER_COLS
    paper_csv = Path(args.out) / f'paper_{dataset}.csv'
    with open(paper_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model', 'variant'] + PAPER_COLS)
        for r in rows:
            model, variant = r['variant'].rsplit('_', 1)
            if model.startswith('vote-'):
                model += '(' + '+'.join(models) + ')'
            w.writerow([dataset, model, variant]
                       + [r[f'paper_{c}'] for c in PAPER_COLS])
    print(f'-> {paper_csv}')


if __name__ == '__main__':
    main()
