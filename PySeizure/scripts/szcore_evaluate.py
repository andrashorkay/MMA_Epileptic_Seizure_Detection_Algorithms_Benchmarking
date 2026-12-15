"""Scores SzCORE predictions with szcore-evaluation.

    python scripts/szcore_evaluate.py REFERENCE_BIDS HYPOTHESIS OUT.json
        [--only-predicted] [--per-dataset-average]

Same settings as the official evaluation (300 s duration tolerance, average
over subjects). A recording without a prediction counts as no detection.
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

DURATION_TOLERANCE = 300.0  # seconds, as in szcore-rcp


def evaluate(reference, hypothesis, out, only_predicted=False,
             per_dataset_average=False, verbose=True):
    """szcore-evaluation on one hypothesis folder; returns the result dict
    (also written to out)."""
    from szcore_evaluation.evaluate import evaluate_dataset

    ref, hyp = Path(reference), Path(hypothesis)
    tmp = Path(tempfile.mkdtemp(prefix='szcore_ref_'))
    n_ref = n_hyp = 0
    for tsv in ref.glob('sub-*/**/*_events.tsv'):
        rel = tsv.relative_to(ref)
        has_hyp = (hyp / rel).exists()
        if only_predicted and not has_hyp:
            continue
        n_ref += 1
        n_hyp += has_hyp
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(tsv.resolve(), tmp / rel)
    if n_ref == 0:
        raise SystemExit(f'no reference *_events.tsv under {ref}')
    if verbose:
        print(f'{n_ref} reference recordings, {n_hyp} with a prediction '
              f'({n_ref - n_hyp} counted as no detection)')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    result = evaluate_dataset(tmp, hyp, Path(out),
                              avg_per_subject=not per_dataset_average,
                              duration_tolerance=DURATION_TOLERANCE)
    shutil.rmtree(tmp, ignore_errors=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('reference')
    p.add_argument('hypothesis')
    p.add_argument('out')
    p.add_argument('--only-predicted', action='store_true')
    p.add_argument('--per-dataset-average', action='store_true',
                   help='pool all recordings instead of averaging subjects')
    args = p.parse_args()
    result = evaluate(args.reference, args.hypothesis, args.out,
                      args.only_predicted, args.per_dataset_average)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
