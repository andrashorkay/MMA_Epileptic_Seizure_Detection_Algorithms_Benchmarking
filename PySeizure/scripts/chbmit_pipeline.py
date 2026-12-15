"""PySeizure on raw CHB-MIT, one stage at a time.

    python scripts/chbmit_pipeline.py --stage extract|split|train [options]

extract: EDF -> parquet of features (or of the signal with --raw).
split: parquets -> train / eval / dev folders by patient.
train: databases, normaliser, Boruta, then the models; saves the test
predictions in output/predictions/.
"""
import argparse
import glob
import multiprocessing as mp
import os
import re
import shutil

import optuna

from pyseizure.py_seizure import PySeizure
from pyseizure.data_classes.feature import Feature
from pyseizure.data_classes.montage import Montage
from pyseizure.data_classes.dataset import Dataset
from pyseizure.data_classes.objective import Objective
from pyseizure.data_classes.classifier import Classifier
from pyseizure.data_classes.feature_selector import FeatureSelector


ROOT = os.path.abspath('data/chbmit_small')
# outside ROOT: the loader expects a summary file in every subfolder of ROOT
DB_DIR = os.path.abspath('data/chbmit_small_db')

# by patient; chb21 is chb01 recorded later, so it stays in train
SPLIT = {
    'train': [f'chb{i:02d}' for i in range(1, 19)] + ['chb21'],
    'eval': ['chb19', 'chb20'],
    'dev': ['chb22', 'chb23', 'chb24'],   # test set
}

FEATURE_MODELS = [Classifier.LOGISTIC_REGRESSION, Classifier.XGBOOST,
                  Classifier.MLP]
# trained on the filtered signal (18 channels x 256 samples per window)
DEEP_MODELS = [Classifier.CNN, Classifier.EEGNET, Classifier.CONV_LSTM,
               Classifier.CONV_TRANSFORMER]


def default_models(raw: bool):
    return DEEP_MODELS if raw else FEATURE_MODELS


def make_config(stage: str, embed_annotations: bool,
                root: str = ROOT, models=None, db_dir: str = DB_DIR,
                parallel_files: int = 2, workers: int = 4,
                patients=None, resume: bool = False,
                epochs: int = 30, raw: bool = False) -> dict:
    """PySeizure configuration, also used by szcore_predict.py."""
    db = {
        'train': os.path.join(db_dir, 'train.db'),
        'valid': os.path.join(db_dir, 'eval.db'),
        'test': os.path.join(db_dir, 'test.db'),
    }
    return {
        'no_threads_per_core': workers,
        # features: one column per channel and feature; raw: one row per channel
        'single_channel': not raw,
        'generalised': True,
        'binary': True,
        'root_dir': root,
        'dataset_config': {
            Dataset.CHBMIT: {
                # writes the .seizures labels into the EDFs (first run only)
                'embed_annotations': embed_annotations,
                'patients': patients,         # None: every patient in root
                'db': db,
                'calc': db,
                'raw': db,
            },
        },
        # temporal and frequency features only (deviation)
        'features': {
            'temporal': [
                Feature.MEAN, Feature.VARIANCE, Feature.SKEWNESS,
                Feature.KURTOSIS, Feature.INTERQUARTILE_RANGE, Feature.MIN,
                Feature.MAX, Feature.HJORTH_MOBILITY,
                Feature.HJORTH_COMPLEXITY, Feature.PETROSIAN_FRACTAL_DIMENSION,
                Feature.SPIKE_COUNT, Feature.COASTLINE, Feature.INTERMITTENCY,
                Feature.VOLTAGE_AUC, Feature.SPIKINESS,
                Feature.STANDARD_DEVIATION, Feature.ZERO_CROSSING,
                Feature.PEAK_TO_PEAK, Feature.ABSOLUTE_AREA_UNDER_SIGNAL,
                Feature.TOTAL_SIGNAL_ENERGY,
            ],
            'frequency': [
                Feature.POWER_SPECTRAL_DENSITY,
                Feature.POWER_SPECTRAL_CENTROID, Feature.SIGNAL_MONOTONY,
                Feature.SIGNAL_TO_NOISE, Feature.COASTLINE,
                Feature.DISCRETE_WAVELET_TRANSFORM,
                Feature.ENERGY_PERCENTAGE,
            ],
            'correlation': [],
            'entropy': [],
            'graph': [],
        },
        'edf_reader': {
            'external_annotation': False,   # labels are in the EDF
            'csd': False,
            'size_factor': 1.0,
            'rereference': True,
            'data_augmentation': False,      # no x4 augmentation (deviation)
            'save_result': False,
            'epoch': 256,
            'frequency': 256,
            'annotation_labels': ['bckg', 'seiz'],
            'artefacts': False,
            'seiz_label': 'seiz',
            'channels': ['T7', 'P7', 'T8', 'P8', 'FP1', 'F7', 'F3', 'C3',
                         'P3', 'FP2', 'F4', 'C4', 'P4', 'F8', 'FZ', 'CZ',
                         'O1', 'O2', 'PZ', 'T3', 'T4', 'T5', 'T6'],
            'channel_pairs': [('FP1', 'F7'), ('F7', 'T3'), ('T3', 'T5'),
                              ('T5', 'O1'), ('FP1', 'F3'), ('F3', 'C3'),
                              ('C3', 'P3'), ('P3', 'O1'), ('FP2', 'F4'),
                              ('F4', 'C4'), ('C4', 'P4'), ('P4', 'O2'),
                              ('FP2', 'F8'), ('F8', 'T4'), ('T4', 'T6'),
                              ('T6', 'O2'), ('FZ', 'CZ'), ('CZ', 'PZ')],
            'montage': Montage.BIPOLAR,
        },
        'feature_extractor': {
            'parallel_files': parallel_files,
            'save_result': True,
            'override': False,               # skip recordings already done
        },
        'pipeline': {
            'dataset': Dataset.CHBMIT,
            'source_dataset': Dataset.CHBMIT,
            'raw': raw,                      # raw: no Boruta
            'feature_extraction': stage == 'extract',
            # built once; delete db_dir to rebuild
            'create_db': (stage == 'train' and not os.path.exists(
                os.path.join(db_dir, 'train.db'))),
            'filter': {
                'montage': Montage.BIPOLAR,
                'seizures_only': False,
            },
            # reuse what an interrupted train saved in output/
            'resume': resume,
            'normalisation': True,
            'feature_selection': {
                'selector': FeatureSelector.BORUTA,
                # below ~15 Boruta confirms no feature; paper: 20
                'max_iter': 20,
                'weight': 'auto',
            },
            'classification': {
                'models': models or default_models(raw),
                'tune': False,               # no Optuna (deviation)
                'tune_config': {
                    'n_jobs': 1,
                    'n_trials': 2,
                    'n_epochs': 3,
                    'tune_objective': Objective.FPFN,
                    'sampler': optuna.samplers.TPESampler(),
                    'pruner': optuna.pruners.HyperbandPruner(),
                },
                'epoch': epochs,
                'hyperparameters': None,     # each model's defaults
                'labels': ['bckg', 'seiz'],
                'subsampling': True,
                'post_processing': True,
                'weight': 'auto',
                'use_scheduler': True,
                'use_contrastive': False,
                'use_scoring': True,
                'shap': False,
            },
        },
    }


def stage_split(src: str, dst: str, raw: bool = False) -> None:
    """Copy each patient's parquets to dst/{train,eval,dev}/."""
    if os.path.isdir(dst) and os.listdir(dst):
        raise SystemExit(f'{dst} is not empty: delete it (and db/) to re-split')
    where = {p: part for part, patients in SPLIT.items() for p in patients}
    counts = {}
    for patient in sorted(os.listdir(src)):
        if not re.fullmatch(r'chb\d\d', patient):
            continue
        parquets = sorted(glob.glob(os.path.join(
            src, patient, '*_raw.parquet' if raw else '*_calc_sc*.parquet')))
        if not parquets:
            print(f'split: {patient}: no parquet, skipped')
            continue
        part = where[patient]
        os.makedirs(os.path.join(dst, part, patient), exist_ok=True)
        for f in parquets:
            shutil.copy2(f, os.path.join(dst, part, patient))
        counts.setdefault(part, []).append(f'{patient}({len(parquets)})')
    for part in SPLIT:
        print(f'split: {part}: {" ".join(counts.get(part, [])) or "-"}')
    if not counts.get('eval') or not counts.get('dev'):
        # e.g. a one-patient test
        print('split: eval or dev empty: PySeizure splits train 80/10/10')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--stage', choices=['extract', 'split', 'train'],
                        required=True)
    parser.add_argument('--root', default=ROOT,
                        help='patient folders (extract) or train/eval/dev '
                             '(train)')
    parser.add_argument('--src', default=None,
                        help='split: extracted patient folders (default: '
                             '--root)')
    parser.add_argument('--workdir', default=None,
                        help='results folder (db/, output/)')
    parser.add_argument('--models', default=None,
                        help='comma-separated, e.g. XGBOOST,MLP')
    parser.add_argument('--raw', action='store_true',
                        help='the deep models, on the signal')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--resume', action='store_true',
                        help='train: continue an interrupted run')
    parser.add_argument('--embed-annotations', action='store_true',
                        help='extract: write the labels into the EDFs')
    parser.add_argument('--patients', default=None,
                        help='extract: space-separated (default: all)')
    parser.add_argument('--nproc', type=int,
                        default=int(os.environ.get('PYSEIZURE_NPROC', 0)),
                        help='worker processes (default: all CPUs)')
    args = parser.parse_args()

    # in a container cpu_count() is the host's: use the job's CPUs
    if args.nproc > 0:
        mp.cpu_count = lambda: args.nproc
    # fork, as on Linux: the sqlite connections cannot be pickled
    mp.set_start_method('fork', force=True)

    root = os.path.abspath(args.root)
    src = os.path.abspath(args.src) if args.src else root
    db_dir = DB_DIR
    if args.workdir:
        # PySeizure writes to the relative path output/
        workdir = os.path.abspath(args.workdir)
        os.makedirs(workdir, exist_ok=True)
        os.chdir(workdir)
        db_dir = os.path.join(workdir, 'db_raw' if args.raw else 'db')
    elif args.raw:
        db_dir = DB_DIR + '_raw'

    if args.stage == 'split':
        stage_split(src, root, args.raw)
        return

    for d in ('output/models', 'output/runs', 'output/eval', db_dir):
        os.makedirs(d, exist_ok=True)

    models = ([Classifier[m.strip().upper()] for m in args.models.split(',')]
              if args.models else None)
    pyseizure = PySeizure(make_config(args.stage, args.embed_annotations,
                                      root, models, db_dir,
                                      parallel_files=max(2, args.nproc),
                                      workers=max(4, args.nproc),
                                      patients=(args.patients.split()
                                                if args.patients else None),
                                      resume=args.resume,
                                      epochs=args.epochs, raw=args.raw))
    try:
        pyseizure.run()
    except SystemExit as e:
        # run() ends extraction with sys.exit('check if working')
        if args.stage == 'extract' and e.code == 'check if working':
            print('extract: done')
            return
        raise


if __name__ == '__main__':
    main()
