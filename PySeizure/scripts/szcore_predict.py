"""PySeizure inference on one SzCORE recording: one EDF in, one TSV out.

    python scripts/szcore_predict.py INPUT_eeg.edf OUTPUT_events.tsv
        [--models-dir DIR] [--models LR,XGB,MLP] [--save-probs]

Converts the EDF to the 18 bipolar pairs of CHB-MIT, extracts features (or
the signal) with the training config, applies the trained models, then the
mean vote, a 0.5 threshold and the label-free post-processing. Writes the
seizure events in the SzCORE TSV format.
"""
import argparse
import logging
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

# the 18 training pairs (old 10-20 names, as EDFReader uses)
PAIRS = [('FP1', 'F7'), ('F7', 'T3'), ('T3', 'T5'), ('T5', 'O1'),
         ('FP1', 'F3'), ('F3', 'C3'), ('C3', 'P3'), ('P3', 'O1'),
         ('FP2', 'F4'), ('F4', 'C4'), ('C4', 'P4'), ('P4', 'O2'),
         ('FP2', 'F8'), ('F8', 'T4'), ('T4', 'T6'), ('T6', 'O2'),
         ('FZ', 'CZ'), ('CZ', 'PZ')]
MODEL_FILES = {
    'LR': 'lr_chbmit_boruta.bin',
    'MLP': 'mlp_chbmit_boruta.bin',
    'XGB': 'xgb_chbmit_boruta.bin',
}
# deep models: file name prefix
DEEP_MODELS = {'CNN': 'cnn', 'EEGNET': 'eegnet', 'CONVLSTM': 'convlstm',
               'CONVTRANSFORMER': 'convtransformer'}


def save_edf(path, data, fs, signal_header, file_header):
    """epilepsy2bids' saveEdf, but accepts flat channels (TUH)."""
    import pyedflib
    headers = []
    for (a, b), sig in zip(PAIRS, data):
        h = dict(signal_header)
        h['label'], h['sample_frequency'] = f'{a}-{b}', fs
        h['physical_min'] = int(np.floor(np.min(sig)))
        h['physical_max'] = max(int(np.ceil(np.max(sig))),
                                h['physical_min'] + 1)
        headers.append(h)
    pyedflib.highlevel.write_edf(path, data, headers, file_header)


def to_bipolar_edfs(edf_in: str, out_dir: str, chunk_s: int):
    """SzCORE EDF -> bipolar EDFs of chunk_s seconds (1 h, as the CHB-MIT
    recordings), read one chunk at a time to bound memory. Returns the
    paths and the recording duration in seconds."""
    import pyedflib
    from epilepsy2bids.eeg import Eeg

    dbanana = [p.upper() for p in Eeg.BIPOLAR_DBANANA]  # T3/T5 names
    order = [dbanana.index(f'{a}-{b}') for a, b in PAIRS]
    with pyedflib.EdfReader(edf_in) as edf:
        labels = edf.getSignalLabels()
        first = labels[0].upper()
        if first in (Eeg.ELECTRODES_10_20[0].upper(),
                     f'{Eeg.ELECTRODES_10_20[0].upper()}-AVG'):
            montage, electrodes = Eeg.Montage.UNIPOLAR, Eeg.ELECTRODES_10_20
        elif first == dbanana[0]:
            montage, electrodes = Eeg.Montage.BIPOLAR, Eeg.BIPOLAR_DBANANA
        else:
            raise ValueError(f'Unrecognized first channel {labels[0]}')
        index = []
        for electrode in electrodes:
            try:
                index.append(Eeg._findChannelIndex(labels, electrode, montage))
            except ValueError:   # missing electrode -> zeros
                print(f'Missing electrode {electrode} in {edf_in}: zeros')
                index.append(None)
        ref = next(i for i in index if i is not None)
        fs = edf.getSampleFrequency(ref)
        n = int(edf.getNSamples()[ref])
        signal_header, file_header = edf.getSignalHeader(ref), edf.getHeader()
        if montage is Eeg.Montage.UNIPOLAR:
            names = [e.upper() for e in electrodes]
            reref = np.zeros((len(dbanana), len(electrodes)))
            for i, pair in enumerate(dbanana):
                a, b = pair.split('-')
                reref[i, names.index(a)], reref[i, names.index(b)] = 1, -1
        step = int(round(chunk_s * fs))
        bounds = list(range(0, n, step)) + [n]
        if len(bounds) > 2 and bounds[-1] - bounds[-2] < 60 * fs:
            del bounds[-2]
        paths = []
        for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            x = np.array([edf.readSignal(i, a, b - a) if i is not None
                          else np.zeros(b - a) for i in index])
            if montage is Eeg.Montage.UNIPOLAR:
                x = reref @ x     # exact: (a - avg) - (b - avg) = a - b
            paths.append(os.path.join(out_dir, f'chunk{k:03d}.edf'))
            save_edf(paths[-1], x[order], fs, signal_header, file_header)
            del x
    return paths, n / fs


def extract_features(edf: str, nproc: int, raw: bool = False):
    """PySeizure extraction with the training config: one row per 1 s
    window (raw: one row per window and channel)."""
    import pandas as pd
    import chbmit_pipeline as sc
    from pyseizure.data_classes.feature import Feature  # noqa: F401
    from pyseizure.preprocessing.edf_reader import EDFReader
    from pyseizure.preprocessing.feature_engineering.feature_extractor \
        import FeatureExtractor
    from pyseizure.data_classes.montage import Montage

    mp.cpu_count = lambda: nproc
    config = sc.make_config('extract', False, raw=raw)
    edf_config, features = config['edf_reader'], config['features']
    reader = EDFReader(
        epoch=edf_config['epoch'], frequency=edf_config['frequency'],
        external_annotation=edf_config['external_annotation'],
        annotation_labels=edf_config['annotation_labels'],
        single_channel=config['single_channel'],
        save_result=edf_config['save_result'],
        channels=edf_config['channels'],
        channel_pairs=edf_config['channel_pairs'],
        csd=edf_config['csd'], montage=edf_config['montage'],
        data_augmentation=edf_config['data_augmentation'],
        size_factor=edf_config['size_factor'],
        rereference=edf_config['rereference'],
        generalised=config['generalised'],
        seiz_label=edf_config['seiz_label'],
        artefacts=edf_config['artefacts'])
    # as the CHB-MIT loader builds it, without seizures
    sample = {
        'patient': 'szcore', 'session': '0',
        'montage_type': Montage.BIPOLAR.value, 'edf': edf,
        'length': 0,
        'annotations': (None, None,
                        [{'channel': f'{a}-{b}'} for a, b in PAIRS], False),
    }
    raw_signals = reader.read_signals([sample])
    if not raw_signals:
        raise RuntimeError(f'EDFReader could not read {edf}')
    extractor = FeatureExtractor(
        raw_samples=raw_signals,
        temporal_features=features['temporal'],
        frequency_features=features['frequency'],
        correlation_features=features['correlation'],
        entropy_features=features['entropy'],
        graph_features=features['graph'],
        binary=config['binary'], single_channel=config['single_channel'],
        save_result=True, suffix='_raw' if raw else '_calc',
        artefacts=edf_config['artefacts'],
        generalised=config['generalised'])
    extractor.calculate_features(raw=raw)
    parquet = f'{edf[:-4]}_raw.parquet' if raw else f'{edf[:-4]}_calc_sc.parquet'
    return pd.read_parquet(parquet)


def raw_inputs(df, normaliser, n_channels: int = 18):
    """Raw rows -> (windows, channels, samples), min-max normalised per
    channel, as in training."""
    score_cols = 4 if 'brain_state' in df.columns else 3
    df = df.replace([np.nan, np.inf, -np.inf], 0)
    x = np.asarray(df.iloc[:, :-score_cols].values, dtype='float32')
    if len(x) % n_channels:
        raise RuntimeError(f'{len(x)} raw rows: not a multiple of '
                           f'{n_channels} channels')
    x = x.reshape(-1, n_channels, x.shape[1])
    lo = np.asarray(normaliser.min_max_t.iloc[:, 0], dtype='float32')
    hi = np.asarray(normaliser.min_max_t.iloc[:, 1], dtype='float32')
    return ((x - lo[None, :, None]) / (hi - lo)[None, :, None]).astype('f')


def find_deep_model(models_dir: Path, name: str) -> Path:
    found = sorted(models_dir.glob(f'{DEEP_MODELS[name]}_chbmit*.bin'))
    if len(found) != 1:
        raise RuntimeError(f'{name}: expected one {DEEP_MODELS[name]}_chbmit'
                           f'*.bin in {models_dir}, found {len(found)}')
    return found[0]


def predict_deep(x, models_dir: Path, models, batch: int = 256):
    """Seizure probability per window for each deep model."""
    import torch
    torch.set_num_threads(1)
    probs = {}
    for name in models:
        model = torch.load(find_deep_model(models_dir, name),
                           map_location='cpu', weights_only=False)
        # trained on GPU: move to the CPU
        for module in model.modules():
            if hasattr(module, 'dev'):
                module.dev = torch.device('cpu')
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                y = model(torch.from_numpy(x[i:i + batch]).float())
                out.append(torch.softmax(y, dim=1)[:, 1].numpy())
        probs[name] = np.concatenate(out) if out else np.zeros(0, 'f')
    return probs


def model_inputs(df, fs, normaliser):
    """Feature rows -> model inputs: Boruta selection, then the
    normaliser, as in training."""
    import pandas as pd
    score_cols = 4 if 'brain_state' in df.columns else 3
    df = df.replace([np.nan, np.inf, -np.inf], 0)
    sample = df.iloc[:, :-score_cols]
    names = list(sample.loc[:, fs.get_selected()].columns)
    x = fs.transform(sample.values)
    out = []
    for i in range(0, len(x), 2000):      # normaliser works row by row
        part = normaliser.transform(pd.DataFrame(x[i:i + 2000],
                                                 columns=names))
        if part.shape[1] != len(names):
            raise RuntimeError('normaliser dropped all-NaN columns: '
                               f'{part.shape[1]} of {len(names)} left')
        out.append(np.array(part.values, dtype='f'))
    return np.concatenate(out), names


def predict(x, names, models_dir: Path, models):
    """Seizure probability per window for each model."""
    import torch
    import xgboost as xgb
    probs = {}
    for name in models:
        path = models_dir / MODEL_FILES[name]
        if name == 'XGB':
            booster = xgb.Booster()
            booster.load_model(str(path))
            if booster.feature_names and list(booster.feature_names) != names:
                raise RuntimeError('XGB model expects other feature columns')
            probs[name] = booster.predict(xgb.DMatrix(
                x, feature_names=booster.feature_names and names))
        else:
            model = torch.load(path, map_location='cpu', weights_only=False)
            model.eval()
            with torch.no_grad():
                out = model(torch.from_numpy(x).unsqueeze(1)).squeeze(1)
                probs[name] = torch.softmax(out, dim=1)[:, 1].numpy()
    return probs


def to_events_tsv(mask: np.ndarray, duration: float, tsv: str):
    from epilepsy2bids.annotations import Annotations
    from timescoring.annotations import Annotation
    events = Annotation(mask.astype(bool), 1).events
    os.makedirs(os.path.dirname(os.path.abspath(tsv)), exist_ok=True)
    Annotations.loadEvents(events, duration).saveTsv(tsv)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('input', help='SzCORE BIDS EDF')
    p.add_argument('output', help='events TSV to write')
    p.add_argument('--models-dir', default=os.environ.get(
        'PYSEIZURE_MODELS', 'output/models'))
    p.add_argument('--models', default=os.environ.get(
        'PYSEIZURE_VOTE', 'LR,XGB,MLP'),
        help='models in the mean vote (default LR,XGB,MLP); also CNN, '
             'EEGNET, CONVLSTM, CONVTRANSFORMER')
    p.add_argument('--reuse-probs', default='',
                   help='an .npz of --save-probs: take the probabilities of '
                        'the models it holds instead of computing them')
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--nproc', type=int,
                   default=int(os.environ.get('PYSEIZURE_NPROC', 1)))
    p.add_argument('--chunk', type=int, default=3600,
                   help='process the recording in pieces of this many '
                        'seconds (bounds memory, ~1.3 GB per hour)')
    p.add_argument('--save-probs', action='store_true',
                   help='also write OUTPUT.npz with per-window probabilities')
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    mp.set_start_method('fork', force=True)

    import joblib
    from pyseizure.helpers.metrics import PostProcessor

    models_dir = Path(args.models_dir)
    models = [m.strip().upper() for m in args.models.split(',')]
    unknown = [m for m in models if m not in MODEL_FILES and m not in DEEP_MODELS]
    if unknown:
        raise SystemExit(f'unknown model(s): {unknown}')
    reused = {}
    if args.reuse_probs and os.path.exists(args.reuse_probs):
        saved = np.load(args.reuse_probs)
        reused = {m: saved[m] for m in models if m in saved.files}
    feat = [m for m in models if m in MODEL_FILES and m not in reused]
    deep = [m for m in models if m in DEEP_MODELS and m not in reused]
    if feat:
        normaliser = joblib.load(models_dir / 'normaliser_calc_chbmit.joblib')
        fs = joblib.load(models_dir / 'fs_LR_chbmit.joblib')
    if deep:
        normaliser_raw = joblib.load(models_dir / 'normaliser_raw_chbmit.joblib')
        for m in deep:
            find_deep_model(models_dir, m)       # fail before the work

    tmp = tempfile.mkdtemp(prefix='szcore_')
    try:
        chunks, duration = to_bipolar_edfs(args.input, tmp, args.chunk)
        parts = []
        for edf in chunks:
            part = {}
            if feat:
                df = extract_features(edf, args.nproc)
                x, names = model_inputs(df, fs, normaliser)
                part.update(predict(x, names, models_dir, feat))
                del df, x
            if deep:
                df = extract_features(edf, args.nproc, raw=True)
                x = raw_inputs(df, normaliser_raw)
                part.update(predict_deep(x, models_dir, deep))
                del df, x
            parts.append(part)
            for f in os.listdir(tmp):         # keep /tmp small
                if f.startswith(os.path.basename(edf)[:-4]):
                    os.remove(os.path.join(tmp, f))
        probs = {m: np.concatenate([p[m] for p in parts]) for m in feat + deep}
        probs.update(reused)
        lengths = {m: len(v) for m, v in probs.items()}
        if len(set(lengths.values())) > 1:
            raise RuntimeError(f'different numbers of windows: {lengths}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    score = np.mean([probs[m] for m in models], axis=0)
    n_sec = int(duration)
    if abs(len(score) - np.ceil(duration)) > 1:
        logging.warning(f'{args.input}: {len(score)} windows for '
                        f'{duration:.1f} s')
    binary = (score >= args.threshold).astype(int)
    # label-free post-processing
    binary = PostProcessor(None, binary).process(tolerance=1, array=binary)
    mask = np.zeros(n_sec, dtype=int)
    k = min(n_sec, len(binary))
    mask[:k] = binary[:k]
    to_events_tsv(mask, duration, args.output)
    if args.save_probs:
        np.savez(f'{args.output}.npz', score=score, **probs)
    print(f'{args.input}: {len(score)} windows, '
          f'{int(mask.sum())} s flagged -> {args.output}')


if __name__ == '__main__':
    main()
