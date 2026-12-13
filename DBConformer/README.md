# DBConformer

Reimplementation of DBConformer (Wang et al., IEEE JBHI 2026), trained on neonatal EEG (NICU) and evaluated with the SzCORE framework on Siena and CHB-MIT.

The trained weights are in `models/dbconformer_nicu_final.pt`, so no training is needed to detect seizures.

## Quick start with Docker

Run everything from `DBConformer/`.

**1. Build the image**

```bash
docker build -t dbconformer .
```

**2. Detect the seizures**

Replace `/path/to/dataset` with a BIDS dataset (`sub-XX/ses-XX/eeg/*_eeg.edf`).

```bash
mkdir -p output
docker run --rm -v /path/to/dataset:/data:ro -v "$(pwd)/output":/output dbconformer
```

This writes one `_events.tsv` per recording in `output/`. On Linux, add `--user $(id -u):$(id -g)` after `--rm` if the container cannot write there.

**3. Compute the SzCORE scores**

```bash
docker run --rm -v /path/to/dataset:/data:ro -v "$(pwd)/output":/output dbconformer python -m szcore_evaluation /data /output /output/score.json
```

## Without Docker

With Python 3.12:

```bash
pip install -r requirements.txt
python3 -m src.szcore_dataset /path/to/dataset output
python3 -m szcore_evaluation /path/to/dataset output output/score.json
```

## Datasets

| Dataset | Use | Source |
|---|---|---|
| NICU | training | [Zenodo 4940267](https://zenodo.org/records/4940267) |
| Siena (BIDS) | evaluation | [Zenodo 10640762](https://zenodo.org/records/10640762) |
| CHB-MIT (BIDS) | evaluation | [Zenodo 10259996](https://zenodo.org/records/10259996) |

Recordings must be sampled at 256 Hz, with either the 19 electrodes in common average reference or the 18 bipolar channels.

## Pipeline

1. **Reading and pre-processing** (`szcore_lecture.py`): transforms the data into 18 bipolar channels, 4 s windows, 50 Hz notch and 0.5–50 Hz band-pass.
2. **Prediction** (`szcore_prediction.py`): gives one seizure probability per window.
3. **Post-processing** (`szcore_postprocessing.py`): uses moving average over 3 windows, threshold at 0.5, merging of consecutive windows, removal of events shorter than 10 s.

## Results

Window-based scores on NICU, leave-one-subject-out over 40 babies (mean ± std over 5 seeds):

| | AUC | Weighted F1 | Balanced accuracy |
|---|---|---|---|
| Ours | 75.45 ± 0.21 | 76.52 ± 1.03 | 64.73 ± 0.74 |
| Paper | 72.08 | 79.23 | 65.21 |

The scores per baby are in `results/loso_kuma/`. They can be averaged with `python3 -m src.resumer_resultats "results/loso_kuma/loso_reference_b*.csv"`.

Event-based SzCORE scores, averaged over subjects:

| Dataset | Sensitivity | Precision | F1 | False alarms per day |
|---|---|---|---|---|
| Siena | 0.84 | 0.08 | 0.11 | 179 |
| CHB-MIT | 0.99 | 0.03 | 0.05 | 271 |

The full scores and the predicted events are in `results/rcp/`.

## Reproducing the training

```bash
bash scitas/telecharger_nicu.sh
python3 -m src.preparer_donnees
python3 -m src.entrainement_loso --graines 1 2 3 4 5 --nom reference
python3 -m src.entrainement_final
```

These commands download NICU (about 3 GB), preprocess the 40 babies, run the leave-one-subject-out evaluation, and train the final model on all babies. A GPU is recommended: the final training took 10 minutes on an NVIDIA L40S.

We trained on the EPFL Kuma cluster (job scripts in `scitas/`) and ran the SzCORE evaluation with the Docker image on the EPFL RCP cluster.

## Tests

```bash
python3 -m pytest tests
```

## Structure

| Folder | Content |
|---|---|
| `src/` | preprocessing, model, training, SzCORE pipeline |
| `models/` | trained weights |
| `tests/` | automatic tests |
| `notebooks/` | exploration scripts |
| `results/` | predictions and scores |
| `scitas/` | training scripts for the Kuma cluster |
