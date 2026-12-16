# DBConformer

Reimplementation of DBConformer (Wang et al., IEEE JBHI 2026), trained on neonatal EEG (NICU) and evaluated with the SzCORE framework on Siena, CHB-MIT, TUH and SeizeIT1.

- Paper: [arXiv 2506.21140](https://arxiv.org/abs/2506.21140)
- Official code and supplementary material: [github.com/wzwvv/DBConformer](https://github.com/wzwvv/DBConformer) (we used commit `02cf632`)

The trained weights are in `models/dbconformer_nicu_final.pt`, so no training is needed to detect seizures.

## To run with Docker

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
| NICU | training | [Zenodo 4940267](https://zenodo.org/records/ | 
Trained on NICU rather than CHSZ since NICU provides continuous EDF recordings at 256 Hz, like SzCORE. CHSZ only contains pre-cut 4 s windows at a higher sampling rate. |4940267) |
| Siena (BIDS) | evaluation | [Zenodo 10640762](https://zenodo.org/records/10640762) |
| CHB-MIT (BIDS) | evaluation | [Zenodo 10259996](https://zenodo.org/records/10259996) |

Recordings must be sampled at 256 Hz, with either the 19 electrodes in common average reference or the 18 bipolar channels.

## Pipeline

1. **Reading and pre-processing** (`szcore_lecture.py`): transforms the data into 18 bipolar channels, 4 s windows, 50 Hz notch and 0.5–50 Hz band-pass.
2. **Prediction** (`szcore_prediction.py`): gives one seizure probability per window.
3. **Post-processing** (`szcore_postprocessing.py`): uses moving average over 3 windows, threshold at 0.5, merging of consecutive windows, removal of events shorter than 10 s.

## Design choices

The paper does not release its NICU data loader or its trained weights, and leaves several details open. These are the choices we made.

**Data and training**

| Choice | Reason |
|---|---|
| 40 babies, 55,157 windows | These are the babies with seizures annotated by all three experts. The paper reports 39 babies and 52,534 windows; we could not explain the difference. |
| Standard longitudinal bipolar montage (18 pairs) | The paper does not list its pairs, so we assumed the banana montage. |
| Notch at 50 Hz (Q = 30) and 4th-order Butterworth, zero phase, applied to each window | The paper gives the frequencies, but not the filter type or order. |
| Seizure label by majority vote of the 3 experts for each second, with at least 2 seizure seconds out of 4 for a window | The paper does not say how to go from seconds to windows. |
| Flat windows kept, no amplitude normalisation, no class weights | The paper does not mention any of these steps. |
| No validation set: we keep the model of the last epoch | Same as the official code. |
| Final model trained on all 40 babies with seed 1 | SzCORE needs a single model. |
| Both weighted and binary F1 computed | The paper's text and supplement define F1 differently. |

**Differences from the official model code**

| Choice | Reason |
|---|---|
| The signal is cropped to 8 × 128 samples | The official code always removes the last sample, which gives 7 patches instead of 8 and crashes with 1024 samples. |
| 10 attention heads | The supplement says 2, but the official code uses 10. |

With the same weights, our model gives the same outputs as the official one (`tests/test_model.py`).

**SzCORE evaluation**

| Choice | Reason |
|---|---|
| Same preprocessing as for NICU | The model must see the same kind of input as in training. |
| Threshold of 0.5 | Same decision rule as in training. |
| Moving average over 3 windows | Removes isolated peaks. |
| Events shorter than 10 s removed | Usual minimum duration of a seizure. We set it after looking at one Siena recording, before computing any full-dataset score. |
| Gaps between events not filled | The SzCORE scorer already merges events less than 90 s apart. |
| No tuning on Siena, CHB-MIT, TUH or SeizeIT1 | They are our test sets. |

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
| TUH | 0.86 | 0.16 | 0.20 | 205 |
| SeizeIT1 | 0.91 | 0.01 | 0.01 | 208 |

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

`tests/test_model.py` compares our model with the official code. It is skipped unless the official repository is cloned first:

```bash
git clone https://github.com/wzwvv/DBConformer external/DBConformer_officiel
git -C external/DBConformer_officiel checkout 02cf632
```

## Structure

```text
DBConformer/
├── Dockerfile            # Docker image for SzCORE (code + weights)
├── requirements.txt      # Python dependencies
├── conftest.py           # lets pytest find src/ from any folder
├── src/                  # all the code (see table below)
├── models/               # trained weights (dbconformer_nicu_final.pt)
├── tests/                # automatic tests (pytest)
├── scitas/               # job scripts for the Kuma cluster
├── notebooks/            # exploration scripts (.py), they create the figures
├── reports/figures/      # figures produced by notebooks/
├── results/
│   ├── loso_kuma/        # leave-one-subject-out scores on NICU, per baby
│   ├── rcp/              # SzCORE predictions (.tsv) and scores, per dataset
│   └── szcore_siena_mini/  # check of the SzCORE chain on one Siena recording (notebooks/03_noter_siena.py)
├── data/                 # NICU data, downloaded locally (not on GitHub)
├── logs/                 # Kuma job logs (not on GitHub)
└── external/             # optional copy of the official code, for tests/test_model.py (not on GitHub)
```

| File in `src/` | Role |
|---|---|
| `nicu_preprocessing.py` | turns the recording of one baby into labelled windows |
| `preparer_donnees.py` | preprocesses all the babies and saves them |
| `model.py` | DBConformer model |
| `entrainement_loso.py` | leave-one-subject-out training and evaluation |
| `resumer_resultats.py` | averages the leave-one-subject-out scores |
| `entrainement_final.py` | trains the final model and saves its weights |
| `szcore_lecture.py` | reads and preprocesses a SzCORE recording |
| `szcore_prediction.py` | computes the seizure probability of each window |
| `szcore_postprocessing.py` | turns the probabilities into seizure events and writes the `.tsv` file |
| `szcore_dataset.py` | runs the three previous steps on a whole dataset |

## Licence

The original [DBConformer implementation](https://github.com/wzwvv/DBConformer) is distributed under the [PolyForm Noncommercial Licence 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0).

The adapted implementation is provided for academic and non-commercial research purposes, subject to the applicable terms of the original licence.
