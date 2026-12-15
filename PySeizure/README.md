# PySeizure: reproduction on CHB-MIT and evaluation on SzCORE

Goal: retrain PySeizure (Chybowski et al., [*PySeizure*](https://arxiv.org/abs/2508.07253), 2025) on CHB-MIT as faithfully as possible, without the authors' weights, and measure it on the SzCORE benchmark without any tuning. Every change below is needed to run the code, forced by resources, or required by SzCORE.

## 1. Pipeline

1. **Features**: all CHB-MIT recordings (raw PhysioNet), 683 of 686 (chb12_27/28/29 have another montage): PySeizure features for LR, XGB, MLP; the filtered signal for the 4 deep models (CNN, EEGNet, ConvLSTM, ConvTransformer).
2. **Split by patient**: train chb01–18 + chb21 (chb21 is chb01 recorded later), validation chb19–20, test chb22–24.
3. **Training** of the 7 models (feature models on CPU, deep models on GPU), then **test** on chb22–24, compared with the paper's Table B4.
4. **SzCORE**: each recording of Siena, TUH, SeizeIT and Dianalund → events TSV with the 7 models and their votes → scored with `szcore-evaluation`. CHB-MIT is not scored on SzCORE: it is the training set.

## 2. Deviations from the paper

| Paper                                                      | Here                                                                                   | Why                                                                                                                               |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| temporal, frequency, connectivity, graph, entropy features | temporal + frequency only (27 families, 1620 columns)                                  | the coherence graph alone ≈ 74 min CPU per hour of EEG                                                                           |
| 3-fold cross-validation                                    | 1 patient split, test chb22–24                                                        | time                                                                                                                              |
| Optuna (12 trials) per model and fold                      | code defaults, 30 epochs                                                               | time                                                                                                                              |
| ×4 augmentation, artefact epochs excluded                 | neither                                                                                | time                                                                                                                              |
| XGBoost `binary:hinge`                                   | `binary:logistic`                                                                    | hinge with the untuned defaults predicted every window as seizure (AUC 0.5); logistic also gives probabilities for voting and ROC |
| post-processing with the true labels (Table 5)             | label-free part only (drop single-window detections, fill single-window gaps), and raw | a benchmark cannot use labels                                                                                                     |
| window metrics on CHB-MIT / TUSZ                           | also SzCORE event and sample scoring on 4 datasets                                     | the project's question                                                                                                            |

Boruta keeps the paper's `max_iter` 20. Our own runner replaces ESL's private `szcore-rcp` pipeline: same contract (one EDF in, one TSV out) and the same `szcore-evaluation` call, so scores are comparable with the leaderboard. Threshold 0.5 everywhere; no setting was chosen on SzCORE results.

Code fixes needed to run (no effect on the method): CHB-MIT seizure files `.seizure` → `.seizures`, CPU fallback without `cupy`, hung extraction on a crashed worker, NumPy 2 / torch 2.1 / XGBoost API changes, a crash on flat windows (`signal_monotony`, `_calculate_score`), single-batch epochs in the deep models' loss logging. Added: saving test predictions, `--resume`, raw-signal mode, GPU jobs, sharding.

## 3. From SzCORE to PySeizure (`scripts/szcore_predict.py`)

SzCORE gives one BIDS EDF per recording (19 electrodes, average reference, 256 Hz) and expects one `*_events.tsv` of detected seizures. Scoring: events with 30 s / 60 s tolerance and false alarms per 24 h, plus per-second sample scoring, averaged over subjects.

| SzCORE                           | PySeizure (as trained)                                                                                                        |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| 19 electrodes, average reference | the 18 bipolar training pairs, by subtraction (exact: the average cancels); a missing electrode is zeros                      |
| recording of any length          | read in 1 h pieces, like the training files (same amplitude normalisation, bounded memory)                                    |
| –                               | same filters and 1 s windows; features + Boruta + normaliser (LR, XGB, MLP) or filtered signal + raw normaliser (deep models) |
| –                               | probability per second, votes, threshold 0.5, label-free post-processing                                                      |
| events TSV                       | per-second 0/1 → events → `*_events.tsv`                                                                                  |

Checks: features of a converted recording vs the training parquet differ by 1.5e-4 (median relative); model inputs identical to training (max difference 0); identical 0/1 predictions on a held-out CHB-MIT recording.

## 4. Results

### CHB-MIT test patients chb22–24

283,888 windows of 1 s, 1,539 seizure (0.54 %), the same for all 7 models; raw outputs, threshold 0.5 (`results/chbmit/full_metrics.csv`).

| Model            | Sensitivity | Specificity | Precision | F1    | ROC AUC | PR-AUC | False positives |
| ---------------- | ----------- | ----------- | --------- | ----- | ------- | ------ | --------------- |
| LR               | 0.747       | 0.904       | 0.041     | 0.077 | 0.885   | 0.147  | 27,075          |
| MLP              | 0.863       | 0.886       | 0.040     | 0.076 | 0.935   | 0.168  | 32,143          |
| XGB              | 0.576       | 0.969       | 0.093     | 0.160 | 0.862   | 0.339  | 8,640           |
| CNN              | 0.771       | 0.851       | 0.027     | 0.053 | 0.879   | 0.088  | 42,136          |
| EEGNet           | 0.690       | 0.826       | 0.021     | 0.041 | 0.797   | 0.068  | 49,011          |
| ConvLSTM         | 0.812       | 0.892       | 0.039     | 0.075 | 0.913   | 0.104  | 30,453          |
| ConvTransformer  | 0.543       | 0.950       | 0.056     | 0.102 | 0.891   | 0.078  | 14,000          |
| Binary vote of 7 | 0.811       | 0.936       | 0.065     | 0.120 | 0.873   | 0.053  | 18,088          |
| Mean vote of 7   | 0.813       | 0.945       | 0.075     | 0.137 | 0.937   | 0.210  | 15,426          |

#### Against the paper's Table B4

*Table B4 of the PySeizure paper: CHB-MIT, no post-processing, mean (std) over 3 folds*

![Table B4](image/REPRODUCTION_NOTES/1797294182489.png)

Our test set in the paper's metric definitions (`results/chbmit/paper_comparison.csv`): "Sensitivity" is accuracy, "Specificity" balanced accuracy, precision and F1 are averaged over the two classes, PR-AUC is the area under the precision-recall curve. ▲ / ▼: ours more than 2 standard deviations above / below the paper's mean.

| Model            |       | ROC AUC            | "Sensitivity" (accuracy) | "Specificity" (balanced acc.) | Precision (macro)  | F1 (macro)         | PR-AUC             | MSE                |
| ---------------- | ----- | ------------------ | ------------------------ | ----------------------------- | ------------------ | ------------------ | ------------------ | ------------------ |
| LR               | ours  | **0.885**    | **0.903**          | **0.825**               | **0.520**    | **0.513**    | **0.146** ▼ | **0.124**    |
|                  | paper | 0.868 ± 0.091     | 0.816 ± 0.091           | 0.799 ± 0.047                | 0.539 ± 0.025     | 0.517 ± 0.064     | 0.352 ± 0.041     | 0.135 ± 0.061     |
| MLP              | ours  | **0.935**    | **0.886**          | **0.875**               | **0.519** ▼ | **0.508** ▼ | **0.168** ▼ | **0.115**    |
|                  | paper | 0.927 ± 0.054     | 0.891 ± 0.026           | 0.857 ± 0.064                | 0.550 ± 0.010     | 0.562 ± 0.024     | 0.453 ± 0.038     | 0.090 ± 0.020     |
| XGB              | ours  | **0.862**    | **0.967**          | **0.773**               | **0.545** ▼ | **0.572** ▼ | **0.338** ▼ | **0.054** ▲ |
|                  | paper | 0.877 ± 0.040     | 0.970 ± 0.011           | 0.861 ± 0.063                | 0.649 ± 0.029     | 0.707 ± 0.039     | 0.546 ± 0.055     | 0.030 ± 0.010     |
| CNN              | ours  | **0.879**    | **0.850**          | **0.811**               | **0.513**    | **0.486**    | **0.091**    | **0.148**    |
|                  | paper | 0.886 ± 0.057     | 0.802 ± 0.232           | 0.765 ± 0.079                | 0.525 ± 0.028    | 0.478 ± 0.115     | 0.108 ± 0.088    | 0.132 ± 0.149    |
| EEGNet           | ours  | **0.797**    | **0.826**          | **0.758**               | **0.510**    | **0.473**    | **0.176**    | **0.143**    |
|                  | paper | 0.806 ± 0.065    | 0.902 ± 0.102           | 0.724 ± 0.066                | 0.526 ± 0.031    | 0.515 ± 0.069     | 0.188 ± 0.155    | 0.080 ± 0.080    |
| ConvLSTM         | ours  | **0.913**    | **0.892**          | **0.852**               | **0.519**    | **0.509**    | **0.103**    | **0.120**    |
|                  | paper | 0.907 ± 0.041    | 0.929 ± 0.069          | 0.757 ± 0.098                | 0.540 ± 0.050     | 0.543 ± 0.087     | 0.245 ± 0.174    | 0.058 ± 0.053     |
| ConvTransformer  | ours  | **0.891**    | **0.948**          | **0.746** ▲            | **0.527**    | **0.538**    | **0.078**    | **0.105**    |
|                  | paper | 0.785 ± 0.056    | 0.831 ± 0.169          | 0.682 ± 0.015                | 0.512 ± 0.013     | 0.471 ± 0.071    | 0.051 ± 0.040     | 0.107 ± 0.093    |
| Binary vote of 7 | ours  | **0.873** ▲ | **0.935**          | **0.873** ▲            | **0.532**    | **0.543**    | **0.438**    | **0.065**    |
|                  | paper | 0.583 ± 0.053     | 0.968 ± 0.024           | 0.583 ± 0.053                | 0.691 ± 0.141     | 0.576 ± 0.077     | 0.297 ± 0.148     | 0.032 ± 0.024     |
| Mean vote of 7   | ours  | **0.937**    | **0.945** ▼       | **0.879** ▲            | **0.537**    | **0.554**    | **0.210**    | **0.101** ▲ |
|                  | paper | 0.904 ± 0.059     | 0.975 ± 0.014           | 0.631 ± 0.100                | 0.714 ± 0.124     | 0.603 ± 0.074     | 0.380 ± 0.187     | 0.038 ± 0.026     |

- **Ranking is reproduced**: ROC AUC within one standard deviation of the paper for every model except ConvTransformer (higher: 0.891 against 0.785).
- **The deep models match the paper** on every metric (their fold standard deviations are large), except ConvTransformer's balanced accuracy (higher).
- **The feature models raise more false alarms**: balanced accuracy equal or higher, but precision, F1 and PR-AUC 2–7 standard deviations lower for MLP and XGB. The paper's votes are the opposite: accuracy 0.97 but balanced accuracy 0.58–0.63, i.e. they seldom predict seizure.
- **Likely causes** (not tested): fewer features, no tuning, no augmentation, and other test patients with another seizure prevalence. Precision, F1 and PR-AUC depend on prevalence; ROC AUC and balanced accuracy, which match, do not.

### SzCORE (threshold 0.5)

Event F1 with the label-free post-processing (`results/szcore/szcore_comparison.csv`, every metric and the raw outputs there):

| Model            | Siena | TUH   | SeizeIT | Dianalund |
| ---------------- | ----- | ----- | ------- | --------- |
| LR               | 0.118 | 0.164 | 0.010   | 0.023     |
| MLP              | 0.169 | 0.174 | 0.014   | 0.024     |
| XGB              | 0.176 | 0.160 | 0.029   | 0.033     |
| CNN              | 0.104 | 0.135 | 0.021   | 0.026     |
| EEGNet           | 0.084 | 0.164 | 0.008   | 0.020     |
| ConvLSTM         | 0.072 | 0.089 | 0.021   | 0.034     |
| ConvTransformer  | 0.094 | 0.119 | 0.016   | 0.030     |
| Binary vote of 7 | 0.099 | 0.142 | 0.034   | 0.033     |
| Mean vote of 7   | 0.124 | 0.149 | 0.033   | 0.030     |

Window ROC AUC (raw probabilities):

| Model           | Siena | TUH   | SeizeIT | Dianalund |
| --------------- | ----- | ----- | ------- | --------- |
| LR              | 0.711 | 0.645 | 0.658   | 0.703     |
| MLP             | 0.793 | 0.699 | 0.726   | 0.758     |
| XGB             | 0.809 | 0.681 | 0.749   | 0.733     |
| CNN             | 0.803 | 0.731 | 0.757   | 0.756     |
| EEGNet          | 0.498 | 0.530 | 0.537   | 0.579     |
| ConvLSTM        | 0.816 | 0.732 | 0.764   | 0.757     |
| ConvTransformer | 0.691 | 0.569 | 0.653   | 0.646     |
| Mean vote of 7  | 0.789 | 0.713 | 0.748   | 0.774     |

- **No generalisation**: window ROC AUC drops from 0.80–0.94 on CHB-MIT to 0.65–0.82 (EEGNet: chance), as in the paper's own cross-dataset test (TUSZ → CHB-MIT, 0.54–0.67).
- **False alarms, not missed seizures**: event sensitivity up to 0.97, but 25–300 false alarms per 24 h.
- **Deep models do not help event F1**: ConvLSTM ranks windows best but rarely crosses 0.5 out of distribution; EEGNet flags almost everything. Adding them to the vote halves false alarms and lowers sensitivity.

## 5. Scripts

| File                           | Role                                                               |
| File                            | Role                                                                               |
| ------------------------------- | ---------------------------------------------------------------------------------- |
| `scripts/chbmit_pipeline.py`  | PySeizure configuration; stages extract / split / train                            |
| `scripts/download_weights.py` | Download the pretrained weights (hosted as a GitHub release) as a zip file, 101 MB |
| `scripts/submit_rcp.sh`       | submits a stage as a `runai` job                                                 |
| `scripts/run_extract.sh`      | runs a stage inside the container (also szcore, rescore, gpucheck)                 |
| `scripts/szcore_predict.py`   | SzCORE EDF → events TSV with the trained models                                   |
| `scripts/szcore_evaluate.py`  | `szcore-evaluation` with szcore-rcp's parameters                                 |
| `scripts/szcore_rescore.py`   | scores each model and vote, raw and post-processed                                 |
| `scripts/npz_metrics.py`      | CHB-MIT test metrics, in both definitions                                          |
| `scripts/szcore_compare.py`   | one CSV of every model × output × SzCORE dataset                                 |
| `scripts/paper_table.py`      | paper-definition metrics on CHB-MIT and SzCORE                                     |

## 6. How to reproduce

From the repository root, with `runai` (CLI v1) and Docker, inside the EPFL network. Results go to `/mnt/course-cs-433/rcp-caas-cs-433-g02/scratch-g02/pyseizure/$RUN`, logs to `$RUN/logs/`. A job stopped by the 12 h limit resumes when the same command is submitted again.

### 6.1 Image

```bash
runai login && runai config project course-cs-433-plumart
docker login registry.rcp.epfl.ch
export RUN=full TAG=v15
docker build --platform linux/amd64 -t registry.rcp.epfl.ch/rcp-caas-cs-433-g02/pyseizure:$TAG .
docker push registry.rcp.epfl.ch/rcp-caas-cs-433-g02/pyseizure:$TAG
```

`requirements.txt` pins the packages of image v14, used for every reported result (built from unpinned requirements; later tags only replaced the code). The build needs ~30 GB of disk. Use a new tag for every rebuild.

### 6.2 Features and split

```bash
P1="chb01 chb02 chb03 chb04 chb05 chb06 chb07"
P2="chb08 chb09 chb10 chb11 chb12 chb13 chb14 chb15 chb16 chb17 chb18"
P3="chb19 chb20 chb21 chb22 chb23 chb24"
for p in "$P1" "$P2" "$P3"; do
  bash scripts/submit_rcp.sh extract "$p"
  RAW=1 bash scripts/submit_rcp.sh extract "$p"
done
bash scripts/submit_rcp.sh split
RAW=1 bash scripts/submit_rcp.sh split
```

Each log ends with `extracted N of M recordings` (683 of 686 in total).

### 6.3 Training

```bash
MODELS=LOGISTIC_REGRESSION bash scripts/submit_rcp.sh train
RAW=1 GPU=1 MODELS=CNN bash scripts/submit_rcp.sh train
```

These first two jobs build the databases, normalisers and Boruta selection (6–9 h). Then:

```bash
for m in XGBOOST MLP; do MODELS=$m bash scripts/submit_rcp.sh train; done
for m in EEGNET CONV_LSTM CONV_TRANSFORMER; do RAW=1 GPU=1 MODELS=$m bash scripts/submit_rcp.sh train; done
```

If a raw job stops before its log shows `Fit normaliser`, delete `$RUN/db_raw/` before resubmitting. Each model writes its test predictions to `$RUN/output/predictions/<MODEL>_chbmit.npz`.

### Model weights

Here, we provide a download script to get our pretrained weights (hosted as a GitHub release: PySeizure weights v1).
Run the following from the `PySeizure` folder: `python scripts/download_weights.py`

They are saved to `weights/`.

### 6.4 SzCORE

The first three lines run on a machine that mounts the scratch folder (e.g. haas).

```bash
R=/mnt/course-cs-433/rcp-caas-cs-433-g02/scratch-g02/pyseizure/$RUN
mkdir -p $R/szcore/models
cp $R/output/models/*_chbmit*.bin $R/output/models/normaliser_*_chbmit.joblib \
   $R/output/models/fs_LR_chbmit.joblib $R/szcore/models/
V=LR,XGB,MLP,CNN,EEGNET,CONVLSTM,CONVTRANSFORMER
for d in siena tuh seizeit dianalund; do
  for i in 1 2 3 4; do
    SHARD=$i/4 CPUS=16 MEM=64G SZCORE_VOTE=$V bash scripts/submit_rcp.sh szcore $d
  done
done
```

The last shard scores the dataset (`$R/szcore/<dataset>/default/<dataset>.json`); if `predicted N of M` shows missing recordings, resubmit a shard.

The szcore stage writes and scores only one output, the mean vote of 7 with post-processing, but it saves every model's probability for each second next to each TSV. The rescore reads these saved probabilities, without running any model again, and scores each model and vote, raw and post-processed (18 outputs), with `szcore-evaluation`; it also computes window-level metrics (ROC AUC, the paper's definitions) → `rescore/summary_<dataset>.*` and `paper_<dataset>.csv`:

```bash
for d in siena tuh seizeit dianalund; do bash scripts/submit_rcp.sh rescore $d; done
```

### 6.5 Tables (locally)

Copy `$R/output/predictions/*.npz` to `results/chbmit/predictions/`, and for each dataset `$R/szcore/<ds>/default/<ds>.json` and `rescore/{summary,paper}_<ds>.*` to `results/szcore/<ds>/` (same layout). Then:

```bash
export PYTHONPATH=.
python scripts/npz_metrics.py results/chbmit/predictions --csv results/chbmit/full_metrics.csv
python scripts/npz_metrics.py results/chbmit/predictions --paper-metrics --csv results/chbmit/paper_comparison.csv
python scripts/szcore_compare.py results/szcore -o results/szcore/szcore_comparison.csv
```

`results/local_test/` holds the first test on a Mac (chb01–03), which only checked that the pipeline runs end to end.
