# PySeizure: reproduction on CHB-MIT and evaluation on SzCORE

Goal: reproduce PySeizure (Chybowski et al., *PySeizure*, 2025) as closely as possible, without the authors' weights, and measure its real performance on the SzCORE benchmark. Not to improve it: every change below is either needed to run the code, forced by resources, or a translation required by SzCORE.

## 1. What was run

| Step                                              | Where                                    | Result                                                             |
| ------------------------------------------------- | ---------------------------------------- | ------------------------------------------------------------------ |
| Smoke test, chb01–03                             | Mac (`scripts/run_smoke.sh`)           | pipeline runs end to end                                           |
| Feature extraction, all CHB-MIT                   | RCP, 8 CPU jobs                          | 683 of 686 recordings (chb12_27/28/29 skipped: other montage)      |
| Training LR, XGB, MLP                             | RCP, `--resume` over several 12 h jobs | models in `full/output/models`, copied to `full/szcore/models` |
| Test on held-out CHB-MIT patients chb22–24       | RCP                                      | window metrics, `scripts/npz_metrics.py`                         |
| SzCORE inference + scoring, Siena (41 recordings) | RCP                                      | `full/szcore/siena/default/siena.json`                           |
| SzCORE inference + scoring, TUH (7361 recordings) | RCP, 3 parallel jobs                     | `full/szcore/tuh/default/tuh.json`                               |
| Rescoring as each PySeizure output                | RCP, `rescore` stage                   | `full/szcore/<dataset>/default/rescore/`                         |

CHB-MIT is **not** scored on SzCORE: it is the training dataset.

## 2. Decisions, in order

1. **Retrain from scratch.** The authors' trained models are not available.
2. **Raw PhysioNet CHB-MIT, not the SzCORE BIDS copy, for training.**
   PySeizure has a loader for the raw format (`chbXX-summary.txt`,
   `.edf.seizures`); the BIDS loader added to the repo is untested.
3. **Feature-based models only (LR, XGB, MLP).** The 4 deep models (CNN, EEGNet, ConvLSTM, ConvTransformer) need a separate raw-signal extraction and GPUs; the course's GPU quota is 0 and the deadline was fixed.
4. **Temporal + frequency features only**, no connectivity / graph / entropy. The coherence graph alone costs ~74 min of CPU per hour of EEG: about a month of CPU time for CHB-MIT.
5. **One patient-wise split instead of 3-fold CV:** train chb01–18 + chb21 (chb21 is chb01 recorded later: same subject), validation chb19–20, test chb22–24.
6. **No Optuna tuning:** each model's default hyperparameters from the code, 30 epochs. (The paper's most common tuned values are available as`PAPER=1`, not run: >12 h of training.)
7. **XGBoost objective `binary:logistic` instead of `binary:hinge`.** With hinge and the untuned defaults (learning rate 0.01, early stopping 50), training stopped at round 50 with best iteration 0 and predicted every window as seizure (AUC 0.5). Logistic also gives the probabilities that mean voting and ROC need.
8. **Boruta `max_iter` 20** (the paper's value): below ~15 Boruta confirms no feature out of ~1600 and the models receive 0 features.
9. **No data augmentation, no artefact marking** (`data_augmentation`,`artefacts` = False): cost; the paper augments ×4 and excludes artefact epochs from training.
10. **Post-processing:** PySeizure's `PostProcessor.metrics_with_drift` (the paper's Section 2.4/4.5, Table 5) moves uncertain windows towards the
    **true** label; it cannot be used on a benchmark. Only its label-free part (`process`: drop single-window detections, fill single-window gaps) is used, and every result is also given without it (the paper's default: "disabled by default"). `npz_metrics.py` reports both (`post`, `postL` = with labels).
11. **SzCORE datasets: Siena and TUH**, the 2 that fit before the deadline (SeizeIT and Dianalund ≈ 4000 h each). TUH is also the paper's cross-dataset target (TUSZ).
12. **Our own runner instead of `szcore-rcp`.** szcore-rcp is ESL's pipeline, tied to its storage, permissions and registry. We reproduce its steps 3–4 (one EDF in → one TSV out, same layout, `xargs -P`, skip finished recordings) and call `szcore-evaluation` with its parameters, so the JSONs are comparable with the results of the leaderboard (`results/` of szcore-rcp).
13. **No tuning on SzCORE.** Threshold 0.5 everywhere; no setting was chosen by looking at Siena or TUH results.

## 3. Deviations from the paper

| Paper                                                          | Here                                                   | Why                                             |
| -------------------------------------------------------------- | ------------------------------------------------------ | ----------------------------------------------- |
| 7 models, majority / mean voting of 7                          | 3 models (LR, XGB, MLP), voting of 3                   | deep models need raw extraction + GPU (quota 0) |
| ~40 features/channel: temporal, frequency, connectivity, graph | 27 families (20 temporal, 7 frequency) → 1620 columns | graph/connectivity cost                         |
| ×4 augmentation (sign flip, time reversal)                    | none                                                   | time                                            |
| artefact epochs excluded from training                         | not marked                                             | time                                            |
| 3-fold CV                                                      | 1 split, test chb22–24                                | time                                            |
| Optuna (12 trials) per model and fold                          | code defaults, 30 epochs                               | time                                            |
| XGB `binary:hinge`                                           | `binary:logistic`                                    | hinge training collapsed (see 2.7)              |
| post-processing with true labels (Table 5)                     | label-free part only, and raw                          | benchmark validity                              |
| evaluated per window on CHB-MIT / TUSZ                         | SzCORE event + sample scoring on Siena, TUH            | the project's question                          |

Code fixes needed to run at all (no effect on the method):
`.seizure` → `.seizures` (the CHB-MIT loader never found the seizure files),`cupy` fallback without GPU, a crashed extraction worker hung the job forever, `results_entropy` unbound with no entropy features, the coherence graph computed even with no graph feature (same output, ~98 % of the time), `np.trapz` (NumPy 2), missing `close()` in the feature selector, `torch.amp.GradScaler` (torch 2.1), `ref=` for XGBoost's evaluation matrix, tree plot without graphviz; deep models: the logged training loss divided by the batch index (crash when an epoch has a single batch; now `max(i, 1)`, logging only), and the missing `output/eval/` folder for their text report. Added: saving test predictions (all 7 models), `--resume`, per-model hyperparameters, raw-signal mode (`--raw` / `RAW=1`), GPU jobs, sharding. For SzCORE recordings: a guard in `FeatureExtractor._calculate_score` (log10 of a zero spread on ~1 s or flat recordings; same value as before otherwise).

## 4. Settings: what PySeizure expects, what SzCORE expects, the translation

### PySeizure (as trained here)

- **Input:** CHB-MIT EDF files, 1 h each, recorded as **18 bipolar channels**
  (double banana: FP1-F7, F7-T7, T7-P7, P7-O1, FP1-F3, …, FZ-CZ, CZ-PZ); labels from `.edf.seizures`, embedded into the EDFs as `seiz`annotations; T7/P7/T8/P8 renamed internally to T3/T5/T4/T6.
- **Preprocessing (EDFReader):** resample to 256 Hz, band-stop 50 Hz and  60 Hz, high-pass 0.6 Hz, amplitude-outlier smoothing with statistics of the whole file read (`_smooth_amplitude`), 1 s epochs (256 samples).
- **Features → model input:** per channel and epoch; NaN/inf → 0; Boruta selection; normaliser fitted on the training set.
- **Output:** a probability per 1 s epoch per model; voting (binary or mean); metrics per epoch; optional post-processing.

### SzCORE

- **Input:** BIDS; one EDF per recording with **19 electrodes of the 10-20 system, common-average referenced** (`Fp1-Avg`, …), 256 Hz; ground truth in `*_events.tsv` (`onset`, `duration`, `eventType` sz/bckg, …,`recordingDuration`).
- **Algorithm contract:** a program that reads one EDF and writes one`*_events.tsv` with the detected seizure events, same layout as the dataset.
- **Scoring (`szcore-evaluation` + `timescoring`):** per recording, then per subject, averaged over subjects. *Sample-based*: per second. *Event-based*: a detection counts if it overlaps a seizure extended by 30 s before / 60 s after; events < 90 s apart merged, longer than 5 min split; false alarms per 24 h. Duration tolerance 300 s (as szcore-rcp).

### Translation (`scripts/szcore_predict.py`)

| SzCORE                           | →                                                                                                                       | PySeizure                                                                                                            |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| 19 electrodes, average reference | bipolar = electrode A − electrode B (the average cancels: exact), same matrix as `epilepsy2bids.reReferenceToBipolar` | the 18 training pairs, CHB-MIT labels, training order                                                                |
| missing electrode                | zeros (as epilepsy2bids)                                                                                                 | –                                                                                                                   |
| recording of any length          | read and processed in **1 h pieces**                                                                               | 1 h, like the training files: same amplitude normalisation, bounded memory (multi-hour files were killed for memory) |
| –                               | `EDFReader` + `FeatureExtractor` with the training configuration (`make_config('extract')`)                        | same features                                                                                                        |
| –                               | Boruta + normaliser exactly as `TorchDataset`                                                                          | same model inputs                                                                                                    |
| –                               | LR/MLP softmax, XGB probability; vote; threshold 0.5; label-free post-processing                                         | 0/1 per second                                                                                                       |
| per-second 0/1                   | → events (`timescoring.Annotation`) → TSV (`epilepsy2bids.Annotations`, `eventType` sz)                          | SzCORE hypothesis                                                                                                    |

Checks: features from a converted recording vs the training parquet: median relative difference 1.5e-4; model inputs identical to `TorchDataset` (max difference 0.0); predicted 0/1 identical on every window of a held-out CHB-MIT recording; reading in pieces gives identical predictions on 1 h files; `vote-mean_post` rescoring reproduces the original TSVs and JSON exactly.

Not translated: the SzCORE label convention at window level (only used for the window metrics of the rescoring: a 1 s window is seizure if its centre is inside an annotated event).

## 5. Results

### CHB-MIT, held-out patients chb22–24 (1 s windows; seizure sensitivity / specificity)

| Model     | Sensitivity | Specificity | ROC AUC |
| --------- | ----------- | ----------- | ------- |
| LR        | 0.747       | 0.904       | 0.885   |
| MLP       | 0.863       | 0.886       | 0.935   |
| XGB       | 0.576       | 0.969       | 0.862   |
| Mean vote | 0.815       | 0.933       | 0.933   |

ROC AUC within the paper's fold standard deviation; PR-AUC lower (e.g. MLP 0.17 vs 0.45).

### SzCORE (mean vote + label-free post-processing, threshold 0.5)

|                     | Siena            | TUH              |
| ------------------- | ---------------- | ---------------- |
| Event sensitivity   | 0.870            | 0.484            |
| Event precision     | 0.132            | 0.176            |
| Event F1            | 0.176 (7th / 14) | 0.170 (9th / 13) |
| False alarms / 24 h | 160              | 89               |
| Sample F1           | 0.095            | 0.083            |

Each PySeizure output (LR, XGB, MLP, binary and mean voting, raw and post-processed) and window-level metrics in the paper's definitions:
`rescore/summary_<dataset>.csv`.

## 6. Scripts

| File                           | Role                                                              |
| ------------------------------ | ----------------------------------------------------------------- |
| `scripts/smoke_chbmit.py`    | PySeizure configuration and stages extract / split / train / vote |
| `scripts/run_extract.sh`     | stage runner inside the container (+ szcore, rescore)             |
| `scripts/submit_rcp.sh`      | `runai submit` (TAG, RUN, MODELS, PAPER, SHARD)                 |
| `scripts/npz_metrics.py`     | CHB-MIT test metrics (`--paper-metrics`, `--paper-post`)      |
| `scripts/szcore_predict.py`  | SzCORE EDF → events TSV with the trained models                  |
| `scripts/szcore_evaluate.py` | szcore-evaluation with szcore-rcp's parameters                    |
| `scripts/szcore_rescore.py`  | every PySeizure output from the saved probabilities               |

## 7. How to reproduce, step by step

All commands run from the repository root on a machine with `runai` (CLI
v1) and Docker, inside the EPFL network (VPN off campus). Results go to
`/mnt/course-cs-433/rcp-caas-cs-433-g02/scratch-g02/pyseizure/<RUN>`
(`RUN=full` below), the same path inside the jobs. Every job writes its log
to `<RUN>/logs/` (kept after the job ends). A job stopped by the 12 h limit
is resumed by submitting the same command again (`--resume` / skipping
finished recordings is built in).

### 7.0 Once

```bash
runai login && runai config project course-cs-433-plumart
docker login registry.rcp.epfl.ch
# the image: PySeizure + its dependencies + epilepsy2bids 0.0.7 (PyPI) and
# timescoring / szcore-evaluation from GitHub at fixed commits
# (requirements-szcore.txt; locally: pip install --no-deps -r requirements-szcore.txt)
TAG=v10
docker build --platform linux/amd64 -t registry.rcp.epfl.ch/rcp-caas-cs-433-g02/pyseizure:$TAG .
docker push registry.rcp.epfl.ch/rcp-caas-cs-433-g02/pyseizure:$TAG
# record the exact package versions of this image (requirements are not all pinned)
docker run --rm --platform linux/amd64 registry.rcp.epfl.ch/rcp-caas-cs-433-g02/pyseizure:$TAG pip freeze > requirements-image-$TAG.lock.txt
```

Use a new tag for every rebuild: nodes keep old images under the same tag.
Optional local test on a Mac (3 patients): `scripts/run_smoke.sh --stage extract|train` (see `scripts/run_smoke.sh`, `scripts/requirements-macos-cpu.txt`).

### 7.1 Features of all CHB-MIT recordings (CPU, ~3 jobs × 3–4 h)

Raw PhysioNet CHB-MIT from `/ro/szcore/raw/physionet.org/files/chbmit/1.0.0`.
The first extraction of a patient copies its seizure recordings to
`<RUN>/chbmit_raw/` and writes the `.seizures` annotations into them.

```bash
RUN=full TAG=v10 bash scripts/submit_rcp.sh extract "chb01 chb02 chb03 chb04 chb05 chb06 chb07"
RUN=full TAG=v10 bash scripts/submit_rcp.sh extract "chb08 chb09 chb10 chb11 chb12 chb13 chb14 chb15 chb16 chb17 chb18"
RUN=full TAG=v10 bash scripts/submit_rcp.sh extract "chb19 chb20 chb21 chb22 chb23 chb24"
```

Each log ends with `extracted N of M recordings`; 683 of 686 in total
(chb12_27/28/29 have another montage and are skipped).

### 7.2 Split by patient (minutes)

```bash
RUN=full TAG=v10 bash scripts/submit_rcp.sh split
```

train chb01–18 + chb21, validation chb19–20, test chb22–24
(`SPLIT` in `scripts/smoke_chbmit.py`).

### 7.3 Train LR, XGB, MLP (CPU, ~1 day in total)

The first job builds the databases, the normaliser and Boruta (~6 h), then
trains LR; XGB and MLP reuse them (`--resume`) and can run in parallel
once the first job has saved `output/models/fs_*_chbmit.joblib`.

```bash
RUN=full TAG=v10 MODELS=LOGISTIC_REGRESSION bash scripts/submit_rcp.sh train
# after fs_LR_chbmit.joblib exists:
RUN=full TAG=v10 MODELS=XGBOOST bash scripts/submit_rcp.sh train
RUN=full TAG=v10 MODELS=MLP bash scripts/submit_rcp.sh train
# when all three have output/predictions/<MODEL>_chbmit.npz:
RUN=full TAG=v10 bash scripts/submit_rcp.sh vote
```

Resubmit the same command if a job hits the 12 h limit. CHB-MIT test
metrics (Section 5), on a machine with the repository and the results:

```bash
python scripts/npz_metrics.py <RUN>/output/predictions --paper-metrics --paper-post
```

`PAPER=1` in front of the train commands uses the paper's most common
tuned hyperparameters and 100 epochs instead (not used for the results).

### 7.4 Freeze the models used for SzCORE (on haas)

```bash
cd /mnt/course-cs-433/rcp-caas-cs-433-g02/scratch-g02/pyseizure/full
mkdir -p szcore/models
cp output/models/{lr,mlp,xgb}_chbmit_boruta.bin output/models/normaliser_calc_chbmit.joblib output/models/fs_LR_chbmit.joblib szcore/models/
```

### 7.5 SzCORE inference and scoring (CPU)

Datasets: `/ro/szcore/bids/<dataset>` (siena, tuh, seizeit, dianalund; not
chbmit, the training set). One `szcore_predict.py` per recording, NPROC at a
time; the last job of a dataset scores it (`<RUN>/szcore/<dataset>/default/<dataset>.json`).

```bash
RUN=full TAG=v10 bash scripts/submit_rcp.sh szcore siena            # < 1 h
for i in 1 2 3; do RUN=full TAG=v10 SHARD=$i/3 bash scripts/submit_rcp.sh szcore tuh; done
for i in 1 2 3 4; do
  RUN=full TAG=v10 SHARD=$i/4 CPUS=16 MEM=64G bash scripts/submit_rcp.sh szcore seizeit
  RUN=full TAG=v10 SHARD=$i/4 CPUS=16 MEM=64G bash scripts/submit_rcp.sh szcore dianalund
done
```

If some recordings are missing at the end (`predicted N of M`), resubmit
one shard command (only the missing ones run), or score what exists with
`SHARD=score`.

### 7.6 Rescore as every PySeizure output (CPU, minutes)

```bash
for d in siena tuh seizeit dianalund; do RUN=full TAG=v10 bash scripts/submit_rcp.sh rescore $d; done
```

→ `<RUN>/szcore/<dataset>/default/rescore/summary_<dataset>.csv` (Section 5).

### 7.7 The 4 deep models (GPU for training)

Same steps with `RAW=1`: raw-signal parquets next to the EDFs, own split
(`chbmit_split_raw/`) and databases (`db_raw/`, ~350 GB).

```bash
RUN=full TAG=v10 GPU=1 bash scripts/submit_rcp.sh gpucheck          # torch sees the GPU?
RUN=full TAG=v10 RAW=1 bash scripts/submit_rcp.sh extract "chb01 chb02 chb03 chb04 chb05 chb06 chb07"
RUN=full TAG=v10 RAW=1 bash scripts/submit_rcp.sh extract "chb08 chb09 chb10 chb11 chb12 chb13 chb14 chb15 chb16 chb17 chb18"
RUN=full TAG=v10 RAW=1 bash scripts/submit_rcp.sh extract "chb19 chb20 chb21 chb22 chb23 chb24"
RUN=full TAG=v10 RAW=1 bash scripts/submit_rcp.sh split
# first job builds db_raw/ and the raw normaliser, then trains the CNN
RUN=full TAG=v10 RAW=1 GPU=1 NODE_POOL=v100 MODELS=CNN bash scripts/submit_rcp.sh train
# afterwards, one per GPU pool at a time:
RUN=full TAG=v10 RAW=1 GPU=1 NODE_POOL=a100-40g MODELS=EEGNET bash scripts/submit_rcp.sh train
RUN=full TAG=v10 RAW=1 GPU=1 NODE_POOL=v100 MODELS=CONV_LSTM bash scripts/submit_rcp.sh train
RUN=full TAG=v10 RAW=1 GPU=1 NODE_POOL=a100-40g MODELS=CONV_TRANSFORMER bash scripts/submit_rcp.sh train
RUN=full TAG=v10 RAW=1 bash scripts/submit_rcp.sh vote
```

The first raw train job builds `db_raw/` (~4–5 h) and the raw normaliser
(~4 h) before training. If that job is stopped before its log shows
`Fit normaliser`, the databases may be incomplete: delete `<RUN>/db_raw/`
before resubmitting (a partial `train.db` would otherwise be reused
silently). After `Fit normaliser run time`, resubmitting is safe.
GPU and model compute are not the bottleneck (reading database rows is):
more CPUs per train job (`CPUS=16 MEM=96G`) speed it up.

CHB-MIT test of all 7 models (the deep models' test predictions are in the
same `output/predictions/`; check that the script reports no different
`y_true`, i.e. the same test windows):

```bash
python scripts/npz_metrics.py <RUN>/output/predictions --paper-metrics
```

SzCORE with all 7 models. The deep models read the raw signal (same
filters and 1 s windows, raw normaliser, softmax), on CPU. The LR/XGB/MLP
probabilities of the first run (`default`) are reused, so only the deep
models run; results go to `szcore/<dataset>/all7/`:

```bash
cp <RUN>/output/models/{cnn,eegnet,convlstm,convtransformer}_chbmit*.bin \
   <RUN>/output/models/normaliser_raw_chbmit.joblib <RUN>/szcore/models/
V=LR,XGB,MLP,CNN,EEGNET,CONVLSTM,CONVTRANSFORMER
for d in siena tuh seizeit dianalund; do for i in 1 2 3 4; do
  RUN=full TAG=v13 SHARD=$i/4 SZCORE_TAG=all7 SZCORE_VOTE=$V SZCORE_REUSE=default \
    bash scripts/submit_rcp.sh szcore $d
done; done
for d in siena tuh seizeit dianalund; do RUN=full TAG=v13 SZCORE_TAG=all7 bash scripts/submit_rcp.sh rescore $d; done
```

The rescore then gives each of the 7 models and the 7-model votes (the
paper's votes use all 7 models).
