# DBConformer — selection rationale & how it works

Paper: Z. Wang, H. Wang, T. Jia, X. He, S. Li, D. Wu, *DBConformer: Dual-Branch Convolutional
Transformer for EEG Decoding*, IEEE JBHI 30(5):4134–4147, 2026. arXiv: 2506.21140.
Code: https://github.com/wzwvv/DBConformer (PyTorch, PolyForm Noncommercial licence → academic use OK).

---

## Part 1 — Why DBConformer is a suitable choice

| Criterion | Answer | Evidence |
|---|---|---|
| Source code available? | **Yes.** Clean PyTorch model in a single file (`models/DBConformer.py`, ~400 lines), plus training scripts. | GitHub repo |
| Pretrained weights available? | **No.** No checkpoint is released. | Repo contains no `.pth` file |
| Does that matter? | **Partly.** SzCORE fixes the *test* data and metrics, not the training data, so released weights could have been evaluated directly. Without them we retrain. Exact weights cannot be recovered (non-convex optimisation, random initialisation), but the *performance* can: we retrain our reimplementation on their public seizure datasets and check that we match their reported AUC/F1. This both validates our code and gives a substitute for the missing weights. | Paper Table VI (5 seeds averaged) |
| Are their training datasets public? | **Yes.** NICU (Helsinki neonatal, 39 subjects used) on Zenodo record 4940267; CHSZ released on Zenodo record 19333249. | Repo README |
| Was it designed/tested for seizure detection? | **Yes.** Evaluated on 2 seizure datasets (CHSZ, NICU) in addition to motor-imagery tasks, and best of 8 models on both (e.g. CHSZ AUC 91.75 vs 89.23 for EEG Conformer). | Paper, Table VI |
| Is its input compatible with SzCORE? | **Very close.** NICU setup = **19 electrodes of the 10-20 system at 256 Hz**, converted to 18 bipolar channels, 4 s windows. SzCORE gives exactly 19 10-20 electrodes at 256 Hz. | Paper, §datasets; SzCORE format |
| Training data available for us? | **Yes.** CHB-MIT (and Siena) in BIDS/SzCORE format on Zenodo. | Resource sheet |
| Small enough to train fast? | **Yes.** ~92k parameters, 8× fewer than EEG Conformer (790k). Trains in minutes per run on one GPU for a ~1000-hour dataset (rough estimate, to verify). | Paper, Table VIII; supplementary Table S5 |
| Scientific interest? | Modern architecture (CNN + Transformer, two parallel branches: time and space), published 2026 in a good journal. Tests whether a model that is good at *window classification* stays good under SzCORE's stricter *event-based* evaluation — the "generalization gap" question studied by the ESL lab (Dan et al., ICML 2026). | — |
| Interpretability (bonus) | Channel-attention weights tell which electrodes the model relies on → possible figure in the report. | Paper, Fig. on channel attention |

**Honest limitations / risks (good to mention in the report):**
1. The paper evaluates on isolated 4 s windows (AUC, F1, balanced accuracy). SzCORE evaluates on
   *continuous recordings* with *event-based* metrics (sensitivity, precision, false alarms per day).
   → We must add post-processing: slide the window, threshold, merge consecutive positive windows into events.
2. The data-loading code for the seizure datasets is not in the repo (only motor-imagery loaders).
   → We write our own CHB-MIT/SzCORE data pipeline.
3. Hyper-parameters for seizure data come from the supplementary table (patch size 128, embedding 60,
   2 Transformer layers per branch, 200 epochs, Adam lr 1e-3, batch 512) — we start from these.
4. Code detail: `Stem.forward` drops the last time sample unless `data_name == 'MI1-7'`. With a
   1024-sample window this gives 1023 → only 7 patches instead of 8 → shape mismatch. Must be fixed.

**Draft paragraph for the report (≈100 words):**
> We selected DBConformer [Wang et al., 2026] because (i) its PyTorch implementation is publicly
> available, (ii) it was explicitly evaluated on seizure detection, where it outperformed seven
> CNN, Transformer and Mamba baselines on two datasets, (iii) its neonatal-seizure configuration
> (19 10-20 electrodes, 256 Hz, 4 s windows) closely matches the SzCORE input standard, and (iv) it
> is lightweight (≈92k parameters), allowing full retraining within our compute budget. No pretrained
> weights are released, but both seizure datasets used by the authors are public, so we can retrain
> our reimplementation on them, verify that we reproduce the reported performance, and then evaluate it.
> Since the original evaluation is window-based, DBConformer is a relevant case to measure how
> window-level performance translates into SzCORE's event-based metrics.

---

## Part 1b — Data format: what SzCORE expects and what we have

**EEG basics.** Electrodes on the scalp measure voltages (µV) over time, sampled 256 times/s (256 Hz).
Positions follow the international **10-20 system**: letter = region (Fp fronto-polar, F frontal,
C central, T temporal, P parietal, O occipital), number = side (odd = left, even = right, z = midline).
SzCORE uses 19 of these positions.

**One matrix per recording, not per patient.** A recording is X ∈ ℝ^(C×T) (C channels × T samples).
Example: `data/raw/chbmit/chb01/chb01_03.edf` is 23 × 921,600 (1 h at 256 Hz). A patient has several
recordings of different lengths (chb01 ≈ 40 files) → a list of matrices. Each recording has
annotations: list of seizure intervals (e.g. 2996 s → 3036 s in chb01_03).

**Unipolar vs bipolar.**
- Unipolar (referential): each electrode vs a common reference. SzCORE: reference = average of all
  electrodes → channels named `Fp1-Avg`, `F3-Avg`, … (19 rows).
- Bipolar: difference of two neighbouring electrodes, e.g. `Fp1-F7` = Fp1 − F7.
- Unipolar → bipolar is linear: B = M U, M ∈ ℝ^(18×19) with one +1 and one −1 per row. The reverse is
  not possible in general, which is why SzCORE standardises on unipolar.

**File formats ("format" = convention for storing data in a file).**
- **EDF** (European Data Format): binary file = *header* (channel names, sampling rate, duration,
  scale factors) + *data* (the C × T matrix stored as integers). Read in Python with `mne` / `pyedflib`.
- **TSV** (tab-separated values): plain-text table, one row per seizure. SzCORE columns:
  ```
  onset   duration  eventType  confidence  channels  dateTime             recordingDuration
  2996.0  40.0      sz         n/a         n/a       2000-11-06 13:43:04  3600.0
  ```
  `onset`/`duration` in seconds; `eventType` = `sz` for seizure; a seizure-free recording gets one row
  `bckg` covering the whole recording; `confidence`/`channels` may be `n/a`.
- **BIDS**: folder/naming convention:
  `sub-01/ses-01/eeg/sub-01_ses-01_task-szMonitoring_run-00_eeg.edf` (+ matching `_events.tsv`).
  sub = patient, ses = session, run = recording.

**What SzCORE gives and expects = a function contract.** f : EDF of one recording → TSV of detected
seizures, i.e. U ∈ ℝ^(19×T) ↦ list of intervals [onset_k, onset_k + duration_k] ⊂ [0, T/256].
- Given: one `.edf`, 19 channels `Fp1-Avg … T6-Avg` (common-average reference), 256 Hz, ≥ 10 min (usually ~1 h).
- Expected: one `.tsv` in the format above.
- Packaging (challenge rules, epilepsybenchmarks.com/challenge-description): a **Docker image** (sealed box
  with code + trained weights + libraries). Lab mounts input folder `/data` and output folder `/output`,
  passes file names via env variables `INPUT` / `OUTPUT`; e.g. `CMD python3 -m <module> "/data/$INPUT" "/output/$OUTPUT"`.
- Limits per 1 h recording: 15 min, 1 V100 GPU, 10 CPU cores, 40 GB RAM, **no internet** → model is
  trained beforehand, weights shipped inside the image; the lab only runs inference.
- Scoring: lab compares our TSV with the experts' TSV — event-based sensitivity, precision, F1,
  false alarms/day (tolerances: 30 s before, 60 s after; events < 90 s apart merged).
- Challenge test data was private (Dianalund dataset). **Ask J. Dan which datasets the course's RCP evaluation uses.**

**Comparison of datasets:**
| | Channels | Sampling rate | Format |
|---|---|---|---|
| SzCORE input | 19 unipolar, 10-20 | 256 Hz | EDF + TSV |
| NICU (DBConformer training data) | 21 channels = 19 EEG `Fp1-REF`…`Pz-REF` (recording reference, **not** average → re-reference ourselves) + ECG + respiration (drop); units µV (checked on eeg1.edf) | 256 Hz | EDF signals (`eeg1.edf`…`eeg79.edf`, 1 file per baby) + labels in 3 CSVs (one per expert; 1 column per baby, 1 row per second, 1 = seizure) → majority vote |
| Raw CHB-MIT (PhysioNet file in repo) | 23 bipolar, some duplicated (`T8-P8` twice), non-standard `FT9`/`FT10` | 256 Hz | EDF |

**Why the match is good.** DBConformer on NICU does: 19 electrodes → 18 bipolar (B = M U) → 4 s
windows (18 × 1024). SzCORE gives the same 19 electrodes at 256 Hz, so the identical pipeline applies:
```
SzCORE EDF U (19×T) → B = M·U (18×T) → filter 0.5–50 Hz → blocks 18×1024
  → DBConformer → P(seizure) per block → merge positive blocks → TSV
```
No resampling, no missing electrodes to invent (unlike CBraMod, see `src/szcore_cbramod_adapter.py`).

**Still to check:**
1. The exact 18 bipolar pairs (matrix M) used by the authors — not listed in the paper.
2. Units: SzCORE may store volts, NICU microvolts (factor 10⁶); training and test inputs must be on the same scale.

---

## Part 2 — How the algorithm works (for a mathematician)

**Input.** One window X ∈ ℝ^(C×T): C = 18 bipolar channels (differences of neighbouring electrodes),
T = 4 s × 256 Hz = 1024 time samples. **Output.** Two numbers (logits) → softmax → P(seizure).

The network computes two independent summaries of X and concatenates them.

### Temporal branch ("T-Conformer"): *what happens over time?*
1. **Spatial mixing:** Z = W X with W ∈ ℝ^(D×C), D = 60. Each of the 60 new rows is a linear
   combination of electrodes ("virtual electrodes"). (1×1 convolution + batch normalisation.)
2. **Temporal filtering:** each row of Z is convolved with its own learned filter of length 63
   (≈ 0.25 s). Mathematically a learned FIR filter, i.e. the network learns which frequency bands matter.
3. **Patching:** average-pool over blocks of 128 samples (0.5 s) → 1024/128 = 8 vectors in ℝ^60.
   These 8 vectors are the "tokens": one summary per half-second.
4. **Transformer encoder** (2 layers) on the 8 tokens: each token is updated as a weighted average of
   all tokens, weights = softmax(q_i·k_j/√D) (self-attention). This lets the half-second at t = 0.5 s
   "look at" the one at t = 3 s — long-range dependencies in time.
5. **Mean** of the 8 output tokens → vector t ∈ ℝ^60.

### Spatial branch ("S-Conformer"): *how do electrodes relate to each other?*
1. **Per-channel encoding:** each channel's 1024-sample signal is passed *separately* through the same
   small CNN (16 filters of length 25, stride 5, ELU, global average) and a linear map → one vector in ℝ^60
   per channel. Now we have 18 tokens, one per electrode pair.
2. **Transformer encoder** (2 layers) on the 18 channel tokens: attention between electrodes
   (e.g. "is the left temporal region behaving like the right one?").
3. **Channel attention pooling:** a score a_c = w₂ᵀ tanh(W₁ s_c) per channel, α = softmax(a), and
   s = Σ_c α_c s_c ∈ ℝ^60. The α_c are interpretable "importance of electrode c".

### Fusion and classification
[t ; s] ∈ ℝ^120 → small MLP (120 → 64 → 32 → 2) → logits. Trained with cross-entropy loss, Adam.
Learnable positional embeddings are added to tokens in both branches (so the order of patches /
identity of channels is known to the Transformer).

### What we must add for SzCORE
```
EDF (19 ch, 256 Hz, whole recording)
  → bipolar montage (18 ch) → band-pass 0.5–50 Hz
  → sliding 4 s windows
  → DBConformer → P(seizure) per window
  → threshold + merge consecutive positive windows (+ remove very short events)
  → TSV of events (onset, duration)  → SzCORE scoring
```
