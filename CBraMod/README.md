# CBraMod — Epileptic Seizure Detection Benchmarking

*Adaptation of CBraMod for epileptic seizure detection and evaluation within the SzCORE benchmarking framework.*

[![Paper](https://img.shields.io/badge/arXiv-2412.07236-red)](https://arxiv.org/abs/2412.07236)
[![Paper](https://img.shields.io/badge/Paper-ICLR-008B8B)](https://openreview.net/forum?id=NPNUHgHF2w)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E)](https://huggingface.co/weighting666/CBraMod)

## 1. About

### 1.1 Original Implementation

CBraMod (Criss-Cross Brain Foundation Model) is a pretrained foundation model for electroencephalography (EEG) decoding, introduced by Wang et al. at ICLR 2025. Its architecture employs a criss-cross transformer to model spatial and temporal dependencies within EEG recordings.

The original implementation supports several downstream EEG classification tasks, including epileptic seizure detection using the CHB-MIT dataset.

- Original repository: [wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod)
- Original documentation: [README_original.md](README_original.md)
- Original publication: [CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding](https://arxiv.org/abs/2412.07236)

<div align="center">
    <img src="figure/model.png" width="90%" alt="Original CBraMod architecture"/>
</div>

### 1.2 Adaptations and Contributions


This implementation was developed as part of the EPFL CS-433 Machine Learning project on benchmarking epileptic seizure detection algorithms. The objective is to adapt CBraMod to the SzCORE benchmarking framework and assess its generalisation across independent EEG datasets.

The main contributions are:

- Adaptation of EEG preprocessing and channel montages to SzCORE-compatible datasets.
- Reproduction of the original CBraMod seizure detection methodology.
- Investigation of class imbalance through weighted oversampling and temporal augmentation.
- Development of a sliding-window inference pipeline with temporal aggregation and validation-based threshold optimisation.
- Within-dataset and cross-dataset evaluation using the official SzCORE evaluation framework.

All experiments retain the original CBraMod architecture and initialise the model using the publicly available pretrained weights. Four experimental configurations are considered:

| Run | Configuration |
|---|---|
| 01 | Adapted SzCORE baseline |
| 02 | Weighted oversampling |
| 03 | Temporal augmentation |
| 04 | Original CBraMod reproduction |

## 2. Setup

### 2.1 Environment and Dependencies

Clone the main benchmarking repository and install the dependencies described in the [main README](../README.md). The project uses Python and PyTorch. GPU acceleration is recommended for model fine-tuning and large-scale inference. The training experiments were conducted on the EPFL Research Computing Platform (RCP), using Python 3.11 and PyTorch 2.4.1 with CUDA 12.4. The [main requirements.txt](../requirements.txt) file specifies the required Python packages.

The official evaluation uses:

- `szcore-evaluation==0.0.7`
- `timescoring==0.0.7`

The main directories relevant to this implementation are:

```text
CBraMod/
├── datasets/                       # Dataset loading and sampling
├── finetuning/                     # Fine-tuning entry points and trainers
├── models/                         # Original CBraMod architecture
├── preprocessing/
│   └── CHB-MIT/
│       └── reproduction/           # Original preprocessing pipeline
├── pretrained_weights/             # Foundation model checkpoint
├── scripts/                        # Preprocessing, inference and evaluation (local)
├── data/                           # Local datasets and reference annotations (local)
├── results/                        # Experimental outputs
├── README_original.md
└── README.md
```

All commands in the following sections should be executed from the `CBraMod/` directory, unless stated otherwise.

#### RCP Account Configuration

The RCP submission scripts require account-specific parameters to be defined as environment variables before submitting jobs:

```bash
export RCP_PROJECT="your-project-name"
export RCP_UID="your-numerical-user-id"
export RCP_GID="your-numerical-group-id"
export RCP_SUPPLEMENTAL_GROUPS="group1,group2,group3"
```

These values must correspond to the user's RCP account and authorised project. The scripts retain the directory paths, persistent volume claims, container image and computational resource configurations used in the original experiments. The paths and volume claims may need to be adapted to the user's environment.

### 2.2 Pretrained Weights

The original pretrained CBraMod checkpoint is available from [Hugging Face](https://huggingface.co/weighting666/CBraMod) and is included in this repository for convenience under the Apache 2.0 licence.

The checkpoint is located at:

`pretrained_weights/pretrained_weights.pth`

If missing, it can be downloaded directly from the original Hugging Face repository. The pretrained checkpoint is used to initialise the foundation model before fine-tuning. Pretraining is not repeated as part of this project.

## 3. Data Preparation

### 3.1 Datasets and EEG-BIDS Structure

The adapted CBraMod implementation operates on EEG-BIDS datasets containing EDF recordings and associated seizure event annotations.

The following datasets are used:

| Dataset | Role |
|---|---|
| CHB-MIT | Fine-tuning, validation and within-dataset testing |
| Siena | Independent cross-dataset evaluation |
| SeizeIT1 | Independent cross-dataset evaluation |
| TUH | Independent cross-dataset evaluation |

The experiments use the EEG-BIDS versions of these datasets provided through the SzCORE benchmarking framework and made available through the EPFL laboratory infrastructure. Some datasets are publicly available, while others require specific access permissions.

The original EEG recordings and annotations are not distributed with this repository due to ethical and licensing considerations. Users must obtain the datasets independently, subject to their respective access requirements and licences.

An example input directory structure within `CBraMod/` is:

```text
data/
└── szcore/
    ├── chbmit/
    ├── siena/
    ├── seizeit/
    └── tuh/
``` 

### 3.2 EEG Preprocessing and Channel Montage

The preprocessing pipeline standardises EEG channel names and constructs the 16-channel bipolar montage required by CBraMod, supporting both referential and compatible bipolar recordings.

For fine-tuning, recordings are divided into non-overlapping 10-second windows, labelled according to their overlap with reference seizure annotations. The signals are resampled from 256 Hz to 200 Hz during dataset loading and arranged into the expected CBraMod input shape `(B, 16, 10, 200)`.

The preprocessing and channel montage implementations are provided in:

- [`scripts/eeg_montage.py`](scripts/eeg_montage.py)
- [`scripts/preprocess_szcore_one.py`](scripts/preprocess_szcore_one.py)

To preprocess the CHB-MIT EEG-BIDS dataset, run:

```bash
python -m scripts.preprocess_szcore_resume \
    --input-root data/szcore/chbmit \
    --output-root data/chbmit_processed
```

The preprocessing procedure supports resuming interrupted executions and generates the following dataset structure:

```text
data/chbmit_processed/
├── train/
├── val/
└── test/
```

### 3.3 Training, Validation and Test Partitions

Runs 01–03 use patient-independent CHB-MIT partitions defined in [`scripts/chbmit_splits.py`](scripts/chbmit_splits.py). Cases 01 and 21 correspond to the same individual and are therefore assigned to the same training partition. Run 04 retains the original CBraMod partitioning procedure, in which cases 01 and 21 occur in different partitions. To avoid patient overlap during subsequent threshold optimisation, only subject 22 is used for validation. All four models are evaluated on the same held-out CHB-MIT subjects (23 and 24) using the adapted SzCORE evaluation pipeline.

## 4. Training

### 4.1 Experimental Configurations

Runs 01–03 use the same underlying EEG-BIDS training, validation and test partitions, with different approaches to addressing class imbalance:

- **Run 01:** Standard training with random shuffling.
- **Run 02:** Weighted sampling with replacement, targeting a positive sampling fraction of 5% while preserving the number of samples drawn per epoch.
- **Run 03:** Temporal augmentation using 1,895 additional overlapping seizure windows, generated exclusively from training recordings.

Run 04 retains the original CBraMod preprocessing, augmentation and partitioning procedures. The main fine-tuning hyperparameters are:

| Hyperparameter | Value |
|---|---|
| Epochs | 50 |
| Batch size | 64 |
| Learning rate | 0.0001 |
| Optimiser | AdamW |
| Weight decay | 0.05 |
| Gradient clipping | 1 |
| Dropout | 0.1 |
| Random seed | 3407 |
| Classification head | `all_patch_reps` |

All models are initialised using the pretrained CBraMod checkpoint and fine-tuned without freezing the backbone. The best checkpoint is selected according to the validation ROC-AUC.

### 4.2 Adapted SzCORE Training Pipeline (Runs 01–03)

The fine-tuning entry points and corresponding dataset loaders are:

| Run | Fine-tuning entry point | Dataset loader |
|---|---|---|
| 01 | `finetuning/finetune_main_rcp.py` | `datasets/chb_dataset.py` |
| 02 | `finetuning/finetune_main_oversampling_rcp.py` | `datasets/chb_dataset_oversampling.py` |
| 03 | `finetuning/finetune_main_augmented_rcp.py` | `datasets/chb_dataset_augmented.py` |

The common training arguments can be defined in a Bash shell:

```bash
COMMON_ARGS=(
    --downstream_dataset CHB-MIT
    --foundation_dir pretrained_weights/pretrained_weights.pth
    --cuda 0
    --epochs 50
    --batch_size 64
    --num_workers 4
    --lr 0.0001
    --weight_decay 0.05
    --optimizer AdamW
    --clip_value 1
    --dropout 0.1
    --classifier all_patch_reps
    --num_of_classes 2
    --seed 3407
    --multi_lr
    --no-frozen
    --use_pretrained_weights
    --label_smoothing 0.1
)
```

Run 03 also requires the generation of augmented seizure windows using `scripts/preprocess_szcore_augmentation.py` and the specification of their location through the `--augmentation_dir` argument. The shell scripts used for training on the EPFL Research Computing Platform (RCP) are provided below:

| Run | Training script |
|---|---|
| 01 | [`submit_finetune_rcp.sh`](scripts/submit_finetune_rcp.sh) |
| 02 | [`submit_training_oversampling_rcp.sh`](scripts/submit_training_oversampling_rcp.sh) |
| 03 | [`submit_training_augmented_rcp.sh`](scripts/submit_training_augmented_rcp.sh) |

For example, Run 01 can be submitted from an authenticated RCP environment using:

```bash
bash scripts/submit_finetune_rcp.sh
```

The temporal augmentation submission script is available at [`scripts/submit_augmentation_rcp.sh`](scripts/submit_augmentation_rcp.sh), which should be done before Run 03 fine-tuning.

These scripts contain the experiment-specific settings and RCP submission configuration. Environment-specific paths and computational resource settings must be adapted when using a different infrastructure.

#### Run 01 — Adapted Baseline

```bash
python -u -m finetuning.finetune_main_rcp \
    "${COMMON_ARGS[@]}" \
    --datasets_dir data/chbmit_processed \
    --model_dir results/chbmit_run01
```

#### Run 02 — Weighted Oversampling

```bash
python -u -m finetuning.finetune_main_oversampling_rcp \
    "${COMMON_ARGS[@]}" \
    --datasets_dir data/chbmit_processed \
    --model_dir results/chbmit_run02 \
    --positive_fraction 0.05
```

The weighted sampler is applied exclusively to the training dataset. Validation and test windows retain their original class distributions.

#### Run 03 — Temporal Augmentation

Generate the additional training seizure windows:

```bash
python -m scripts.preprocess_szcore_augmentation \
    --dataset-dir data/szcore/chbmit \
    --output-dir data/chbmit_augmentation/train
```

Temporal augmentation uses overlapping seizure windows with a stride of five seconds and is restricted to the training subjects.

Fine-tune the model using the original training dataset and the additional seizure windows:

```bash
python -u -m finetuning.finetune_main_augmented_rcp \
    "${COMMON_ARGS[@]}" \
    --datasets_dir data/chbmit_processed \
    --augmentation_dir data/chbmit_augmentation/train \
    --model_dir results/chbmit_run03
```

The augmented dataset loader verifies the expected training, validation and test dataset sizes for the experimental configuration.

#### RCP Execution

The shell scripts used for the RCP experiments are provided in `scripts/`:

| Script | Purpose |
|---|---|
| `submit_finetune_rcp.sh` | Run 01 fine-tuning |
| `submit_training_oversampling_rcp.sh` | Run 02 fine-tuning |
| `submit_augmentation_rcp.sh` | Generation of additional seizure windows |
| `submit_training_augmented_rcp.sh` | Run 03 fine-tuning |

Before submitting jobs, the RCP account variables must be configured as described in [Section 2.1](#21-environment-and-dependencies). These scripts retain the environment-specific paths and experimental settings used for the original executions. The paths and persistent volume claims must be adapted when running on a different computing infrastructure.

The adapted training implementation supports resuming interrupted training from saved training checkpoints, including the model, optimiser and scheduler states.

### 4.3 Original CBraMod Training Pipeline (Run 04)

Run 04 reproduces the original CBraMod seizure detection methodology using the raw CHB-MIT dataset, retaining the original channel preparation, window labelling, augmentation and partitioning procedures.

The preprocessing pipeline consists of two stages:

```bash
python preprocessing/CHB-MIT/reproduction/process1.py \
    --input-root data/chbmit_raw \
    --output-root data/chbmit_run04/processed

python preprocessing/CHB-MIT/reproduction/process2.py \
    --input-root data/chbmit_run04/processed \
    --output-root data/chbmit_run04/processed_seg
```

The input directory `data/chbmit_raw/` must contain the original CHB-MIT EDF recordings and accompanying summary files.

Fine-tuning can then be performed using:

```bash
python -u -m finetuning.finetune_main_run04 \
    "${COMMON_ARGS[@]}" \
    --datasets_dir data/chbmit_run04/processed_seg \
    --model_dir results/chbmit_run04
```

The corresponding RCP submission script is [`submit_training_run04_rcp.sh`](scripts/submit_training_run04_rcp.sh).

Unlike Runs 01–03, the original preprocessing procedure applies temporal augmentation to the validation and test partitions and uses a different window labelling rule. Therefore, run 04 serves as a reproduction experiment and not a controlled comparison of an individual training modification.

## 5. Inference

### 5.1 Sliding-Window Inference

The adapted inference pipeline processes continuous EEG recordings using overlapping or non-overlapping 10-second windows, following the same channel montage and input representation used during fine-tuning.

The relevant implementations are:

- [`scripts/sliding_window_inference.py`](scripts/sliding_window_inference.py)
- [`scripts/inference_szcore_one.py`](scripts/inference_szcore_one.py)
- [`scripts/inference_szcore_dataset.py`](scripts/inference_szcore_dataset.py)

Inference is performed with a stride of one second and a batch size of 64. Window predictions are stored in CSV files containing the onset, duration and predicted seizure probability. This allows different inference strides and temporal aggregation methods to be investigated without repeating model inference.

Recordings shorter than 10 seconds produce no complete inference windows.

### 5.2 Dataset-Level Inference

All four fine-tuned models (run01, run02, run03 and run04) are evaluated on the held-out CHB-MIT test subjects and the independent Siena, SeizeIT1 and TUH datasets. For example, inference on Siena can be performed using:

```bash
python -m scripts.inference_szcore_dataset \
    --dataset-dir data/szcore/siena \
    --weights weights/cbramod_run01_baseline.pth \
    --output-dir results/chbmit_run01/cross_dataset/siena_predictions \
    --stride 1 \
    --batch-size 64 \
    --device cuda:0
```

Replace the dataset directory, checkpoint and output directory to evaluate other configurations. For CHB-MIT validation and test inference, use the `--subjects` argument to select the corresponding recordings:

| Partition | Runs 01–03 | Run 04 |
|---|---|---|
| Validation | `--subjects 20 22` | `--subjects 22` |
| Test | `--subjects 23 24` | `--subjects 23 24` |

For cross-dataset inference, omit this argument to process the entire dataset.

For execution on RCP, the unified inference submission script is:

```bash
bash scripts/submit_model_inference_rcp.sh RUN DATASET WEIGHTS_FILENAME
```

- `RUN`: `run01`, `run02`, `run03` or `run04`.
- `DATASET`: `validation`, `test`, `siena`, `seizeit` or `tuh`.
- `WEIGHTS_FILENAME`: Filename of the fine-tuned checkpoint within the corresponding experiment directory.

The script automatically selects the appropriate CHB-MIT validation or test subjects and determines the corresponding output directory.

The local experimental outputs are organised as follows:

```text
results/chbmit_run01/
├── validation_predictions/
├── test_predictions/
└── cross_dataset/
    ├── siena_predictions/
    ├── seizeit_predictions/
    └── tuh_predictions/
```

The same structure is used for Runs 02–04.

No additional fine-tuning is performed on the independent evaluation datasets.

## 6. Evaluation

### 6.1 Temporal Aggregation and Threshold Optimisation

Window-level seizure probabilities must be converted into a continuous prediction timeline before event-based evaluation can be performed, as this is the format required by the official SzCORE evaluation framework. The temporal aggregation implementation is provided in:

```text
scripts/aggregate_predictions.py
```

The following aggregation strategies are investigated:

| Method | Description |
|---|---|
| Baseline | Assign each window probability to its corresponding stride interval |
| Centre | Assign probabilities to intervals centred on the corresponding windows |
| Mean | Average the probabilities of all windows covering a given second |
| Max | Use the maximum probability among windows covering a given second |

The investigated inference strides are 1, 2, 3, 4, 5 and 10 seconds.

The validation procedure jointly investigates the temporal aggregation method, inference stride and classification threshold. Model inference does not need to be repeated because the required window probabilities can be obtained from the saved stride-one predictions.

For Run 01, the validation search is performed using:

```bash
python -m scripts.evaluate_szcore_dataset \
    --predictions-dir results/chbmit_run01/validation_predictions \
    --annotations-dir data/szcore_chbmit_annotations \
    --output-dir results/chbmit_run01/validation_multistride_fine \
    --n-thresholds 121 \
    --strides 1 2 3 4 5 10
```

The reference annotation directory must contain the corresponding validation subjects and retain the original EEG-BIDS recording hierarchy. The procedure is repeated for Runs 02–04. For Run 04, use the separate validation reference directory:

```text
data/szcore_chbmit_run04_validation_annotations
```

Generate the associated validation figures using:

```bash
python -m scripts.plot_multistride_evaluation \
    results/chbmit_run01/validation_multistride_fine
```

Select and save the final evaluation configurations:

```bash
python -m scripts.select_szcore_configurations \
    --run-dir results/chbmit_run01
```

The selected configurations are stored in:

```text
results/chbmit_run01/selected_configurations.json
```

For each model, configuration selection maximises the validation event-based F1-score, using the false alarm rate to resolve ties. The following configurations are retained for final evaluation:

- Original baseline: 10-second stride and threshold of 0.5.
- Optimised baseline.
- Optimised centre aggregation.
- Optimised mean aggregation.

The selected parameters are then fixed and applied unchanged to the CHB-MIT test set and all independent evaluation datasets. No threshold optimisation is performed using test or cross-dataset reference annotations.

### 6.2 SzCORE Annotation Generation

For each selected configuration, window-level seizure probabilities are aggregated into one-second predictions and converted into binary labels using the corresponding classification threshold. Consecutive seconds classified as seizures are then combined into seizure events and exported as SzCORE-compatible `events.tsv` files.

This procedure is implemented in:

```text
scripts/export_szcore_predictions.py
```

For example, export the CHB-MIT test predictions for Run 01:

```bash
python -m scripts.export_szcore_predictions \
    --predictions-dir results/chbmit_run01/test_predictions \
    --annotations-dir data/szcore_chbmit_test_annotations \
    --configurations results/chbmit_run01/selected_configurations.json \
    --output-dir results/chbmit_run01/test_szcore_annotations
```

The generated annotations retain the recording hierarchy and metadata required by the official evaluation framework. Consecutive positive seconds are combined into seizure events. Recordings without detected seizures are represented as background recordings. Recordings shorter than the required inference window are also represented as background rather than being excluded from the official evaluation.

### 6.3 Official SzCORE Evaluation

The official SzCORE evaluation is performed using:

```text
scripts/evaluate_szcore_official.py
```

For the Run 01 CHB-MIT test predictions:

```bash
python -m scripts.evaluate_szcore_official \
    --annotations-dir data/szcore_chbmit_test_annotations \
    --predictions-dir results/chbmit_run01/test_szcore_annotations \
    --configurations results/chbmit_run01/selected_configurations.json \
    --output-dir results/chbmit_run01/test_official_evaluation
```

The same annotation export and evaluation procedure is applied to all four runs and all evaluation datasets.

The evaluation uses the official SzCORE event-based and sample-based scoring procedures, with results aggregated at the subject level.

The principal reported metrics are:

| Metric | Description |
|---|---|
| Event sensitivity | Proportion of reference seizure events detected |
| Event precision | Proportion of predicted events corresponding to reference seizures |
| Event F1-score | Harmonic mean of event sensitivity and precision |
| False alarms per day | Number of false-positive events per 24 hours |
| Sample sensitivity | Proportion of seizure-labelled seconds correctly detected |
| Sample precision | Proportion of predicted seizure seconds that are correct |
| Sample F1-score | Harmonic mean of sample sensitivity and precision |
| False-positive seconds per day | Duration of false-positive predictions per 24 hours |

Undefined subject-level metrics are handled according to the official evaluation implementation.

The internal validation scoring procedure was verified against the official SzCORE evaluation for the selected validation configurations.

## 7. Results and Visualisation

The experimental results are evaluated at four complementary levels: training performance, window-level seizure classification, temporal aggregation and threshold optimisation, and official SzCORE seizure detection performance.

### 7.1 Training Performance

The selected model checkpoints correspond to the epochs with the highest validation ROC-AUC.

| Run | Selected epoch | Validation ROC-AUC |
|---|---:|---:|
| 01 | 19 | 0.94931 |
| 02 | 4 | 0.93767 |
| 03 | 6 | 0.95298 |
| 04 | 2 | 0.95963 |

<div align="center">
    <img src="figure/benchmarking/training_validation_roc_auc.png" width="90%" alt="Comparison of validation ROC-AUC during fine-tuning"/>
</div>

<p align="center">
    <em>Validation ROC-AUC across the four fine-tuning experiments.</em>
</p>

Among the adapted experiments, Run 03 achieves the highest validation ROC-AUC, while Runs 02 and 03 reach their best validation performance earlier than Run 01.

Run 04 achieves the highest validation ROC-AUC overall. However, this result is not directly comparable to those of Runs 01–03 due to differences in preprocessing, augmentation and dataset partitioning.

For more detailed epoch-level metrics, see Section 7.5 on reproducing the training figures.

### 7.2 Window-Level Performance

Window-level classification metrics are calculated using non-overlapping 10-second windows across the held-out CHB-MIT test set and the independent evaluation datasets.

The pooled window-level ROC-AUC values are summarised below.

| Dataset | Run 01 | Run 02 | Run 03 | Run 04 |
|---|---:|---:|---:|---:|
| CHB-MIT | 0.8413 | 0.8270 | **0.8734** | 0.8475 |
| Siena | 0.6983 | 0.6499 | 0.6520 | **0.7408** |
| SeizeIT1 | 0.6232 | 0.6206 | 0.6265 | **0.7568** |
| TUH | 0.5848 | 0.5588 | 0.6088 | **0.6404** |

<div align="center">
    <img src="figure/benchmarking/comparison_PR_AUC.png" width="90%" alt="Window-level PR-AUC comparison"/>
</div>

<p align="center">
    <em>Window-level PR-AUC across the four experimental configurations and evaluation datasets.</em>
</p>

Run 03 achieves the highest window-level ROC-AUC and PR-AUC on the held-out CHB-MIT test set, suggesting that temporal augmentation can improve seizure classification performance within the training dataset domain.

Run 04 achieves the highest ROC-AUC across all three independent evaluation datasets. However, this improvement is not always seen in PR-AUC, thus both metrics should be considered when evaluating performance in the presence of severe class imbalance. The general trend shows poor cross-dataset generalisation, with all four models exhibiting a decrease in performance on the independent datasets relative to the held-out CHB-MIT test set.

Although window-level metrics provide insight into the model's ability to distinguish seizure-containing windows from background windows, they do not directly reflect its ability to detect individual seizure events. The following sections investigate whether temporal aggregation and threshold optimisation can improve event-based seizure detection performance.

### 7.3 Temporal Aggregation and Threshold Optimisation

The influence of inference stride, temporal aggregation and classification threshold is investigated using the corresponding CHB-MIT validation recordings.

<div align="center">
    <img src="figure/benchmarking/delta_event_f1_by_stride.png" width="90%" alt="Effect of inference stride and temporal aggregation on validation event F1-score"/>
</div>

<p align="center">
    <em>Change in the best validation event F1-score across inference strides relative to the original inference configuration for each model.</em>
</p>

The effect of temporal aggregation and threshold optimisation varies across the four experiments. The maximum validation event F1-scores before and after optimisation are summarised below.

| Run | Original baseline | After optimisation |
|---|---:|---:|
| 01 | 0.5000 | **0.7500** |
| 02 | 0.7308 | **0.7500** |
| 03 | 0.5000 | 0.5000 |
| 04 | 0.8571 | 0.8571 |

Run 01 benefits most from the optimisation procedure, achieving improvements across all investigated strides, with the largest increase in event F1-score observed at a stride of three seconds. In contrast, Run 02 achieves its best performance at a stride of 10 seconds, indicating that threshold optimisation alone is more beneficial than introducing overlapping windows for this model. Runs 03 and 04 show no improvement in their maximum validation event F1-score, with some shorter strides leading to worse performance.

These results suggest that increasing the temporal resolution of inference through overlapping windows does not necessarily improve seizure detection performance. Furthermore, the relationship between inference stride and event F1-score is non-monotonic, which shows that the optimal inference configuration is model-dependent and not some trend that can be generalised across all models.

The optimisation is performed independently for each model. Run 04 uses a different validation partition from Runs 01–03, limiting direct comparisons between their absolute validation scores.

### 7.4 Official SzCORE Performance

The official SzCORE evaluation is performed on the held-out CHB-MIT test set and the independent Siena, SeizeIT1 and TUH datasets using the inference configurations selected during validation.

For comparison under identical inference settings, the following table presents the event F1-scores obtained using the original inference configuration, consisting of a 10-second stride and a classification threshold of 0.5.

| Dataset | Run 01 | Run 02 | Run 03 | Run 04 |
|---|---:|---:|---:|---:|
| CHB-MIT | 0.6636 | 0.4692 | **0.7313** | 0.4046 |
| Siena | 0.0000 | 0.0130 | 0.1016 | **0.2173** |
| SeizeIT1 | 0.0764 | 0.0421 | **0.1031** | 0.0764 |
| TUH | 0.0509 | 0.0429 | 0.0564 | **0.1197** |

<div align="center">
    <img src="figure/benchmarking/comparison_event_f1.png" width="95%" alt="Official SzCORE event F1-score comparison"/>
</div>

<p align="center">
    <em>Official SzCORE event F1-scores across training experiments, inference configurations and evaluation datasets.</em>
</p>

Under the original inference configuration, Run 03 achieves the highest event F1-score on the held-out CHB-MIT test set and SeizeIT1, while Run 04 achieves the highest scores on Siena and TUH. The strong performance of Run 03 on CHB-MIT is consistent with the window-level results, suggesting that temporal augmentation can improve seizure detection within the training dataset.

The benefits of validation-based optimisation vary across models and datasets. For Run 01, optimisation improves event F1-scores on Siena and TUH but reduces performance on CHB-MIT and SeizeIT1. Runs 02–04 generally exhibit smaller improvements or a deterioration in performance relative to their original configurations.

These results demonstrate that improvements obtained on the validation recordings do not generalise to unseen recordings that well. The limited number of validation subjects may contribute to this behaviour and highlight the need for cross-dataset evaluation to assess generalisation.

<div align="center">
    <img src="figure/benchmarking/comparison_false_alarms_per_day.png" width="95%" alt="Official SzCORE false alarms per day comparison"/>
</div>

<p align="center">
    <em>False alarms per day across training experiments, inference configurations and evaluation datasets.</em>
</p>

Weighted oversampling (Run 02) consistently produces the lowest false alarm rates across the four test datasets, although this is accompanied by lower seizure detection sensitivity and generally lower event F1-scores.

The trade-off between sensitivity and false alarms is evident for Run 01. Optimised mean aggregation increases the CHB-MIT test event sensitivity from 0.5893 to 0.9375, while the false alarm rate increases from 2.82 to 13.87 false alarms per day. This leads to a decrease of the F1-score from 0.6636 to 0.6190 despite the improvement in sensitivity.

Among the optimised configurations, mean aggregation performs the best in terms of low false alarm rate across all four models and test datasets compared with the optimised baseline and centre configurations. However, this reduction is not always followed by an improvement in event F1-score. As the stride and classification threshold are optimised jointly with the aggregation method, these differences cannot be attributed to the aggregation method alone.

No single training or inference configuration consistently outperforms the others across all evaluation datasets. The low event F1-scores on independent datasets highlight the limitations of cross-dataset generalisation. In addition, the observed trade-off between detection sensitivity and false alarm rates show the importance of considering multiple metrics when selecting an inference configuration.

This is only a subset of evaluation metrics discussed. The reader can use the following section to reproduce the complete set of figures and tables for all four runs and all evaluation datasets, and investigate additional aspects of the experimental results.

### 7.5 Reproducing Tables and Figures

The analysis and visualisation scripts operate on saved training logs, extracted training metrics, window predictions, validation search results and official SzCORE evaluation outputs. Once these intermediate results are available, the figures can be regenerated without repeating model training or inference.

#### Training Performance

Extract epoch-level training and validation metrics from the training logs and generate the corresponding figures:

```bash
for run in 01 02 03 04; do
    python -m scripts.extract_training_metrics results/chbmit_run${run}
    python -m scripts.plot_training_metrics results/chbmit_run${run}
done
```

The training class imbalance can additionally be investigated using [`scripts/plot_training_imbalance.py`](scripts/plot_training_imbalance.py). The extracted training metrics are subsequently used to generate the comparative training figures across all four experiments.

#### Window-Level Analysis

For example, to calculate the window-level metrics for Run 01 on the CHB-MIT test set:

```bash
python -m scripts.analyse_window_predictions \
    --predictions-dir results/chbmit_run01/test_predictions \
    --annotations-dir data/szcore_chbmit_test_annotations \
    --dataset-name chbmit \
    --output-dir results/chbmit_run01/diagnostics/window_comparison/chbmit
```

Repeat this procedure for each run and evaluation dataset, adjusting the input and output directories accordingly.

#### Comparative Analysis

Define the directories containing the four experimental results:

```bash
RUNS=(
    results/chbmit_run01
    results/chbmit_run02
    results/chbmit_run03
    results/chbmit_run04
)
```

Generate the comparative training figures:

```bash
python -m scripts.compare_training_runs \
    --runs "${RUNS[@]}" \
    --output-dir results/comparison/training_four_runs
```

Generate the window-level performance comparisons:

```bash
python -m scripts.compare_window_runs \
    --runs "${RUNS[@]}" \
    --output-dir results/comparison/window_four_runs
```

Generate the temporal aggregation and inference stride comparisons:

```bash
python -m scripts.compare_multistride_runs \
    --runs "${RUNS[@]}" \
    --output-dir results/comparison/multistride_four_runs
```

Generate the official SzCORE performance comparisons:

```bash
python -m scripts.compare_official_runs \
    --runs "${RUNS[@]}" \
    --output-dir results/comparison/official_four_runs
```

The consolidated numerical results and figures are organised as follows:

```text
results/comparison/
├── training_four_runs/
├── window_four_runs/
├── multistride_four_runs/
└── official_four_runs/
```

#### Additional Analysis and Visualisation

Additional scripts are available for investigating individual aspects of the experimental results:

| Script | Purpose |
|---|---|
| [`analyse_temporal_alignment.py`](scripts/analyse_temporal_alignment.py) | Influence of window alignment |
| [`plot_aggregated_predictions.py`](scripts/plot_aggregated_predictions.py) | Comparison of temporal aggregation methods |
| [`plot_threshold_optimisation.py`](scripts/plot_threshold_optimisation.py) | Influence of classification thresholds |
| [`plot_multistride_evaluation.py`](scripts/plot_multistride_evaluation.py) | Validation performance across inference strides |
| [`plot_window_diagnostics.py`](scripts/plot_window_diagnostics.py) | Window-level classification diagnostics |
| [`plot_seizure_duration.py`](scripts/plot_seizure_duration.py) | Relationship between seizure duration and detection |
| [`plot_official_comparison.py`](scripts/plot_official_comparison.py) | Visualisation of official evaluation results |

The available command-line arguments can be inspected using the corresponding script's `--help` option.

Selected aggregate figures are included in `figure/benchmarking/`. The complete generated results, individual recording predictions and intermediate datasets are excluded from version control.

## 8. Model Weights

### 8.1 Original Pretrained Backbone

The original foundation model checkpoint is publicly available through the [CBraMod Hugging Face repository](https://huggingface.co/weighting666/CBraMod) and is included in this repository at `pretrained_weights/pretrained_weights.pth` under the Apache 2.0 licence.

The original foundation model checkpoint alone is not sufficient to reproduce the reported seizure detection results without fine-tuning.

### 8.2 Fine-tuned Checkpoints

The four fine-tuned checkpoints are available through the [CBraMod weights v1](https://github.com/andrashorkay/MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/releases/tag/cbramod-weights-v1) GitHub Release, allowing inference and evaluation without repeating the training procedure.

| Run | Training configuration | Selected epoch | Checkpoint |
|---|---|---:|---|
| 01 | Adapted SzCORE baseline | 19 | `cbramod_run01_baseline.pth` |
| 02 | Weighted oversampling | 4 | `cbramod_run02_oversampling.pth` |
| 03 | Temporal augmentation | 6 | `cbramod_run03_augmentation.pth` |
| 04 | Original reproduction | 2 | `cbramod_run04_reproduction.pth` |

All checkpoints were selected according to the validation ROC-AUC.

The checkpoints can be downloaded manually from the release page or using the GitHub CLI. From the `CBraMod/` directory, run:

```bash
gh release download cbramod-weights-v1 \
    --pattern "*.pth" \
    --pattern "SHA256SUMS.txt" \
    --pattern "LICENSE.txt" \
    --dir weights
```

The integrity of the downloaded checkpoints can be verified using:

```bash
(cd weights && sha256sum -c SHA256SUMS.txt)
```

The downloaded checkpoint paths can be supplied directly to the inference scripts using the `--weights` argument, as described in Section 5. The checkpoints are intended for research and benchmarking and have not been validated for clinical use.

## 9. Licence and Citation

This implementation is based on the original [CBraMod repository](https://github.com/wjq-learning/CBraMod). The original source code is distributed under the MIT licence, which is retained in [LICENSE](LICENSE). The pretrained backbone is distributed under the Apache 2.0 licence, retained in [pretrained_weights/LICENSE](pretrained_weights/LICENSE). The fine-tuned checkpoints are derived from this backbone and were trained on the CHB-MIT dataset, distributed under the [Open Data Commons Attribution Licence v1.0](https://opendatacommons.org/licenses/by/1-0/). Users of this implementation should also comply with the licences and access conditions of the datasets used in the experiments. When using CBraMod, please cite the original publication:

```bibtex
@inproceedings{wang2025cbramod,
    title={{CB}raMod: A Criss-Cross Brain Foundation Model for {EEG} Decoding},
    author={Jiquan Wang and Sha Zhao and Zhiling Luo and Yangxuan Zhou and Haiteng Jiang and Shijian Li and Tao Li and Gang Pan},
    booktitle={The Thirteenth International Conference on Learning Representations},
    year={2025},
    url={https://openreview.net/forum?id=NPNUHgHF2w}
}
```

The adapted benchmarking and evaluation procedure also relies on the [SzCORE framework](https://epilepsybenchmarks.com/).