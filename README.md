# Epileptic Seizure Detection Algorithms Benchmarking

This repository contains a project developed as part of the **[CS-433](https://edu.epfl.ch/coursebook/en/machine-learning-CS-433) Machine Learning** course at [EPFL](https://www.epfl.ch/), supervised by the **[Embedded Systems Laboratory (ESL)](https://www.epfl.ch/labs/esl/)**.

## 1. Project Overview

This project benchmarks three machine learning approaches introduced in 2025 and 2026 for epileptic seizure detection using electroencephalography (EEG) data. The project is organised into three stages:

- **Model selection:** Literature review and selection of models based on source code availability, dataset accessibility and computational feasibility.
- **SzCORE adaptation:** Adaptation of data preprocessing, model inputs and prediction formats to ensure compatibility with the [SzCORE](https://epilepsybenchmarks.com/) benchmarking framework [\[1\]](#ref-szcore).
- **Performance evaluation:** Evaluation of seizure detection performance and cross-dataset generalisation using standardised sample-level and event-level metrics, alongside investigations of alternative training and inference strategies.

As an additional contribution to the Embedded Systems Laboratory, the project extends the [`epilepsy2bids`](https://github.com/esl-epfl/epilepsy2bids) library to support the conversion of the Helsinki neonatal EEG dataset into a SzCORE-compatible format.

## 2. Selected Models

### 2.1 CBraMod

[CBraMod](https://github.com/wjq-learning/CBraMod) (Criss-Cross Brain Foundation Model), introduced by Wang et al. (2025) [\[2\]](#ref-cbramod), is a foundation model for EEG decoding published at ICLR 2025. Its architecture employs a criss-cross Transformer that separately models spatial and temporal dependencies through parallel attention mechanisms.

The model was pretrained on the [Temple University Hospital EEG Corpus (TUEG)](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) using masked EEG reconstruction. It is evaluated on several downstream EEG classification tasks, including epileptic seizure detection on [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/).

Both the original source code and [pretrained weights](https://huggingface.co/weighting666/CBraMod) are publicly available. This project uses the original pretrained backbone and investigates four fine-tuning configurations on CHB-MIT, comprising an adapted baseline, seizure oversampling, temporal augmentation and a reproduction of the original training procedure.

The resulting models are evaluated on held-out CHB-MIT recordings and on the Siena, SeizeIT1 and TUH datasets. Alternative temporal aggregation methods, inference window strides and classification thresholds are also investigated within the [SzCORE](https://epilepsybenchmarks.com/) benchmarking framework [\[1\]](#ref-szcore).

The implementation and adaptation of CBraMod can be found in the [CBraMod subdirectory](./CBraMod/), together with detailed documentation and instructions for reproducing the experiments. The four fine-tuned checkpoints are available through [GitHub Releases](https://github.com/andrashorkay/MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/releases/tag/cbramod-weights-v1).

- [Original publication](https://arxiv.org/abs/2412.07236)
- [Original implementation](https://github.com/wjq-learning/CBraMod)
- [Original pretrained weights](https://huggingface.co/weighting666/CBraMod)
- **Source code licence:** MIT
- **Pretrained weights licence:** Apache 2.0

### 2.2 DBConformer

[DBConformer](https://github.com/wzwvv/DBConformer) (Dual-Branch Convolutional Transformer), introduced by Wang et al. (2026) [\[3\]](#ref-dbconformer), is a compact network for EEG decoding (about 198,000 parameters) published in the IEEE Journal of Biomedical and Health Informatics. Its architecture combines convolutions and Transformers in two parallel branches: a temporal branch, which models how the signal evolves, and a spatial branch, which models how the EEG channels relate to each other.

The original authors evaluated the model on motor imagery, visual evoked potentials and seizure detection. For seizure detection, they used two datasets, including the [Helsinki NICU dataset](https://zenodo.org/records/4940267) of neonatal EEG [\[9\]](#ref-nicu).

The original source code is publicly available, but the trained weights and the NICU data loader are not. This project therefore reimplements the model and the training pipeline, reproduces the published evaluation on NICU, and trains a final model on 40 neonates. This model is then evaluated, without further training, on older patients within the [SzCORE](https://epilepsybenchmarks.com/) benchmarking framework [\[1\]](#ref-szcore).

The implementation and adaptation of DBConformer can be found in the [DBConformer subdirectory](./DBConformer/), together with the trained weights, detailed documentation and instructions for reproducing the experiments.

- [Original publication](https://arxiv.org/abs/2506.21140)
- [Original implementation](https://github.com/wzwvv/DBConformer)
- **Licence:** PolyForm Noncommercial 1.0.0 (original implementation)

### 2.3 PySeizure

[PySeizure](https://github.com/bartlomiej-chybowski/PySeizure), introduced by Chybowski et al. (2025) [\[4\]](#ref-pyseizure), is an open-source machine learning framework for seizure detection across diverse clinical EEG datasets, released as an arXiv preprint in 2025. Rather than a single architecture, it combines an automated preprocessing pipeline, feature extraction, Boruta feature selection and seven classifiers: three feature-based models (logistic regression, XGBoost and a multilayer perceptron, MLP) and four deep learning models applied to the filtered signal (CNN, EEGNet, ConvLSTM and ConvTransformer). Each second of EEG is classified independently by every model, and the final decision is obtained by a vote (binary or mean) across the classifiers.

The original authors evaluated the framework within and across two datasets, [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) and the [TUH EEG Seizure Corpus (TUSZ)](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/), with and without post-processing.

The original source code is publicly available, but the trained weights are not. This project therefore retrains the seven classifiers on CHB-MIT, following the original method as closely as computationally possible, and compares their performance on test patients with the published results. The resulting models are then evaluated on the Siena, TUH, SeizeIT1 and Dianalund datasets within the [SzCORE](https://epilepsybenchmarks.com/) benchmarking framework [\[1\]](#ref-szcore), using individual models, binary and mean probability votes, and label-free post-processing.

The implementation and adaptation of PySeizure can be found in the [PySeizure subdirectory](./PySeizure/), together with detailed documentation and instructions for reproducing the experiments. The trained weights are available through [GitHub Releases](https://github.com/andrashorkay/MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/releases/tag/pyseizure-weights-v1).

- [Original publication](https://arxiv.org/abs/2508.07253)
- [Original implementation](https://github.com/bartlomiej-chybowski/PySeizure)
- **Licence:** BSD 3-Clause (original implementation)

## 3. Datasets

The CHB-MIT, Siena, SeizeIT1, TUH and Dianlund datasets were provided by ESL in a SzCORE-compatible format on the EPFL Research Computing Platform ([RCP](https://www.epfl.ch/research/facilities/rcp/)). Some datasets are openly accessible, while others are subject to access restrictions and data usage agreements.

The Helsinki NICU dataset was obtained independently and converted into a SzCORE-compatible format as part of this project.

Users wishing to reproduce the experiments must obtain the required datasets independently and comply with their respective licences and access conditions. Instructions for model-specific data preparation are provided in the corresponding model subdirectories.

### 3.1 CHB-MIT

The CHB-MIT Scalp EEG Database [\[5\]](#ref-chbmit) contains long-term EEG recordings from 23 paediatric patients with epilepsy, organised into 24 cases. Two cases correspond to recordings from the same patient. The dataset is openly accessible.

- [Original dataset – PhysioNet](https://physionet.org/content/chbmit/1.0.0/)
- [SzCORE dataset description and BIDS version](https://epilepsybenchmarks.com/datasets/chbmit/)

### 3.2 Siena

The Siena Scalp EEG Database [\[6\]](#ref-siena) contains EEG recordings from 14 adult patients with epilepsy, collected at the University of Siena. The dataset is openly accessible.

- [Original dataset – PhysioNet](https://physionet.org/content/siena-scalp-eeg/1.0.0/)
- [SzCORE dataset description and BIDS version](https://epilepsybenchmarks.com/datasets/siena/)

### 3.3 SeizeIT1

The SeizeIT1 dataset [\[7\]](#ref-seizeit) contains long-term EEG recordings from 42 patients undergoing pre-surgical evaluation at UZ Leuven. Access was provided by ESL, and external availability was not verified.

- [Original dataset – KU Leuven](https://doi.org/10.48804/P5Q0OJ)
- [SzCORE dataset description](https://epilepsybenchmarks.com/datasets/seizeit/)

### 3.4 TUH

The Temple University Hospital EEG Seizure Corpus (TUSZ) [\[8\]](#ref-tuh) is a subset of the TUH EEG Corpus containing clinical EEG recordings from 675 patients, with expert seizure annotations. Access requires authorisation from the dataset provider.

- [Original dataset and access instructions](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [SzCORE dataset description](https://epilepsybenchmarks.com/datasets/tuh/)

### 3.5 Helsinki NICU

The Helsinki Neonatal Intensive Care Unit (NICU) dataset [\[9\]](#ref-nicu) contains EEG recordings from 79 neonates, with seizure annotations independently provided by three experts. The dataset is openly accessible.

The original dataset release does not follow the SzCORE data format. As part of this project, the `epilepsy2bids` library was extended to support its conversion. Further details are provided in [Section 10](#10-nicu-to-bids-extension).

- [Original dataset – Zenodo](https://zenodo.org/records/4940267)
- [Dataset publication](https://doi.org/10.1038/sdata.2019.39)
- [Extended epilepsy2bids library](./epilepsy2bids/)

### 3.6 Dianalund

The Dianalund dataset [\[10\]](#ref-dianalund) contains 4,360 hours of EEG recordings from 65 patients, predominantly adults, collected at the Filadelfia Danish Epilepsy Centre between 2018 and 2020. A total of 398 seizures were annotated by three independent experts. The dataset is largely kept private for independent evaluation of seizure detection algorithms.

- [SzCORE dataset description](https://epilepsybenchmarks.com/datasets/dianalund/)

## 4. Benchmarking Framework

### 4.1 SzCORE

[SzCORE](https://epilepsybenchmarks.com/) is an open-source framework developed to standardise the evaluation and comparison of EEG-based epileptic seizure detection algorithms [\[1\]](#ref-szcore). It provides a common data format based on EEG-BIDS and HED-SCORE annotations, alongside standardised evaluation procedures and performance metrics.

Although the benchmarking experiments use SzCORE-compatible datasets, the selected models have different input requirements. Thus, model-specific preprocessing is applied to account for differences in EEG channel selection, electrode montages, sampling frequencies, signal normalisation and input window durations.

This approach allows the original model architectures and their respective input requirements to be preserved while establishing a common reference data format and evaluation methodology. Model predictions are converted into SzCORE-compatible seizure annotations, expressed as seizure onset times and durations, before performance evaluation.

The project uses the following libraries provided by the framework:

- [`epilepsy2bids`](https://github.com/esl-epfl/epilepsy2bids): conversion of EEG datasets and seizure annotations into the standardised data format.
- [`timescoring`](https://github.com/esl-epfl/timescoring): computation of sample-based and event-based seizure detection metrics.
- [`szcore-evaluation`](https://github.com/esl-epfl/szcore-evaluation): evaluation of predicted seizure annotations against reference annotations.

### 4.2 Experimental Protocol

The experimental protocol is designed to assess both seizure detection performance and the ability of the selected models to generalise across different EEG datasets. The experiments comprise the following evaluation strategies:

- **Reproduction of published experiments:** reproduction of the original training and evaluation procedures where the necessary information, datasets and computational resources are available.
- **Within-dataset evaluation:** assessment of model performance on held-out patients from the dataset used for training or fine-tuning.
- **Cross-dataset evaluation:** assessment of model generalisation to other EEG datasets without additional model training.
- **Model-specific experiments:** investigation of alternative preprocessing, training and inference strategies, including approaches to address class imbalance, temporal aggregation and classification threshold selection.

Each model follows an experimental protocol adapted to its architecture, original implementation and available training resources. Consequently, the training datasets, patient partitions, validation procedures and inference configurations are not necessarily identical across the three models. In general, validation data are used for model selection, classification threshold selection and inference configuration optimisation, while held-out test data are used for performance evaluation. The selected configurations are retained during subsequent cross-dataset evaluation, unless stated otherwise in model documentation.

The use of a common evaluation framework facilitates the comparison of the three approaches. However, differences in their experimental protocols must be considered when interpreting the benchmarking results. More details of dataset partitioning, preprocessing, training configurations, model selection and inference procedures are provided in the documentation of each model.

### 4.3 Evaluation Metrics

Performance is evaluated using the two complementary scoring methodologies defined by SzCORE [\[1\]](#ref-szcore):

- **Sample-based evaluation:** predicted and reference annotations are compared at a temporal resolution of 1 Hz to assess the agreement between predicted and annotated seizure intervals.
- **Event-based evaluation:** individual seizure detections are assessed based on temporal overlap between predicted and reference events, accounting for the temporal tolerances and event-processing rules defined by the framework.

The following performance metrics are considered:

| Metric                                           | Evaluation level | Description                                                                                                       |
| ------------------------------------------------ | ---------------- | ----------------------------------------------------------------------------------------------------------------- |
| Sensitivity (Recall)                             | Sample and event | Proportion of reference seizure samples or events correctly detected.                                             |
| Precision                                        | Sample and event | Proportion of predicted seizure samples or events corresponding to reference annotations.                         |
| F1-score                                         | Sample and event | Harmonic mean of sensitivity and precision.                                                                       |
| False alarms per day (FA/day)                    | Event            | Number of false-positive seizure events normalised to 24 hours of recording.                                      |
| False-positive duration per day (FP seconds/day) | Sample           | Duration of incorrectly predicted seizure activity, expressed in seconds and normalised to 24 hours of recording. |

For patient-level aggregation, performance metrics are computed for individual patients and then averaged across the evaluated population. Therefore, each patient contributes equally to the aggregated metric, irrespective of their total recording duration or number of seizures. Undefined metric values are handled according to the evaluation implementation. Additional classification metrics, such as the area under the receiver operating characteristic curve (ROC-AUC) and the area under the precision-recall curve (PR-AUC), are computed where applicable to assess model discrimination independently of a fixed classification threshold.

The official SzCORE evaluation metrics are used for the cross-model comparison, while additional classification metrics are used for model-specific performance analyses.

## 5. Repository Structure

The repository is organised into model-specific subdirectories, each containing the corresponding implementation, adaptations, experimental configurations and documentation. The extended `epilepsy2bids` library and the scientific report are provided in separate subdirectories.

```text
MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/
├── CBraMod/           # CBraMod implementation, SzCORE adaptation and benchmarking
├── DBConformer/       # DBConformer implementation, reproduction and benchmarking
├── PySeizure/         # PySeizure implementation, adaptation and benchmarking
├── epilepsy2bids/     # Extended library supporting NICU-to-BIDS conversion
├── report/            # Scientific report and associated documents
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

Model-specific documentation provides more detailed instructions for the reproduction of the experiments. All datasets must be obtained independently.

## 6. Installation and Environment

The Python dependencies required for the three models, data preprocessing and performance evaluation are specified in the root [`requirements.txt`](./requirements.txt) file. If the user intends to use the NICU-to-BIDS conversion functionality, the `epilepsy2bids` library must also be installed. This can be done by installing the dependencies and the local version of `epilepsy2bids` from the root directory of the repository:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ./epilepsy2bids
```

Additional model-specific configuration and execution instructions are provided in the corresponding subdirectories.

## 7. Reproducing the Experiments

Each model is executed independently using its own preprocessing, training, inference and evaluation scripts. Detailed instructions for reproducing the experiments are provided in the respective model documentation:

- [CBraMod](./CBraMod/README.md)
- [DBConformer](./DBConformer/README.md)
- [PySeizure](./PySeizure/README.md)

Instructions for converting the Helsinki NICU dataset are provided in the [epilepsy2bids documentation](./epilepsy2bids/README.md).

## 8. Pretrained and Fine-tuned Weights

The trained models are made available to facilitate reproduction of the benchmarking results without repeating the training procedures. Depending on the model, these are stored directly in the repository or distributed through GitHub Releases.

| Model       | Original pretrained weights                                                                            | Weights generated in this project                                                                                                          |
| ----------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| CBraMod     | [Hugging Face](https://huggingface.co/weighting666/CBraMod), [local copy](./CBraMod/pretrained_weights/) | [GitHub Release](https://github.com/andrashorkay/MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/releases/tag/cbramod-weights-v1)   |
| DBConformer | Not provided by the original authors                                                                   | [Model documentation](./DBConformer/README.md)                                                                                              |
| PySeizure   | Not used in this project                                                                               | [GitHub Release](https://github.com/andrashorkay/MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/releases/tag/pyseizure-weights-v1) |

Details regarding the available weights, corresponding experimental configurations and training procedures are provided in the respective model documentation.

## 9. Results

### 9.1 Model-Specific Results

**CBraMod:** Four fine-tuning configurations were evaluated on CHB-MIT, Siena, SeizeIT1 and TUH. Temporal augmentation (Run 03) achieved the highest window-level ROC-AUC (87.34%) and PR-AUC (37.54%) on held-out CHB-MIT patients. Inference optimisation improved validation event F1-scores, but these improvements did not consistently generalise across datasets.

Detailed results: [CBraMod documentation](./CBraMod/README.md).

**DBConformer:** The original experiments were reproduced on the Helsinki NICU dataset, achieving a window-level ROC-AUC of 75.45%, compared with 72.08% in the original publication. Evaluation on the SzCORE datasets showed high seizure detection sensitivity but frequent false alarms.

Detailed results: [DBConformer documentation](./DBConformer/README.md).

**PySeizure:** The seven classifiers were retrained on CHB-MIT. Their mean probability vote achieved a ROC-AUC of 0.937 on held-out patients, compared with 0.904 in the original publication. Performance decreased across external datasets, and the inclusion of deep learning models did not consistently improve event F1-scores.

Detailed results: [PySeizure documentation](./PySeizure/README.md).

### 9.2 Cross-Model Comparison

The following table presents the SzCORE benchmarking results averaged over patients. CBraMod-01 and CBraMod-02 correspond to Runs 01 and 02 using optimised mean and baseline aggregation, respectively. PySeizure uses the mean probability vote of all seven classifiers with label-free post-processing.

| Dataset   | Model       | Event sensitivity | Event precision |       Event F1 | FA/day | Sample F1 |
| --------- | ----------- | ----------------: | --------------: | -------------: | -----: | --------: |
| Siena     | DBConformer |              0.84 |            0.08 |           0.11 |    179 |      0.08 |
| Siena     | PySeizure   |              0.69 |            0.12 |           0.12 |    122 |      0.07 |
| Siena     | CBraMod-01  |              0.27 |            0.40 | **0.20** |  15.25 |      0.10 |
| Siena     | CBraMod-02  |             0.007 |            0.25 |          0.013 |   0.59 |     0.004 |
| TUH       | DBConformer |              0.86 |            0.16 | **0.20** |    205 |      0.11 |
| TUH       | PySeizure   |              0.33 |            0.19 |           0.15 |     50 |      0.07 |
| TUH       | CBraMod-01  |              0.14 |            0.32 |           0.12 |  11.71 |      0.04 |
| TUH       | CBraMod-02  |              0.03 |            0.39 |           0.04 |   1.06 |      0.01 |
| SeizeIT1  | DBConformer |              0.91 |           0.005 |           0.01 |  208.4 |    0.0035 |
| SeizeIT1  | PySeizure   |              0.68 |            0.02 |           0.03 |     62 |      0.04 |
| SeizeIT1  | CBraMod-01  |              0.16 |            0.07 | **0.07** |   3.03 |      0.05 |
| SeizeIT1  | CBraMod-02  |              0.04 |            0.15 |           0.04 |   0.35 |      0.02 |
| CHB-MIT   | DBConformer |              0.99 |            0.03 |           0.05 |    271 |      0.01 |
| CHB-MIT   | PySeizure   |                — |              — |             — |     — |        — |
| CHB-MIT   | CBraMod-01  |                — |              — |             — |     — |        — |
| CHB-MIT   | CBraMod-02  |                — |              — |             — |     — |        — |
| Dianalund | DBConformer |                — |              — |             — |     — |        — |
| Dianalund | PySeizure   |              0.77 |            0.02 |           0.03 |    120 |      0.26 |
| Dianalund | CBraMod-01  |                — |              — |             — |     — |        — |
| Dianalund | CBraMod-02  |                — |              — |             — |     — |        — |

FA/day denotes false alarms per day. Dashes indicate unavailable or excluded results. CHB-MIT results are excluded from the cross-model comparison for PySeizure and CBraMod because the dataset was used for training or fine-tuning.

No model consistently outperformed the others across the evaluated datasets. DBConformer detects more seizures but raises frequent false alarms, while CBraMod produces fewer false alarms at the expense of lower sensitivity. PySeizure generally lies between the two.

All three models achieved event F1-scores no higher than 0.20 on external datasets. Differences in training populations, preprocessing and inference strategies limit the extent to which these results can be attributed to model architecture alone.

Further experimental results and discussion are provided in the [scientific report](./report/).

## 10. NICU-to-BIDS Extension

As an additional contribution to the Embedded Systems Laboratory, the [`epilepsy2bids`](https://github.com/esl-epfl/epilepsy2bids) library was extended to support the conversion of the Helsinki Neonatal Intensive Care Unit (NICU) EEG dataset into a SzCORE-compatible format.

### 10.1 Implementation

The extension follows the existing structure and conversion methodology of the `epilepsy2bids` library. The main additions include:

- Loading and conversion of the original seizure annotations provided by the three independent experts (A, B and C).
- Selection and standardisation of the 19 EEG channels using a common-average reference montage, while preserving the original sampling frequency of 256 Hz.
- Handling of incompatible EDF header information without modifying the original recordings.
- Conversion of EEG recordings and seizure annotations into the SzCORE-compatible format.
- Conversion of the available clinical and demographic information into BIDS-compatible participant metadata.
- Generation of the required BIDS metadata, file naming conventions and directory structure.

The annotations of the three experts are processed independently, allowing seizure detection algorithms to be evaluated against each expert's annotations without imposing a consensus labelling strategy. The implementation of such a strategy constitutes a possible extension of this work.

The implementation and conversion instructions are provided in the [NICU conversion documentation](./epilepsy2bids/src/epilepsy2bids/bids/nicu/README.md).

### 10.2 Validation

The validation procedure assesses the completeness and consistency of the three expert-specific dataset versions across all 79 EEG recordings. The validation covers the following:

- **Dataset completeness:** successful conversion of all 79 recordings for each expert.
- **Recording consistency:** identical recording durations, sampling frequencies and sample counts across the expert-specific versions.
- **Channel configuration:** consistent channel naming, ordering and EEG channel selection.
- **Signal consistency:** exact equality of the stored digital EEG samples across the three expert-specific versions.
- **Annotation integrity:** exact reconstruction of the original one-second seizure annotation masks for experts B and C from the converted event annotations.
- **Metadata consistency:** consistent participant information and correct identification of the labelling expert across the dataset versions.
- **Directory structure:** verification of the expected EEG files, annotation files and associated metadata.

The validation scripts and execution instructions are provided in the [`epilepsy2bids`](./epilepsy2bids/) subdirectory.

### 10.3 Attempted Conversion of CHSZ

We also considered converting [CHSZ](https://zenodo.org/records/19333249), a paediatric dataset of 27 patients, but did not pursue its conversion. The publicly available version contains four-second windows with one label per window rather than continuous recordings.

In the two files examined (subjects 7 and 15), these windows originate from separate excerpts placed consecutively, and approximately half of the windows for subject 7 are duplicates. A continuous recording could therefore not be reliably reconstructed for these subjects, making event-based performance metrics unsuitable. Conversion into a format suitable for SzCORE evaluation would require access to the original continuous recordings.

## 11. Known Limitations

- **Model inputs:** The three models use different EEG channels, electrode montages, sampling frequencies, normalisation procedures and input window durations. They are evaluated using the same framework but do not necessarily receive the same EEG information.
- **Training and reproducibility:** The models differ in their pretraining, fine-tuning and handling of class imbalance. Some implementation details were missing from the original publications and had to be decided during this project. Performance differences cannot be attributed to the model architectures alone.
- **Dataset partitioning:** The training, validation and test populations differ between models, as do the recording durations and numbers of seizures evaluated. The reproduction of the original CBraMod training procedure also retains a patient overlap between the training and validation sets.
- **Inference:** Classification thresholds, temporal aggregation and other post-processing parameters affect seizure detection performance. Parameters selected on small validation sets may not generalise to other patients.
- **Dataset differences:** Patient populations, recording conditions, EEG acquisition systems and annotation procedures vary across datasets. The Helsinki NICU dataset contains neonatal EEG, which differs from that of older patients. Only DBConformer was trained and evaluated on this dataset.
- **Class imbalance:** Seizures account for a small proportion of long-term EEG recordings. Seizure oversampling and temporal augmentation were investigated for CBraMod, but other approaches to class imbalance remain unexplored.
- **Computational and time constraints:** Available resources limited the number of training experiments and the extent of hyperparameter optimisation. Further experiments may improve the performance of each model.
- **Potential pretraining data overlap:** CBraMod was pretrained on the Temple University Hospital EEG Corpus (TUEG), while the TUH EEG Seizure Corpus (TUSZ) was used for cross-dataset evaluation. It is not known whether the pretraining and evaluation datasets contain some of the same recordings.

## 12. Team Contributions

Each team member was primarily responsible for the implementation, adaptation to SzCORE and performance evaluation of one of the three selected models.

| Team Member                 | Primary Responsibility | Email                                   | GitHub                                          |
| --------------------------- | ---------------------- | --------------------------------------- | ----------------------------------------------- |
| András Horkay              | CBraMod                | [Email](mailto:andras.horkay@epfl.ch)    | [@andrashorkay](https://github.com/andrashorkay) |
| Mathilde Aymon              | DBConformer            | [Email](mailto:mathilde.aymon@epfl.ch)   | [@mathilde2409](https://github.com/mathilde2409) |
| Mélusine Yang Rong Plumart | PySeizure              | [Email](mailto:melusine.plumart@epfl.ch) | [@plumartEPFL](https://github.com/plumartEPFL)   |

The selection of models, definition of the benchmarking methodology, cross-model comparison and preparation of the final report were collaborative efforts.

Feedback, suggestions and questions regarding the overall project or individual model implementations are welcome and may be addressed to the corresponding team member(s).

## 13. References, Licences and Acknowledgements

### Scientific Publications

<a name="ref-szcore"></a>
[1] Dan, J., et al. (2025). *SzCORE: Seizure Community Open-Source Research Evaluation framework for the validation of electroencephalography-based automated seizure detection algorithms*. Epilepsia, 66(S3), 14–24. [DOI: 10.1111/epi.18113](https://doi.org/10.1111/epi.18113).

<a name="ref-cbramod"></a>
[2] Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025). *CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/2412.07236

<a name="ref-dbconformer"></a>
[3] Wang, Z., Wang, H., Jia, T., He, X., Li, S., & Wu, D. (2026). *DBConformer: Dual-Branch Convolutional Transformer for EEG Decoding*. IEEE Journal of Biomedical and Health Informatics, 30(5), 4134–4147. https://doi.org/10.1109/JBHI.2025.3622725

<a name="ref-pyseizure"></a>
[4] Chybowski, B., Abdullateef, S., Haule, H., Gonzalez-Sulser, A., & Escudero, J. (2025). *PySeizure: A Single Machine Learning Classifier Framework to Detect Seizures in Diverse Datasets*. arXiv preprint arXiv:2508.07253. https://arxiv.org/abs/2508.07253

<a name="ref-chbmit"></a>
[5] Guttag, J. (2010). *CHB-MIT Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R

<a name="ref-siena"></a>
[6] Detti, P. (2020). *Siena Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/5d4a-j060

<a name="ref-seizeit"></a>
[7] Chatzichristos, C., & Claro Bhagubai, M. (2023). *SeizeIT1* (version 1). KU Leuven RDR. https://doi.org/10.48804/P5Q0OJ

<a name="ref-tuh"></a>
[8] Shah, V., et al. (2018). *The Temple University Hospital Seizure Detection Corpus*. Frontiers in Neuroinformatics, 12, 83. https://doi.org/10.3389/fninf.2018.00083

<a name="ref-nicu"></a>
[9] Stevenson, N. J., Tapani, K., Lauronen, L., & Vanhatalo, S. (2019). *A dataset of neonatal EEG recordings with seizure annotations*. Scientific Data, 6, 190039. https://doi.org/10.1038/sdata.2019.39

<a name="ref-dianalund"></a>
[10] SzCORE. *Dianalund Dataset* (version 1.0.0). Epilepsy Benchmarks. https://epilepsybenchmarks.com/datasets/dianalund/

### Software and Online Resources

- [Epilepsy Benchmarks](https://epilepsybenchmarks.com/)
- [SzCORE benchmarking platform](https://github.com/esl-epfl/szcore)
- [SzCORE validation framework](https://github.com/esl-epfl/sz-validation-framework)
- [epilepsy2bids](https://github.com/esl-epfl/epilepsy2bids)
- [timescoring](https://github.com/esl-epfl/timescoring)
- [szcore-evaluation](https://github.com/esl-epfl/szcore-evaluation)

### Licences

This repository incorporates and adapts existing software and pretrained models distributed under different licences. The applicable original licence terms remain in effect for their respective components.

| Component                           | Licence                                                                                 |
| ----------------------------------- | --------------------------------------------------------------------------------------- |
| CBraMod source code                 | [MIT](./CBraMod/LICENSE)                                                                 |
| CBraMod pretrained backbone         | [Apache 2.0](./CBraMod/pretrained_weights/LICENSE)                                       |
| DBConformer original implementation | [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) |
| PySeizure                           | [BSD 3-Clause](./PySeizure/LICENSE.txt)                                                  |
| epilepsy2bids                       | [MIT](./epilepsy2bids/LICENSE)                                                           |

The root [LICENSE](./LICENSE) contains the GNU General Public Licence v2. It does not supersede the licence terms applicable to third-party components. Users must also comply with the respective dataset licences and data access conditions.

### Acknowledgements

The authors thank the Embedded Systems Laboratory (ESL) at EPFL for its supervision, technical guidance and provision of SzCORE-compatible EEG datasets. The authors also acknowledge the computational resources made available through the EPFL Research Computing Platform (RCP).

The authors acknowledge the use of large language models (LLMs), including ChatGPT and Claude, for code development, debugging, documentation and report refinement. The authors reviewed the resulting implementations and take responsibility for the code, analysis and conclusions presented in this project.
