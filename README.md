# Epileptic Seizure Detection Algorithms Benchmarking
This repository contains a project developed as part of the **[CS-433](https://edu.epfl.ch/coursebook/en/machine-learning-CS-433) Machine Learning** course at [EPFL](https://www.epfl.ch/), supervised by the **[Embedded Systems Laboratory (ESL)](https://www.epfl.ch/labs/esl/)**.
## 1. Project Overview
This project benchmarks three machine learning approaches for epileptic seizure detection using electroencephalography (EEG) data, published in 2025 and 2026. The project is organised into three stages:

- **Model selection:** Literature review and selection of models based on source code availability, dataset accessibility and computational feasibility.
- **SzCORE adaptation:** Adaptation of data preprocessing, model inputs and prediction formats to ensure compatibility with the [SzCORE](https://epilepsybenchmarks.com/) benchmarking framework [\[1\]](#ref-szcore).
- **Performance evaluation:** Evaluation of seizure detection performance and cross-dataset generalisation using standardised sample-level and event-level metrics, alongside investigations of alternative training and inference strategies.

As an additional contribution to the Embedded Systems Laboratory, the project extends the [`epilepsy2bids`](https://github.com/esl-epfl/epilepsy2bids) library [\[1\]](#ref-szcore) to support the conversion of the Helsinki neonatal EEG dataset into a BIDS-compatible format.
## 2. Selected Models
### 2.1 CBraMod

[CBraMod](https://github.com/wjq-learning/CBraMod) (Criss-Cross Brain Foundation Model), introduced by Wang et al. (2025) [\[2\]](#ref-cbramod), is a foundation model for EEG decoding published at ICLR 2025. Its architecture employs a criss-cross transformer that separately models spatial and temporal dependencies through parallel attention mechanisms.

The model was pretrained on the [Temple University Hospital EEG Corpus (TUEG)](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) using masked EEG reconstruction and evaluated on several downstream EEG classification tasks, including epileptic seizure detection on [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/).

Both the original source code and [pretrained weights](https://huggingface.co/weighting666/CBraMod) are publicly available. This project uses the original pretrained weights and fine-tunes the model on CHB-MIT for seizure detection within the [SzCORE](https://epilepsybenchmarks.com/) benchmarking framework [\[1\]](#ref-szcore).

The implementation and adaptation of CBraMod can be found in the [CBraMod subdirectory](./CBraMod/), together with detailed documentation and instructions for reproducing the experiments.

- [Original publication](https://arxiv.org/abs/2412.07236)
- [Original implementation and pretrained weights](https://github.com/wjq-learning/CBraMod)
- **Licence:** MIT

### 2.2 DBConformer
### 2.3 PySeizure

## 3. Datasets

The CHB-MIT, Siena, SeizeIT1 and TUH datasets were provided by ESL in a SzCORE-compatible format on the EPFL Research Computing Platform ([RCP](https://www.epfl.ch/research/facilities/rcp/)). Some datasets are openly accessible, while others are subject to access restrictions and data usage agreements.

The Helsinki NICU dataset was obtained independently and converted into the SzCORE-compatible format as part of this project.

Instructions for model-specific data preparation are provided in the corresponding model subdirectories.

### 3.1 CHB-MIT

The CHB-MIT Scalp EEG Database [\[5\]](#ref-chbmit) contains long-term EEG recordings from 23 paediatric patients with epilepsy, organised into 24 recording sessions. The dataset is openly accessible.

- [Original dataset – PhysioNet](https://physionet.org/content/chbmit/1.0.0/)
- [SzCORE dataset description and BIDS version](https://epilepsybenchmarks.com/datasets/chbmit/)

### 3.2 Siena

The Siena Scalp EEG Database [\[6\]](#ref-siena) contains EEG recordings from 14 adult patients with epilepsy, collected at the University of Siena. The dataset is openly accessible.

- [Original dataset – PhysioNet](https://physionet.org/content/siena-scalp-eeg/1.0.0/)
- [SzCORE dataset description and BIDS version](https://epilepsybenchmarks.com/datasets/siena/)

### 3.3 SeizeIT

The SeizeIT1 dataset [\[7\]](#ref-seizeit) contains long-term EEG recordings from 42 patients undergoing pre-surgical evaluation at UZ Leuven. Access was provided by ESL and external availability was not verified.

- [Original dataset – KU Leuven](https://doi.org/10.48804/P5Q0OJ)
- [SzCORE dataset description](https://epilepsybenchmarks.com/datasets/seizeit/)

### 3.4 TUH

The Temple University Hospital EEG Seizure Corpus (TUSZ) [\[8\]](#ref-tuh)is a subset of the TUH EEG Corpus containing clinical EEG recordings from 675 patients, with expert seizure annotations. Access requires authorisation from the dataset provider.

- [Original dataset and access instructions](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [SzCORE dataset description](https://epilepsybenchmarks.com/datasets/tuh/)

### 3.5 Helsinki NICU

The Helsinki Neonatal Intensive Care Unit (NICU) dataset [\[9\]](#ref-nicu) contains EEG recordings from 79 neonates, with seizure annotations independently provided by three experts. The dataset is openly accessible.

The original dataset release does not follow the SzCORE data format. As part of this project, the `epilepsy2bids` library was extended to support its conversion. Further details are provided in [Section 11](#11-nicu-to-bids-extension).

- [Original dataset – Zenodo](https://zenodo.org/records/4940267)
- [Dataset publication](https://doi.org/10.1038/sdata.2019.39)
- [Extended epilepsy2bids library](./epilepsy2bids/)

## 4. Benchmarking Framework
### 4.1 SzCORE

[SzCORE](https://epilepsybenchmarks.com/) is an open-source framework developed to standardise the evaluation and comparison of EEG-based epileptic seizure detection algorithms [\[1\]](#ref-szcore). It provides a common data format based on EEG-BIDS and HED-SCORE annotations as well as standardised evaluation procedures and performance metrics.

While all models use SzCORE-compatible datasets as their starting point, their input requirements may differ from the prescribed data format. Thus, model-specific preprocessing may be applied to account for differences in EEG channel selection, electrode montages, sampling frequencies, signal normalisation and input window durations.

This approach preserves the original model architectures and their input requirements while ensuring a common reference data format and evaluation methodology. Model predictions are then converted into SzCORE-compatible seizure annotations for performance evaluation.

The project uses the following libraries provided by the framework:

- [`epilepsy2bids`](https://github.com/esl-epfl/epilepsy2bids): conversion of EEG datasets and seizure annotations into the standardised data format.
- [`timescoring`](https://github.com/esl-epfl/timescoring): computation of sample-based and event-based seizure detection metrics.
- [`szcore-evaluation`](https://github.com/esl-epfl/szcore-evaluation): evaluation of predicted seizure annotations against reference annotations.

## 5. Repository Structure

The repository is organised into model-specific subdirectories. Each model subdirectory contains its implementation, adaptations and instructions for reproducing the corresponding experiments.

```text
MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/
├── CBraMod/           # CBraMod implementation and SzCORE adaptation
├── CBraMod_run04/     # Reproduction of the original CBraMod experiments
├── DBConformer/       # DBConformer implementation and adaptation
├── PySeizure/         # PySeizure implementation and adaptation
├── epilepsy2bids/     # Extended library supporting NICU conversion
├── configs/           # Configuration files
├── data/              # Dataset directory
├── notebooks/         # Exploratory analysis and visualisation
├── reports/           # Project documentation and reports
├── results/           # Benchmarking results
├── src/               # Shared source code
├── tests/             # Testing and validation scripts
├── weights/           # Model weights
├── LICENSE
├── README.md
└── requirements.txt
```

Model-specific dependencies, preprocessing procedures, training configurations and inference instructions are documented in the corresponding subdirectories. The EEG datasets are not distributed with this repository.

## 6. Installation and Environment

All Python dependencies required for the three models, data preprocessing and performance evaluation are specified in the  [`requirements.txt`](./requirements.txt) file and can be installed using:

```bash
pip install -r requirements.txt
```

Model-specific configuration and execution instructions are provided in the corresponding subdirectories.
## 7. Reproducing the Experiments

Each model is executed independently using its own preprocessing, training, inference and evaluation scripts. The corresponding scripts, configurations and instructions for reproducing the experiments are provided in the respective model subdirectories:

- [CBraMod](./CBraMod/)
- [DBConformer](./DBConformer/)
- [PySeizure](./PySeizure/)

No unified execution script is provided for benchmarking all three models, as each model is implemented and executed independently.

## 8. Pretrained and Fine-tuned Weights

The pretrained weights (provided by the model authors or generated as part of this project) and the fine-tuned weights are included in the repository to facilitate the reproduction of the benchmarking results without repeating the training procedure.

| Model | Pretrained weights source | Repository weights |
|---|---|---|
| CBraMod | [Hugging Face](https://huggingface.co/weighting666/CBraMod) | [Weights](./CBraMod/weights/) |
| DBConformer | To be completed | [Weights](./DBConformer/weights/) |
| PySeizure | To be completed | [Weights](./PySeizure/weights/) |

Details regarding the available weights, corresponding experimental configurations and procedures for reproducing the pretraining and fine-tuning are provided in the respective model subdirectories.
## 9. Results
### 9.1 Model-Specific Results
MISSING
#### 9.1.1 CBraMod
MISSING
#### 9.1.2 DBConformer
MISSING
#### 9.1.3 PySeizure
MISSING
### 9.2 Cross-Model Comparison
MISSING
#### 9.2.1 Sample-Based Evaluation
MISSING
#### 9.2.2 Event-Based Evaluation
MISSING

## 10. NICU-to-BIDS Extension

As an additional contribution to the Embedded Systems Laboratory, the [`epilepsy2bids`](https://github.com/esl-epfl/epilepsy2bids) library was extended to support the conversion of the Helsinki Neonatal Intensive Care Unit (NICU) EEG dataset into a SzCORE-compatible format.

### 10.1 Implementation

The extension follows the existing structure and conversion methodology of the `epilepsy2bids` library. The main additions include:

- Loading and conversion of the original seizure annotations provided by the three independent experts (A, B and C).
- Standardisation of the 19 EEG channels to the common-average reference montage.
- Conversion of EEG recordings and seizure annotations into the SzCORE-compatible format.
- Generation of the required BIDS metadata and directory structure.
- Preservation of the original sampling frequency of 256 Hz.
- Annotation of three experts are processed independently, so the dataset can be evaluated against eahc expert's annotations without the need for a consensur labelling strategy (which could be a future extension).

The  implementation is available in the [`epilepsy2bids`](./epilepsy2bids/) subdirectory, with instructions on how to use and how to run validation tests. 

### 10.3 Validation

The conversion procedure is validated across all 79 EEG recordings and the annotations of all three experts to ensure that the conversion preserves the original EEG information and seizure annotations while satisfying the SzCORE data format requirements.

The validation procedure covers the following acceptance criteria:

- **Recording integrity:** preservation of recording durations, sampling frequencies and sample counts.
- **Channel configuration:** correct channel naming, ordering and reference montage in accordance with SzCORE requirements.
- **Signal integrity:** preservation of the reference-transformed EEG signal values within the numerical precision of the EDF format.
- **Annotation integrity:** exact reconstruction of the original seizure annotation masks at a temporal resolution of 1 Hz.
- **Inter-expert consistency:** identical EEG signals across the three expert-specific dataset versions, with differences only related to the annotations and labelling expert metadata.
- **Format compliance:** conformity of the generated metadata, file naming conventions and directory structure with the applicable BIDS and SzCORE specifications.
- **Dataset completeness:** successful conversion of all 79 recordings and their corresponding annotations for each expert.

The validation scripts and instructions for executing the tests are provided in the [`epilepsy2bids`](./epilepsy2bids/) subdirectory.
## 12. Known Limitations

The following limitations should be considered when interpreting the benchmarking results:

- **Model-specific input requirements:** although all models are evaluated within the SzCORE framework, differences in EEG channel selection, electrode montages, sampling frequencies, signal normalisation and input window durations mean that the models do not necessarily receive equivalent EEG information.
- **Training strategies and implementation decisions:** differences in pretraining datasets, fine-tuning procedures, training configurations and class imbalance handling limit the extent to which performance differences can be attributed solely to the model architectures. Where the original publications or implementations did not provide sufficient detail, additional implementation decisions were made within this project, which may partly explain discrepancies between the observed and originally reported performance.
- **Dataset heterogeneity:** differences in patient populations, recording conditions, EEG acquisition systems and seizure annotation procedures may influence cross-dataset generalisation. The Helsinki NICU dataset differs substantially from the other datasets due to its neonatal population. Differences in brain development, EEG characteristics and seizure manifestations may therefore partly explain the observed generalisation performance between neonatal and adult or non-neonatal paediatric populations.
- **Class imbalance and training difficulties:** the limited proportion of seizure activity in long-term EEG recordings presents a considerable challenge for model training. In the case of CBraMod, multiple fine-tuning experiments were required to investigate the effects of alternative training strategies, including seizure oversampling and temporal augmentation. Although these experiments provide insights into the influence of training data composition, they do not constitute an exhaustive investigation of possible approaches.
- **Computational and time constraints:** the number of training experiments, the range of configurations investigated and the extent of hyperparameter optimisation were limited by the computational resources and time available for this project. Consequently, the reported results do not necessarily represent the optimal achievable performance of each model.
- **Reproducibility of published results:** differences between the original experimental procedures and the SzCORE benchmarking protocol, including dataset partitioning, preprocessing, inference and evaluation methodologies, limit direct comparability with the performance reported in the original publications.
- **Limited evaluation on neonatal EEG:** not all selected models were evaluated on the Helsinki NICU dataset. Extending the benchmarking experiments to include all three models on neonatal EEG would provide further insights into their suitability for neonatal seizure detection and their ability to generalise across different age groups and clinical populations. This constitutes a direction for future work.
## 13. Team Contributions

Each team member was primarily responsible for the implementation, adaptation to SzCORE and performance evaluation of one of the three selected models.

| Team Member | Primary Responsibility | Email | GitHub |
|---|---|---|---|
| András Horkay | CBraMod | [Email](mailto:andras.horkay@epfl.ch) | [@andrashorkay](https://github.com/andrashorkay) |
| Mathilde Aymon | DBConformer | [Email](mailto:mathilde.aymon@epfl.ch) | [@mathilde2409](https://github.com/mathilde2409) |
| Mélusine Yang Rong Plumart | PySeizure | [Email](mailto:melusine.plumart@epfl.ch) | [@plumartEPFL](https://github.com/plumartEPFL) |

The selection of models, definition of the benchmarking methodology, cross-model comparison and preparation of the final report were collaborative efforts.

Feedback, suggestions and questions regarding the overall project or individual model implementations are welcome and may be addressed to the corresponding team member(s).
## 14. References and Acknowledgements

### Scientific Publications

<a name="ref-szcore"></a>
[1] Dan, J., et al. (2025). *SzCORE: Seizure Community Open-Source Research Evaluation framework for the validation of electroencephalography-based automated seizure detection algorithms*. Epilepsia, 66(S3), 14–24. [DOI: 10.1111/epi.18113](https://doi.org/10.1111/epi.18113).

<a name="ref-cbramod"></a>
[2] Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025). *CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/2412.07236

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

### Software and Online Resources

- [Epilepsy Benchmarks](https://epilepsybenchmarks.com/)
- [SzCORE benchmarking platform](https://github.com/esl-epfl/szcore)
- [SzCORE validation framework](https://github.com/esl-epfl/sz-validation-framework)
- [epilepsy2bids](https://github.com/esl-epfl/epilepsy2bids)

### Acknowledgements

The authors acknowledge the use of large language models (LLMs), including ChatGPT and Claude, for code development, debugging and report refinement. The authors reviewed the resulting implementations and take responsibility for the code, analysis and conclusions presented in this project.