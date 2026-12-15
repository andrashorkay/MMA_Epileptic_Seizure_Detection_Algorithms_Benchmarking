# Epilepsy2Bids

Library for converting EEG datasets of people with epilepsy to [EEG-BIDS](https://doi.org/10.1038/s41597-019-0104-8) compatible datasets. These datasets comply with the [ILAE and IFCN minimum recording standards](https://doi.org/10.1016/j.clinph.2023.01.002). They provide annotations that are [HED-SCORE](http://arxiv.org/pdf/2310.15173) compatible. The datasets are formatted to be operated by the [SzCORE seizure validation framework](https://doi.org/10.1111/epi.18113).

This version of `epilepsy2bids` extends the original [ESL implementation](https://github.com/esl-epfl/epilepsy2bids) to support the Helsinki neonatal EEG seizure dataset (NICU), as part of the CS-433 Machine Learning seizure detection benchmarking project at EPFL.

The library provides tools to:

- Convert EEG datasets to BIDS.
- Load and manipulate EDF files.
- Load and manipulate seizure annotation files.

Currently, the following datasets are supported:

- [PhysioNet CHB-MIT Scalp EEG Database v1.0.0](https://doi.org/10.13026/C2K01R)
- [KULeuven SeizeIT1](https://doi.org/10.48804/P5Q0OJ)
- [Siena Scalp EEG Database v1.0.0](https://doi.org/10.13026/s309-a395)
- [TUH EEG Seizure Corpus](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [Helsinki Neonatal EEG Seizure Dataset](https://doi.org/10.5281/zenodo.4940267) — added as part of this project.

## Installation

The epilepsy2bids package is released for macOS, Windows, and Linux, on [PyPI](https://pypi.org/project/epilepsy2bids/). It can be installed using pip:

```bash
python -m pip install -U pip
python -m pip install -U epilepsy2bids
```

It can also be installed from source with a modern build of `pip` :

```bash
python -m pip install -U pip
git clone https://github.com/esl-epfl/epilepsy2bids.git
cd epilepsy2bids
python -m pip install -e .
```

### Installation of the extended version

To use the NICU converter implemented as part of this project, install the local version of `epilepsy2bids` from the benchmarking repository.

From the root of the benchmarking repository:

```bash
python -m pip install -e ./epilepsy2bids
```

## Code

The primary function of `epilepsy2bids` is to convert EEG dataset to BIDS by calling the `convert()` for a given dataset.

```python
from epilepsy2bids.bids.chbmit.convert2bids import convert

convert(root: Path, outDir: Path)
```

In addition, the library provides the `Eeg` and `Annotation` classes that be used to manipulate EEG recordings.

### NICU Dataset Conversion

The NICU converter supports the conversion of the Helsinki neonatal EEG seizure dataset into the EEG-BIDS format used by SzCORE. The implementation reuses the existing `epilepsy2bids` conversion pipeline and introduces dataset-specific functionality for:

- Loading seizure annotations from three independent experts (A, B and C).
- Standardising the 19 EEG channels to a common-average reference while retaining the original sampling frequency of 256 Hz.
- Correcting incompatible EDF header declarations without modifying the original recordings.
- Importing clinical information into the BIDS participant metadata.

The annotation expert can be selected through the `expert` argument of the conversion function. Expert A is used by default.

For example, from the `epilepsy2bids/` directory:

```python
from pathlib import Path
from epilepsy2bids.bids.nicu.convert2bids import convert

convert(
    root=Path("../data/raw/nicu"),
    outDir=Path("../data/bids/nicu_A_full"),
    expert="A"
)
```

Each expert-specific dataset must be exported to a separate output directory to preserve the independent seizure annotations.

Detailed instructions regarding data preparation, conversion and validation are provided in the [NICU dataset documentation](src/epilepsy2bids/bids/nicu/README.md).

### Adding support for a new dataset

All dataset converters should implement the `convert()` method. To assist many helper functions and generic code is already available in `src.epilepsy2bids.bids.convert2bids.py`. Examples of implementation are available in the supported datasets.
