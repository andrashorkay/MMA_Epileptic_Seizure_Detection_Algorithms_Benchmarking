import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
from utils.util import to_tensor
import os
import random
import lmdb
import pickle
from scipy import signal


class CustomDataset(Dataset):
    """Load preprocessed CHB-MIT windows for the oversampling experiment."""

    def __init__(self, data_dir, mode="train"):
        super(CustomDataset, self).__init__()
        # Collect the original windows from the requested dataset partition
        self.files = [
            os.path.join(data_dir, mode, file)
            for file in os.listdir(os.path.join(data_dir, mode))
        ]

    def __len__(self):
        return len((self.files))

    def get_labels(self):
        """Retrieve binary labels in dataset order for weighted sampling."""
        labels = []

        for file in self.files:
            with open(file, "rb") as f:
                label = pickle.load(f)["y"]

            if label not in (0, 1):
                raise ValueError(f"Invalid label in {file}: {label}")

            labels.append(label)

        return np.asarray(labels, dtype=np.int64)

    def __getitem__(self, idx):
        file = self.files[idx]
        data_dict = pickle.load(open(file, "rb"))
        data = data_dict["X"]
        label = data_dict["y"]
        # Resample each 10-second EEG window from 256 Hz to 200 Hz
        data = signal.resample(data, 2000, axis=1)
        # Arrange the 16 bipolar channels into ten one-second patches
        data = data.reshape(16, 10, 200)
        # Retain the original CBraMod amplitude scaling
        return data / 100, label

    def collate(self, batch):
        """Combine individual EEG windows and labels into batch tensors."""
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label)


class LoadDataset(object):
    """Construct data loaders with optional weighted sampling during training."""

    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self):
        # Retain the same dataset partitions as the adapted baseline
        train_set = CustomDataset(self.datasets_dir, mode="train")
        val_set = CustomDataset(self.datasets_dir, mode="val")
        test_set = CustomDataset(self.datasets_dir, mode="test")

        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))
        train_sampler = None

        # Activate weighted sampling when a target positive fraction is specified
        positive_fraction = getattr(self.params, "positive_fraction", None)

        if positive_fraction is not None:
            if not 0 < positive_fraction < 1:
                raise ValueError("positive_fraction must be between 0 and 1.")

            print("Reading training labels...", flush=True)

            labels = train_set.get_labels()

            n_positive = int(np.sum(labels == 1))
            n_negative = int(np.sum(labels == 0))

            if n_positive == 0 or n_negative == 0:
                raise ValueError("Oversampling requires both classes.")

            # Distribute the target sampling probability of each class
            # uniformly across all windows belonging to that class
            weights = np.where(
                labels == 1,
                positive_fraction / n_positive,
                (1 - positive_fraction) / n_negative,
            )

            # Sample with replacement while preserving the original
            # number of training samples drawn per epoch
            train_sampler = WeightedRandomSampler(
                weights=torch.as_tensor(weights, dtype=torch.double),
                num_samples=len(train_set),
                replacement=True,
            )

            # The target positive fraction is achieved in expectation,
            # rather than enforced exactly within each batch or epoch
            print("\n=== Training sampling configuration ===")
            print("Original positive windows:", n_positive)
            print("Original negative windows:", n_negative)
            print("Target positive fraction:", positive_fraction)
            print("Samples per epoch:", len(train_set))
            print(
                "Expected positive samples per epoch:",
                len(train_set) * positive_fraction,
            )
        # Shared loading options for efficient GPU data transfer
        # and persistent data loading workers
        loader_options = {
            "batch_size": self.params.batch_size,
            "num_workers": self.params.num_workers,
            "pin_memory": True,
            "persistent_workers": self.params.num_workers > 0,
        }

        # Weighted sampling is restricted to training.
        # Validation and test loaders retain their original class distributions.
        data_loader = {
            "train": DataLoader(
                train_set,
                collate_fn=train_set.collate,
                shuffle=train_sampler is None,
                sampler=train_sampler,
                **loader_options,
            ),
            "val": DataLoader(
                val_set, collate_fn=val_set.collate, shuffle=False, **loader_options
            ),
            "test": DataLoader(
                test_set, collate_fn=test_set.collate, shuffle=False, **loader_options
            ),
        }

        return data_loader
