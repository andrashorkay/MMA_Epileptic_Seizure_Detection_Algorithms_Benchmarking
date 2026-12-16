import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from utils.util import to_tensor
import os
import random
import lmdb
import pickle
from scipy import signal


class CustomDataset(Dataset):
    """Load preprocessed CHB-MIT windows with optional temporal augmentation."""

    def __init__(self, data_dir, mode="train", augmentation_dir=None):
        super(CustomDataset, self).__init__()
        # Collect the original windows from the requested dataset partition
        self.files = [
            os.path.join(data_dir, mode, file)
            for file in os.listdir(os.path.join(data_dir, mode))
        ]
        # Additional seizure windows are permitted only in the training partition
        if augmentation_dir is not None:
            if mode != "train":
                raise ValueError("Augmentation is only permitted for training.")
            if not os.path.isdir(augmentation_dir):
                raise FileNotFoundError(augmentation_dir)
            # Collect the additional preprocessed windows in a consistent order
            augmented_files = [
                os.path.join(augmentation_dir, file)
                for file in sorted(os.listdir(augmentation_dir))
                if file.endswith(".pkl")
                and os.path.isfile(os.path.join(augmentation_dir, file))
            ]
            if not augmented_files:
                raise ValueError("No augmented training files found.")
            print("Original training windows:", len(self.files))
            print("Additional augmented windows:", len(augmented_files))
            # Extend the original training dataset rather than replacing its windows
            self.files.extend(augmented_files)
            print("Total training windows:", len(self.files))

    def __len__(self):
        return len((self.files))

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
    """Construct data loaders for the temporal augmentation experiment."""

    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self):
        # Combine the original training windows with additional seizure windows
        train_set = CustomDataset(
            self.datasets_dir,
            mode="train",
            augmentation_dir=self.params.augmentation_dir,
        )

        # Retain the same validation and test partitions as the adapted baseline
        val_set = CustomDataset(self.datasets_dir, mode="val")
        test_set = CustomDataset(self.datasets_dir, mode="test")
        # Default partition sizes for Run 03, including 1895 augmented windows
        # Allow alternative sizes for other datasets and functional testing
        expected_sizes = getattr(self.params, "expected_sizes", (317401, 21094, 17224))

        # Verify partition sizes when an expected configuration is specified
        actual_sizes = (len(train_set), len(val_set), len(test_set))
        if expected_sizes is not None and actual_sizes != expected_sizes:
            raise RuntimeError(
                f"Unexpected dataset sizes: {actual_sizes}. Expected: {expected_sizes}."
            )

        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))

        # Shared loading options for efficient GPU data transfer
        # and persistent data loading workers
        loader_options = {
            "batch_size": self.params.batch_size,
            "num_workers": self.params.num_workers,
            "pin_memory": True,
            "persistent_workers": self.params.num_workers > 0,
        }

        # Use standard random shuffling without weighted oversampling.
        # Validation and test loaders retain their original distributions.
        data_loader = {
            "train": DataLoader(
                train_set, collate_fn=train_set.collate, shuffle=True, **loader_options
            ),
            "val": DataLoader(
                val_set, collate_fn=val_set.collate, shuffle=False, **loader_options
            ),
            "test": DataLoader(
                test_set, collate_fn=test_set.collate, shuffle=False, **loader_options
            ),
        }

        return data_loader
