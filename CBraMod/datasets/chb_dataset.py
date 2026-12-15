import os
import pickle

import numpy as np
from scipy import signal
from torch.utils.data import DataLoader, Dataset

from utils.util import to_tensor


class CustomDataset(Dataset):
    """Load preprocessed CHB-MIT windows for the adapted baseline experiment."""

    def __init__(self, data_dir, mode="train"):
        super(CustomDataset, self).__init__()
        # Collect the preprocessed windows from the requested dataset partition
        self.files = [
            os.path.join(data_dir, mode, file)
            for file in os.listdir(os.path.join(data_dir, mode))
        ]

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
        # Retain the amplitude scaling used in the original CBraMod implementation
        return data / 100, label

    def collate(self, batch):
        """Combine individual EEG windows and labels into batch tensors."""
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label)


class LoadDataset(object):
    """Construct data loaders for the predefined dataset partitions."""

    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self):
        train_set = CustomDataset(self.datasets_dir, mode="train")
        val_set = CustomDataset(self.datasets_dir, mode="val")
        test_set = CustomDataset(self.datasets_dir, mode="test")

        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))

        # Use shared loading options to improve GPU data transfer and
        # avoid restarting worker processes after every epoch
        loader_options = {
            "batch_size": self.params.batch_size,
            "num_workers": self.params.num_workers,
            "pin_memory": True,
            "persistent_workers": self.params.num_workers > 0,
        }

        # Standard random shuffling for training without oversampling or
        # augmentation, while preserving the validation and test partitions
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
