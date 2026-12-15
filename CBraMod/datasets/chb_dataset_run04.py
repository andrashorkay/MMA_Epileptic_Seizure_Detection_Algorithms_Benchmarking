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
    """Load CHB-MIT windows generated using the original preprocessing pipeline."""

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
        # Resample the EEG window to 2000 samples per channel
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
    """Construct data loaders for the original CBraMod reproduction experiment."""

    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self):
        # Use the original CBraMod partitions and preprocessed windows.
        # Additional seizure windows are already included during preprocessing.
        train_set = CustomDataset(self.datasets_dir, mode="train")
        val_set = CustomDataset(self.datasets_dir, mode="val")
        test_set = CustomDataset(self.datasets_dir, mode="test")
        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))
        # Retain the original data loading configuration for reproduction,
        # without weighted sampling, pinned memory or persistent workers
        data_loader = {
            "train": DataLoader(
                train_set,
                batch_size=self.params.batch_size,
                collate_fn=train_set.collate,
                shuffle=True,
                num_workers=self.params.num_workers,
            ),
            "val": DataLoader(
                val_set,
                batch_size=self.params.batch_size,
                collate_fn=val_set.collate,
                shuffle=False,
                num_workers=self.params.num_workers,
            ),
            "test": DataLoader(
                test_set,
                batch_size=self.params.batch_size,
                collate_fn=test_set.collate,
                shuffle=False,
                num_workers=self.params.num_workers,
            ),
        }
        return data_loader
