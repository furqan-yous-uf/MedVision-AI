
import h5py
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset


class MRISegmentationDataset(Dataset):
    def __init__(self, csv_file, data_dir):
        self.data = pd.read_csv(csv_file)
        self.data_dir = Path(data_dir)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        file_path = self.data_dir / row["h5_filename"]

        with h5py.File(file_path, "r") as file:
            image = file["image"][:]
            mask = file["mask"][:]

        image = np.transpose(image, (2, 0, 1)).copy()

        # Convert the three binary mask channels into class IDs.
        label_map = np.zeros(mask.shape[:2], dtype=np.uint8)
        for channel in range(3):
            label_map[mask[:, :, channel] == 1] = channel + 1

        image = torch.from_numpy(image.astype(np.float32))
        label_map = torch.from_numpy(label_map.astype(np.int64))

        return image, label_map
