import numpy as np
import torch
from torch.utils.data import Dataset


class PlanarTransform:
    """Adapt a CMB-ML [C, Npix] transform to [C, H, W]."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return self.transform(x.flatten(1)).reshape_as(x)

    def inverse(self, x):
        return self.transform.inverse(x.flatten(1)).reshape_as(x)


def _read_map(handler, path):
    data = np.asarray(handler.read(path))
    if data.ndim != 2 or data.shape[0] % 4 or data.shape[1] != 3 * (data.shape[0] // 4):
        raise ValueError(f"Expected a [4*nside, 3*nside] map at {path}, got {data.shape}.")
    return torch.from_numpy(data)


class TestCMBMapDataset(Dataset):
    def __init__(self, n_sims, freqs, map_fields, feature_path_template,
                 feature_handler, feature_transform=None):
        if map_fields != "I":
            raise ValueError("Common map preprocessing supports temperature (I) only.")
        self.n_sims = n_sims
        self.freqs = tuple(freqs)
        self.feature_path_template = feature_path_template
        self.feature_handler = feature_handler
        self.feature_transform = feature_transform

    def __len__(self):
        return self.n_sims

    def __getitem__(self, sim_idx):
        features = torch.stack([
            _read_map(self.feature_handler, self.feature_path_template.format(
                sim_idx=sim_idx, freq=freq))
            for freq in self.freqs
        ])
        if self.feature_transform is not None:
            features = self.feature_transform(features)
        return features, sim_idx


class TrainCMBMapDataset(TestCMBMapDataset):
    def __init__(self, n_sims, freqs, map_fields, label_path_template,
                 label_handler, feature_path_template, feature_handler,
                 feature_transform=None, target_transform=None):
        super().__init__(n_sims, freqs, map_fields, feature_path_template,
                         feature_handler, feature_transform)
        self.label_path_template = label_path_template
        self.label_handler = label_handler
        self.target_transform = target_transform

    def __getitem__(self, sim_idx):
        features, _ = super().__getitem__(sim_idx)
        target = _read_map(self.label_handler, self.label_path_template.format(
            sim_idx=sim_idx)).unsqueeze(0)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return features, target
