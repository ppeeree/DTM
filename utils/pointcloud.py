"""Datasets and augmentations for local point-cloud experiments.

Expected files are ``.npy``/``.npz``.  An array has shape [N,3] or [N,C], and
``.npz`` may contain ``points`` and optional ``labels`` (per-cloud) or
``seg_labels`` (per-point).  Folder names are used as classes when labels are
not stored in a file.
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def normalize_points(points):
    points = points[:, :3].astype(np.float32)
    points = points - points.mean(0, keepdims=True)
    return points / max(np.linalg.norm(points, axis=1).max(), 1e-6)


def sample_points(points, num_points):
    replace = len(points) < num_points
    return points[np.random.choice(len(points), num_points, replace=replace)]


def augment(points):
    angle = np.random.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    return points @ rotation.T * np.random.uniform(.8, 1.2) + np.random.normal(0, .01, points.shape).astype(np.float32)


class PointCloudDataset(Dataset):
    def __init__(self, root, num_points=1024, train=True, task='classification', augment_data=True, class_to_idx=None):
        self.files = sorted(list(Path(root).rglob('*.npy')) + list(Path(root).rglob('*.npz')))
        if not self.files:
            raise FileNotFoundError(f'No .npy or .npz point clouds found under {root}')
        self.num_points, self.train, self.task, self.augment_data = num_points, train, task, augment_data
        names = sorted({p.parent.name for p in self.files})
        self.class_to_idx = class_to_idx or {name: i for i, name in enumerate(names)}
        missing = set(names) - set(self.class_to_idx)
        if missing and task == 'classification':
            raise ValueError(f'Classes in {root} absent from the training mapping: {sorted(missing)}')

    def __len__(self): return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        data = np.load(path, allow_pickle=False)
        if isinstance(data, np.lib.npyio.NpzFile):
            points = data['points']
            label = data['seg_labels'] if self.task == 'segmentation' and 'seg_labels' in data else data.get('labels', self.class_to_idx[path.parent.name])
        else:
            points, label = data, self.class_to_idx[path.parent.name]
        choice = np.random.choice(len(points), self.num_points, replace=len(points) < self.num_points)
        points = normalize_points(points)[choice]
        if self.train and self.augment_data: points = augment(points)
        label = np.asarray(label)
        if label.ndim: label = label[choice] if self.task == 'segmentation' else label.reshape(-1)[0]
        return torch.from_numpy(points), torch.as_tensor(label, dtype=torch.long)


def random_region_mask(batch_size, num_groups, ratio, device):
    count = max(1, int(num_groups * ratio))
    scores = torch.rand(batch_size, num_groups, device=device)
    return scores.argsort(1).argsort(1) < count
