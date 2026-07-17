"""Point-region masking compatibility helper."""
from .pointcloud import random_region_mask


class PointMaskingGenerator:
    def __init__(self, num_groups, mask_ratio):
        self.num_groups, self.mask_ratio = num_groups, mask_ratio

    def __call__(self, batch_size, device):
        return random_region_mask(batch_size, self.num_groups, self.mask_ratio, device)
