"""Pre-training loop for point-cloud DTM."""
import torch
from utils.pointcloud import random_region_mask


def train_one_epoch(model, data_loader, optimizer, device, mask_ratio=.6, grad_clip=None, teacher_momentum=.996):
    model.train()
    total = 0.0
    for points, _ in data_loader:
        points = points.to(device, non_blocking=True).float()
        mask = random_region_mask(points.shape[0], model.num_groups, mask_ratio, device)
        loss = model.masked_loss(points, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None: torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        model.update_teacher(teacher_momentum)
        total += loss.item() * points.shape[0]
    return {'loss': total / len(data_loader.dataset)}
