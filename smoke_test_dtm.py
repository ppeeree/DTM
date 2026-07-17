"""CPU smoke test: pre-training loss, classification, segmentation, and backward pass."""
import torch
from torch.utils.data import DataLoader, TensorDataset
from models.modeling_point_dtm import PointDTM, PointDTMClassifier, PointDTMSemanticSegmenter
from utils.pointcloud import random_region_mask
from engines.engine_for_dtm import train_one_epoch as pretrain_epoch
from engines.engine_for_finetuning import train_one_epoch as finetune_epoch

torch.manual_seed(0)
points = torch.randn(2, 128, 3)
common = dict(num_groups=16, group_size=8, embed_dim=64, depth=2, heads=4)
pretrain = PointDTM(**common); mask = random_region_mask(2, 16, .6, points.device)
loss = pretrain.masked_loss(points, mask); loss.backward()
assert all(parameter.grad is None for parameter in pretrain.teacher_encoder.parameters())
loader = DataLoader(TensorDataset(points, torch.tensor([0, 1])), batch_size=2)
pretrain_stats = pretrain_epoch(pretrain, loader, torch.optim.AdamW(pretrain.parameters(), 1e-3), 'cpu', .6,
                                teacher_momentum=0.0)
assert all(torch.equal(s, t) for s, t in zip(pretrain.encoder.parameters(), pretrain.teacher_encoder.parameters()))
assert all(torch.equal(s, t) for s, t in zip(pretrain.predictor.parameters(), pretrain.teacher_projector.parameters()))
classifier = PointDTMClassifier(num_classes=5, **common)
classification = classifier(points)
finetune_stats = finetune_epoch(classifier, loader, torch.optim.AdamW(classifier.parameters(), 1e-3), 'cpu')
segmentation = PointDTMSemanticSegmenter(num_classes=7, **common)(points)
assert classification.shape == (2, 5) and segmentation.shape == (2, 128, 7)
print(f'OK | pretrain_loss={pretrain_stats["loss"]:.5f} | cls_acc={finetune_stats["accuracy"]:.1%} | cls={tuple(classification.shape)} | seg={tuple(segmentation.shape)}')
