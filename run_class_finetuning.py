"""Point-cloud classification or semantic-segmentation fine-tuning."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from models.modeling_point_dtm import PointDTMClassifier, PointDTMSemanticSegmenter
from utils.datasets import build_dataset
from engines.engine_for_finetuning import train_one_epoch, evaluate

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_DATA = PROJECT_ROOT / 'dataset' / 'train'
DEFAULT_VAL_DATA = PROJECT_ROOT / 'dataset' / 'val'


def args_parser():
    p = argparse.ArgumentParser('Point-DTM downstream fine-tuning')
    p.add_argument('--data_path', default=str(DEFAULT_TRAIN_DATA),
                   help='Training folder (default: <project>/dataset/train)')
    p.add_argument('--eval_data_path', default=str(DEFAULT_VAL_DATA),
                   help='Validation folder (default: <project>/dataset/val)')
    p.add_argument('--task', choices=['classification', 'segmentation'], default='classification')
    p.add_argument('--num_classes', type=int, required=True); p.add_argument('--finetune', default='')
    p.add_argument('--output_dir', default='outputs/finetune'); p.add_argument('--num_points', type=int, default=1024)
    p.add_argument('--num_groups', type=int, default=64); p.add_argument('--group_size', type=int, default=32)
    p.add_argument('--embed_dim', type=int, default=256); p.add_argument('--depth', type=int, default=6); p.add_argument('--heads', type=int, default=8)
    p.add_argument('--batch_size', type=int, default=16); p.add_argument('--epochs', type=int, default=100); p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--workers', type=int, default=0); p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def main(args):
    device = torch.device(args.device); common = dict(num_groups=args.num_groups, group_size=args.group_size, embed_dim=args.embed_dim, depth=args.depth, heads=args.heads)
    model = PointDTMClassifier(args.num_classes, **common) if args.task == 'classification' else PointDTMSemanticSegmenter(args.num_classes, **common)
    if args.finetune:
        state = torch.load(args.finetune, map_location='cpu')['model']
        compatible = {k.replace('encoder.', ''): v for k, v in state.items() if k.startswith('encoder.')}
        model.encoder.load_state_dict(compatible, strict=False)
    model.to(device); train_set, _ = build_dataset(True, args)
    val_set, _ = build_dataset(False, args, class_to_idx=train_set.class_to_idx)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=args.workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.05); best = -1
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train = train_one_epoch(model, train_loader, optimizer, device, args.task, 1.0); val = evaluate(model, val_loader, device, args.task)
        print(f'Epoch {epoch:03d}: train={train["accuracy"]:.3%}, val={val["accuracy"]:.3%}')
        if val['accuracy'] > best:
            best = val['accuracy']; torch.save({'epoch': epoch, 'model': model.state_dict(), 'args': vars(args)}, Path(args.output_dir) / 'best.pth')


if __name__ == '__main__': main(args_parser().parse_args())
