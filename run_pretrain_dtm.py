"""Point-cloud masked pre-training with Dynamic Token Morphing."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from models.modeling_point_dtm import PointDTM
from utils.datasets import build_pretraining_dataset
from engines.engine_for_dtm import train_one_epoch

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_DATA = PROJECT_ROOT / 'dataset' / 'train'


def args_parser():
    p = argparse.ArgumentParser('Point-DTM pre-training')
    p.add_argument('--data_path', default=str(DEFAULT_TRAIN_DATA),
                   help='Training point-cloud folder (default: <project>/dataset/train)')
    p.add_argument('--output_dir', default='outputs/pretrain')
    p.add_argument('--num_points', type=int, default=1024)
    p.add_argument('--num_groups', type=int, default=64)
    p.add_argument('--group_size', type=int, default=32)
    p.add_argument('--embed_dim', type=int, default=256)
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--mask_ratio', type=float, default=.6)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=.05)
    p.add_argument('--teacher_momentum', type=float, default=.996,
                   help='EMA momentum for the stop-gradient target teacher')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def main(args):
    device = torch.device(args.device)
    dataset = build_pretraining_dataset(args)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=False)
    model = PointDTM(args.num_groups, args.group_size, args.embed_dim, args.depth, args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(model, loader, optimizer, device, args.mask_ratio, 1.0, args.teacher_momentum)
        print(f'Epoch {epoch:03d}: loss={stats["loss"]:.5f}')
        torch.save({'epoch': epoch, 'model': model.state_dict(), 'args': vars(args)}, Path(args.output_dir) / 'last.pth')


if __name__ == '__main__': main(args_parser().parse_args())
