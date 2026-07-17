"""Point-cloud dataset builders (replaces the previous image datasets)."""
from .pointcloud import PointCloudDataset


def build_pretraining_dataset(args):
    return PointCloudDataset(args.data_path, args.num_points, train=True, augment_data=True)


def build_dataset(is_train, args, class_to_idx=None):
    root = args.data_path if is_train or not args.eval_data_path else args.eval_data_path
    dataset = PointCloudDataset(root, args.num_points, train=is_train, task=args.task,
                                augment_data=is_train, class_to_idx=class_to_idx)
    return dataset, args.num_classes
