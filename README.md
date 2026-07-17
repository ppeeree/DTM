# Point-DTM: Dynamic Token Morphing for Point Clouds

This repository is a point-cloud reimplementation of DTM. It replaces image patches, CLIP targets and 2-D block masking with local 3-D geometric groups, point-region masking and neighbourhood-aware token morphing.

## Method

1. FPS selects group centres and kNN builds local point patches.
2. A local PointNet encoder creates geometric tokens; complete regions are masked.
3. The target branch dynamically aggregates each token's spatial neighbours using feature-similarity weights.
4. A momentum (EMA) teacher encodes the unmasked cloud and its projected tokens are morphed; the student predicts these targets only at masked groups. Student and teacher share the exact same FPS centres, so token supervision is geometrically aligned.

The original image DTM uses pre-trained visual targets. In this point-cloud adaptation, the target source is an EMA point encoder/projector rather than CLIP/VQKD; it is therefore a point-cloud DTM formulation, not a claim of bitwise reproduction of the image setup.

`PointDTMClassifier` provides shape-level classification. `PointDTMSemanticSegmenter` uses inverse-distance interpolation from group tokens to points for semantic segmentation.

## Data layout

Use `.npy` point arrays shaped `[N, 3]` (or `[N, C]`), arranged by class for classification:

```
dataset/train/chair/0001.npy
dataset/train/table/0002.npy
dataset/val/chair/0101.npy
```

For segmentation, use `.npz` with `points` `[N,3]` and `seg_labels` `[N]`. Classification `.npz` may instead include scalar `labels`.

## Run

```
pip install -r requirements-pointcloud.txt
python smoke_test_dtm.py
python run_pretrain_dtm.py --epochs 100
python run_class_finetuning.py --num_classes 40 --finetune outputs/pretrain/last.pth
python run_class_finetuning.py --task segmentation --num_classes 13
```

The scripts resolve these defaults from the project directory, so they work even when launched from another working directory. Pass `--data_path` and `--eval_data_path` only when selecting a different dataset subfolder.

The implementation uses standard PyTorch operations only. The included FPS/kNN is portable and ideal for local testing; for very large-scale training, replace it with CUDA point operations after validating the method.
