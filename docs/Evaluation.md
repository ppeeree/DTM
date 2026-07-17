# Point-DTM evaluation

Fine-tune a pre-trained encoder for classification:

```
python run_class_finetuning.py --num_classes 40 --finetune outputs/pretrain/last.pth
```

For point-wise semantic segmentation, input `.npz` files must contain `points` and `seg_labels`:

```
python run_class_finetuning.py --task segmentation --num_classes 13
```
