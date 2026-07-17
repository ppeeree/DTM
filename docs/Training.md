# Point-DTM training

Pre-train on `dataset/train`, containing `.npy` or `.npz` point clouds:

```
python run_pretrain_dtm.py --num_points 1024 --num_groups 64 --group_size 32
```

The default masks 60% of FPS/kNN local regions. The unmasked target branch is an EMA teacher (`--teacher_momentum 0.996`), updated after every optimizer step; it receives no gradients. Lower `--num_groups`, `--group_size`, `--embed_dim` and `--depth` for CPU or small-memory experiments.
