"""Compatibility module for the point-cloud DTM backbone."""
from .modeling_point_dtm import PointDTM


def dtm_small_point(pretrained=False, **kwargs):
    return PointDTM(embed_dim=256, depth=6, heads=8, **kwargs)


def dtm_base_point(pretrained=False, **kwargs):
    return PointDTM(embed_dim=384, depth=10, heads=8, **kwargs)
