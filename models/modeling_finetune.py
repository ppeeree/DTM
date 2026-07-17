"""Point-cloud downstream models."""
from .modeling_point_dtm import PointDTMClassifier, PointDTMSemanticSegmenter


def point_dtm_classifier(num_classes=40, **kwargs):
    return PointDTMClassifier(num_classes=num_classes, **kwargs)


def point_dtm_segmenter(num_classes, **kwargs):
    return PointDTMSemanticSegmenter(num_classes=num_classes, **kwargs)
