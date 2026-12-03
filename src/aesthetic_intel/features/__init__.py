"""미적 특성 추출 (03장)."""

from __future__ import annotations

import numpy as np

from .color import color_features
from .geometry import geometry_features
from .landmarks import FaceLandmarks, LandmarkDetector, load_rgb

__all__ = ["FaceLandmarks", "LandmarkDetector", "extract", "load_rgb"]


def extract(
    rgb: np.ndarray, detector: LandmarkDetector, parser=None
) -> tuple[dict, FaceLandmarks | None, np.ndarray | None]:
    """이미지 1장의 특성. parser(brow_seg.FaceParser)를 주면 분할 기반 특성도 계산한다.

    반환: (특성 dict, 랜드마크, 파싱 클래스 맵). 얼굴을 찾지 못하면 ({"detected": False}, None, None).
    """
    lm = detector.detect(rgb)
    if lm is None:
        return {"detected": False}, None, None
    feats = {"detected": True, **geometry_features(lm), **color_features(rgb, lm)}
    labels = None
    if parser is not None:
        from .brow_seg import seg_features

        labels = parser.parse(rgb, lm)
        feats.update(seg_features(rgb, lm, labels))
    return feats, lm, labels
