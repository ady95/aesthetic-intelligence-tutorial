import importlib.util

import pytest

from aesthetic_intel.config import SYNTHETIC_DIR

pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec("mediapipe") is None, reason="features extra 미설치"),
    pytest.mark.skipif(not (SYNTHETIC_DIR / "F01.png").exists(), reason="합성 인물 데이터 미준비"),
]


def test_geometry_and_color_features_are_documented():
    from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
    from aesthetic_intel.features.dictionary import describe

    with LandmarkDetector() as detector:
        feats, lm, _ = extract(load_rgb(SYNTHETIC_DIR / "F01.png"), detector)
    assert feats["detected"] and feats["qc_side_ok"]
    assert lm.xy.shape == (478, 2)
    for key in feats:
        if key not in ("detected", "qc_side_ok"):
            describe(key)  # 사전에 없는 특성이면 KeyError
    assert 0.5 < feats["brow_length"] < 1.0  # IOD 단위


def test_flipped_image_swaps_sides():
    import numpy as np

    from aesthetic_intel.features import LandmarkDetector, extract, load_rgb

    rgb = load_rgb(SYNTHETIC_DIR / "F01.png")
    with LandmarkDetector() as detector:
        a, _, _ = extract(rgb, detector)
        b, _, _ = extract(np.ascontiguousarray(rgb[:, ::-1]), detector)
    assert a["brow_length_L"] == pytest.approx(b["brow_length_R"], abs=0.03)
