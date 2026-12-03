import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("skimage") is None,
    reason="features·ml extra 미설치",
)


def _arched_profile(arch: float, tilt: float):
    xc = np.linspace(0.0, 0.7, 20)
    t = xc / 0.7
    top = 0.40 + tilt * t + arch * 4 * t * (1 - t)
    bottom = top - 0.12 + 0.06 * t  # 꼬리로 갈수록 가늘어짐
    return xc, top, bottom


def test_profile_shape_arch_and_angle():
    from aesthetic_intel.features.seg_shape import profile_shape

    flat = profile_shape(*_arched_profile(arch=0.0, tilt=0.0))
    arched = profile_shape(*_arched_profile(arch=0.08, tilt=0.0))
    assert flat["arch_height"] == pytest.approx(0.0, abs=1e-9)
    assert arched["arch_height"] == pytest.approx(0.08, abs=0.005)
    assert arched["peak_pos"] == pytest.approx(0.5, abs=0.06)
    assert arched["curvature"] > flat["curvature"]
    assert arched["taper"] < 1  # 꼬리가 더 가늘다
    assert arched["center_arch"] > flat["center_arch"]
    assert arched["center_curvature"] > flat["center_curvature"]

    rising = profile_shape(*_arched_profile(arch=0.0, tilt=0.1))
    assert rising["angle"] > 0  # 꼬리가 올라가면 양수


def test_contour_asym_zero_for_identical_profiles():
    from aesthetic_intel.features.seg_shape import contour_asym

    prof = _arched_profile(arch=0.05, tilt=0.0)
    assert contour_asym(prof, prof) == pytest.approx(0.0)
    shifted = (prof[0], prof[1] + 0.02, prof[2] + 0.02)
    assert contour_asym(prof, shifted) == pytest.approx(0.02)
