"""눈썹·피부 색채 특성 (CIELAB, CIEDE2000).

- 눈썹 영역: 위·아래 윤곽 랜드마크로 만든 다각형. 숱이 적은 눈썹은 피부가 섞이므로
  중앙값과 함께 어두운 쪽 25% 분위수(털 색에 가까운 값)를 기록한다.
- 피부 기준: 양쪽 볼(랜드마크 50, 280) 중심의 원. 이마는 앞머리에 가려질 수 있어 쓰지 않는다.
- 한계: 볼과 눈썹 부위의 조명 차이가 대비 값에 섞인다.
"""

from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.draw import disk, polygon

from .geometry import BROW, face_frame
from .landmarks import FaceLandmarks

CHEEK = {"R": 50, "L": 280}
CHEEK_RADIUS_IOD = 0.12


def brow_mask(lm: FaceLandmarks, side: str) -> np.ndarray:
    pts = np.vstack([lm.xy[BROW[side]["upper"]], lm.xy[BROW[side]["lower"]][::-1]])
    mask = np.zeros((lm.height, lm.width), dtype=bool)
    rr, cc = polygon(pts[:, 1], pts[:, 0], shape=mask.shape)
    mask[rr, cc] = True
    return mask


def cheek_mask(lm: FaceLandmarks, side: str) -> np.ndarray:
    radius = CHEEK_RADIUS_IOD * face_frame(lm.xy)[3]
    cx, cy = lm.xy[CHEEK[side]]
    mask = np.zeros((lm.height, lm.width), dtype=bool)
    rr, cc = disk((cy, cx), radius, shape=mask.shape)
    mask[rr, cc] = True
    return mask


def color_features(rgb: np.ndarray, lm: FaceLandmarks) -> dict:
    lab = rgb2lab(rgb)
    brow_med, brow_p25, skin_med = {}, {}, {}
    for s in ("L", "R"):
        px = lab[brow_mask(lm, s)]
        brow_med[s] = np.median(px, axis=0)
        brow_p25[s] = np.percentile(px[:, 0], 25)
        skin_med[s] = np.median(lab[cheek_mask(lm, s)], axis=0)

    brow = (brow_med["L"] + brow_med["R"]) / 2
    skin = (skin_med["L"] + skin_med["R"]) / 2
    return {
        "brow_lightness": float(brow[0]),
        "brow_lightness_p25": float((brow_p25["L"] + brow_p25["R"]) / 2),
        "brow_a": float(brow[1]),
        "brow_b": float(brow[2]),
        "skin_lightness": float(skin[0]),
        "skin_a": float(skin[1]),
        "skin_b": float(skin[2]),
        "brow_skin_contrast": float(skin[0] - brow[0]),
        "brow_skin_de": float(deltaE_ciede2000(brow, skin)),
        "brow_color_asym_de": float(deltaE_ciede2000(brow_med["L"], brow_med["R"])),
    }
