"""픽셀 단위 눈썹 분할과 분할 기반 특성.

MediaPipe 눈썹 랜드마크는 학습된 평균 형태를 따라가므로 실제 털 경계·두께를 반영하지 못한다
(03-1 실험: 의도상 두꺼운/가는 눈썹 집단의 랜드마크 두께 차이 없음).
그래서 두께·면적·색과 가림 여부는 얼굴 파싱 모델(SegFormer, CelebAMask-HQ 19클래스)로 잰다.

- 좌우는 모델의 l_brow/r_brow 클래스가 아니라 얼굴 중심선 기준으로 나눈다 (클래스 좌우가 섞이는 사례 확인).
- 눈썹 상태(seg_status)를 세 가지로 나눈다.
  clear    : 면적 기준 이상, 랜드마크 다각형 안 머리카락 비율 < 0.2 → 형태·색 특성 모두 계산
  partial  : 면적 기준 이상이지만 머리카락 비율 ≥ 0.2 (앞머리에 일부 가림) → 색 특성만 계산
  occluded : 면적 기준 미만 → 특성 없음(NaN)
  가려진 쪽의 랜드마크 눈썹 특성은 모델이 추정한 위치이므로 분석에서 제외한다.
- 파싱 모델의 학습 데이터(CelebAMask-HQ)는 비상업 연구용이다. 서비스 적용 시 대체 모델이 필요하다.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.measure import label as cc_label
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from .color import brow_mask as landmark_brow_mask
from .color import cheek_mask
from .geometry import face_frame, to_face
from .landmarks import FaceLandmarks

PARSER_ID = "jonathandinu/face-parsing"
PARSER_REVISION = "a99b26503a09c8cc0de4aad7057d39ac9224979e"
BROW_CLASSES = (6, 7)  # l_brow, r_brow
HAIR_CLASS = 13
MIN_AREA_IOD2 = 0.01  # 이보다 작으면 가려졌거나 보이지 않는 눈썹으로 본다
MAX_HAIR_FRAC = 0.2  # 랜드마크 다각형 안 머리카락 비율이 이 이상이면 부분 가림
SHAPE_KEYS = ("seg_area", "seg_length", "seg_thickness", "seg_thickness_head", "seg_thickness_tail")
N_BINS = 20


class FaceParser:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(PARSER_ID, revision=PARSER_REVISION)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            PARSER_ID, revision=PARSER_REVISION
        ).to(self.device).eval()

    @torch.no_grad()
    def parse(self, rgb: np.ndarray, lm: FaceLandmarks) -> np.ndarray:
        """원본 크기의 클래스 맵. 얼굴 영역(랜드마크 외곽 1.3배 정사각형)을 잘라 해상도를 확보한다."""
        h, w = rgb.shape[:2]
        (x0, y0), (x1, y1) = lm.xy.min(0), lm.xy.max(0)
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.3 / 2
        bx0, by0 = int(max(cx - half, 0)), int(max(cy - half, 0))
        bx1, by1 = int(min(cx + half, w)), int(min(cy + half, h))
        crop = rgb[by0:by1, bx0:bx1]
        inputs = self.processor(images=Image.fromarray(crop), return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        logits = torch.nn.functional.interpolate(logits, size=crop.shape[:2], mode="bilinear")
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[by0:by1, bx0:bx1] = logits.argmax(1)[0].cpu().numpy()
        return labels


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab = cc_label(mask)
    if lab.max() == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def brow_masks(labels: np.ndarray, lm: FaceLandmarks) -> dict[str, np.ndarray]:
    """중심선 기준 좌우 눈썹 마스크 (각각 가장 큰 연결 영역)."""
    brow = np.isin(labels, BROW_CLASSES)
    ys, xs = np.nonzero(brow)
    out = {s: np.zeros_like(brow) for s in ("L", "R")}
    if len(xs):
        fx = to_face(lm.xy, np.column_stack([xs, ys]).astype(float))[:, 0]
        out["L"][ys[fx > 0], xs[fx > 0]] = True
        out["R"][ys[fx <= 0], xs[fx <= 0]] = True
    return {s: _largest_component(m) for s, m in out.items()}


def _side_shape(mask: np.ndarray, lm: FaceLandmarks, side: str) -> dict:
    ys, xs = np.nonzero(mask)
    f = to_face(lm.xy, np.column_stack([xs, ys]).astype(float))
    if side == "R":
        f[:, 0] *= -1  # 바깥쪽이 +x
    x, y = f[:, 0], f[:, 1]
    edges = np.linspace(x.min(), x.max(), N_BINS + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, N_BINS - 1)
    thick = np.array([np.ptp(y[idx == b]) if np.any(idx == b) else np.nan for b in range(N_BINS)])
    k = N_BINS // 5
    # 안쪽(머리) = x가 작은 쪽
    return {
        "seg_length": float(np.ptp(x)),
        "seg_thickness": float(np.nanmedian(thick[k:-k])),
        "seg_thickness_head": float(np.nanmedian(thick[:k])),
        "seg_thickness_tail": float(np.nanmedian(thick[-k:])),
    }


def seg_features(rgb: np.ndarray, lm: FaceLandmarks, labels: np.ndarray) -> dict:
    iod = face_frame(lm.xy)[3]
    lab = rgb2lab(rgb)
    skin = np.median(np.vstack([lab[cheek_mask(lm, s)] for s in ("L", "R")]), axis=0)
    masks = brow_masks(labels, lm)

    per_side: dict[str, dict] = {}
    out: dict = {}
    for s in ("L", "R"):
        m = masks[s]
        area = m.sum() / iod**2
        lm_poly = landmark_brow_mask(lm, s)
        hair_frac = float((labels[lm_poly] == HAIR_CLASS).mean())
        union = (m | lm_poly).sum()
        visible = bool(area >= MIN_AREA_IOD2)
        status = "occluded" if not visible else "partial" if hair_frac >= MAX_HAIR_FRAC else "clear"
        out[f"seg_status_{s}"] = status
        out[f"seg_visible_{s}"] = visible
        out[f"seg_hair_in_landmark_{s}"] = hair_frac
        out[f"seg_landmark_iou_{s}"] = float((m & lm_poly).sum() / union) if union else 0.0
        if not visible:
            continue
        px = lab[m]
        med = np.median(px, axis=0)
        shape = {"seg_area": float(area), **_side_shape(m, lm, s)}
        if status == "partial":
            shape = {k: np.nan for k in shape}
        per_side[s] = {
            **shape,
            "seg_lightness": float(med[0]),
            "seg_lightness_p25": float(np.percentile(px[:, 0], 25)),
            "seg_skin_contrast": float(skin[0] - med[0]),
            "seg_skin_de": float(deltaE_ciede2000(med, skin)),
            "_lab": med,
        }

    keys = [k for k in next(iter(per_side.values()), {}) if not k.startswith("_")] or [
        "seg_area", "seg_length", "seg_thickness", "seg_thickness_head", "seg_thickness_tail",
        "seg_lightness", "seg_lightness_p25", "seg_skin_contrast", "seg_skin_de",
    ]
    for k in keys:
        vals = {s: per_side[s][k] for s in per_side}
        for s in ("L", "R"):
            out[f"{k}_{s}"] = vals.get(s, np.nan)
        finite = [v for v in vals.values() if np.isfinite(v)]
        out[k] = float(np.mean(finite)) if finite else np.nan
    out["seg_color_asym_de"] = (
        float(deltaE_ciede2000(per_side["L"]["_lab"], per_side["R"]["_lab"]))
        if len(per_side) == 2 else np.nan
    )
    out["seg_visible_sides"] = len(per_side)
    out["seg_clear_sides"] = sum(out[f"seg_status_{s}"] == "clear" for s in ("L", "R"))
    return out
