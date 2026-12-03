"""분할 마스크 윤곽 기반 눈썹 형태·비대칭·기준선·색채 특성 (03-2).

03-1에서 랜드마크 기반 두께·비대칭은 실제 눈썹을 반영하지 못했다. 여기서는 형태를
분할 마스크의 위·아래 윤곽에서 다시 잰다.

윤곽 프로파일
- 마스크 픽셀을 얼굴 좌표(IOD 단위, 바깥쪽 +x, 위쪽 +y)로 옮기고, 가로를 N_PROFILE 구간으로 나눈다.
- 구간마다 y의 95 백분위를 위 윤곽, 5 백분위를 아래 윤곽으로 쓴다(삐져나온 털 몇 가닥의 영향을 줄인다).
- 형태 특성은 가림 없는(clear) 눈썹에서만, 색 특성은 clear·partial 눈썹에서 계산한다.

기준선(미용 현장에서 쓰는 눈썹 위치 기준, 정답이 아니라 비교 기준)
- 머리: 코 날개 바깥점에서 수직으로 올린 선
- 꼬리: 코 날개 바깥점과 눈 바깥 끝을 잇는 선의 연장
- 눈썹산: 홍채 중심과 눈 바깥 끝 사이의 상대 위치
"""

from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from .brow_seg import HAIR_CLASS, brow_masks
from .color import brow_mask as landmark_brow_mask
from .geometry import EYE, IRIS, face_frame, to_face
from .landmarks import FaceLandmarks

N_PROFILE = 20
EDGE_PCT = (5, 95)
ALA = {"R": 129, "L": 358}  # 코 날개 바깥점 (얼굴 좌표 평균으로 확인)
MIN_HAIR_AREA_IOD2 = 0.05

SHAPE_KEYS = ["angle", "arch_height", "peak_pos", "curvature", "height", "taper",
              "center_arch", "center_curvature",
              "head_rule", "tail_rule", "peak_rel", "length_eye_ratio"]
COLOR_KEYS = ["chroma", "hue", "fill"]
ASYM_KEYS = ["angle", "arch_height", "peak_pos", "curvature", "height", "taper"]


def _lateral(points: np.ndarray, side: str) -> np.ndarray:
    return points * np.array([-1.0, 1.0]) if side == "R" else points


def edge_profile(mask: np.ndarray, lm: FaceLandmarks, side: str, n: int = N_PROFILE):
    """(구간 중심 x, 위 윤곽 y, 아래 윤곽 y). 머리(안쪽) → 꼬리(바깥쪽) 순서."""
    ys, xs = np.nonzero(mask)
    f = _lateral(to_face(lm.xy, np.column_stack([xs, ys]).astype(float)), side)
    x, y = f[:, 0], f[:, 1]
    edges = np.linspace(x.min(), x.max(), n + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, n - 1)
    top = np.full(n, np.nan)
    bottom = np.full(n, np.nan)
    for b in range(n):
        yb = y[idx == b]
        if len(yb) >= 3:
            bottom[b], top[b] = np.percentile(yb, EDGE_PCT)
    xc = (edges[:-1] + edges[1:]) / 2
    ok = np.isfinite(top)
    return xc[ok], top[ok], bottom[ok]


def profile_shape(xc: np.ndarray, top: np.ndarray, bottom: np.ndarray) -> dict:
    center = (top + bottom) / 2
    thick = top - bottom
    k5 = max(1, len(xc) // 5)

    chord = np.array([xc[-1] - xc[0], top[-1] - top[0]])
    chord_len = float(np.linalg.norm(chord))
    normal = np.array([-chord[1], chord[0]]) / chord_len
    rel = np.column_stack([xc - xc[0], top - top[0]])
    dist = rel @ normal
    along = rel @ chord / chord_len
    k = int(np.argmax(dist))

    # 중심선 기준 아치·곡률: 위 윤곽 기준 값이 두께와 섞이는 문제(03-2)를 줄이기 위한 대안
    c_chord = np.array([xc[-1] - xc[0], center[-1] - center[0]])
    c_len = float(np.linalg.norm(c_chord))
    c_rel = np.column_stack([xc - xc[0], center - center[0]])
    c_dist = c_rel @ (np.array([-c_chord[1], c_chord[0]]) / c_len)
    c_along = c_rel @ c_chord / c_len
    return {
        "center_arch": float(c_dist.max()),
        "center_curvature": float(-2 * np.polyfit(c_along, c_dist, 2)[0]),
        "angle": float(np.degrees(np.arctan2(center[-1] - center[0], xc[-1] - xc[0]))),
        "arch_height": float(dist[k]),
        "peak_pos": float(along[k] / chord_len),
        "curvature": float(-2 * np.polyfit(along, dist, 2)[0]),
        "height": float(center.mean()),
        "taper": float(np.median(thick[-k5:]) / np.median(thick[:k5])),
        "_head": np.array([xc[0], center[0]]),
        "_tail": np.array([xc[-1], center[-1]]),
        "_peak_x": float(xc[k]),
    }


def rule_offsets(shape: dict, lm: FaceLandmarks, side: str) -> dict:
    f = _lateral(to_face(lm.xy), side)
    ala, lat, med, iris = f[ALA[side]], f[EYE[side]["lateral"]], f[EYE[side]["medial"]], f[IRIS[side]]
    head, tail = shape["_head"], shape["_tail"]
    t = (tail[1] - ala[1]) / (lat[1] - ala[1])
    x_line = ala[0] + t * (lat[0] - ala[0])
    return {
        "head_rule": float(head[0] - ala[0]),  # +: 머리가 기준선보다 바깥
        "tail_rule": float(tail[0] - x_line),  # +: 꼬리가 기준선보다 더 길게 나감
        "peak_rel": float((shape["_peak_x"] - iris[0]) / (lat[0] - iris[0])),  # 0 홍채 중심, 1 눈 끝
        "length_eye_ratio": float((tail[0] - head[0]) / np.linalg.norm(lat - med)),
    }


def contour_asym(prof_l, prof_r, n: int = N_PROFILE) -> float:
    """좌우 눈썹 위·아래 윤곽을 공통 x 구간에서 비교한 평균 절대 차 (IOD)."""
    lo = max(prof_l[0].min(), prof_r[0].min())
    hi = min(prof_l[0].max(), prof_r[0].max())
    if hi <= lo:
        return float("nan")
    grid = np.linspace(lo, hi, n)
    diffs = [np.abs(np.interp(grid, prof_l[0], prof_l[i]) - np.interp(grid, prof_r[0], prof_r[i]))
             for i in (1, 2)]  # 1 = 위 윤곽, 2 = 아래 윤곽
    return float(np.mean(diffs))


def shape_color_features(rgb: np.ndarray, lm: FaceLandmarks, labels: np.ndarray,
                         seg: dict) -> dict:
    """seg: brow_seg.seg_features() 결과 (seg_status_L/R, seg_thickness 등을 사용)."""
    masks = brow_masks(labels, lm)
    lab = rgb2lab(rgb)
    iod = face_frame(lm.xy)[3]
    out: dict = {}
    profiles, sides = {}, {}

    skin_l = seg["seg_lightness"] + seg["seg_skin_contrast"] if np.isfinite(
        seg.get("seg_lightness", np.nan)) else np.nan
    for s in ("L", "R"):
        status = seg[f"seg_status_{s}"]
        vals = {k: np.nan for k in SHAPE_KEYS + COLOR_KEYS}
        if status == "clear":
            prof = edge_profile(masks[s], lm, s)
            if len(prof[0]) >= 5:
                shape = profile_shape(*prof)
                vals.update({k: v for k, v in shape.items() if not k.startswith("_")})
                vals.update(rule_offsets(shape, lm, s))
                profiles[s] = prof
        if status in ("clear", "partial"):
            px = lab[masks[s]]
            med = np.median(px, axis=0)
            vals["chroma"] = float(np.hypot(med[1], med[2]))
            vals["hue"] = float(np.degrees(np.arctan2(med[2], med[1])))
            # 채움 정도: 피부와 가장 어두운 털(10 백분위)의 중간보다 어두운 픽셀 비율
            p10 = np.percentile(px[:, 0], 10)
            vals["fill"] = float(np.mean(px[:, 0] < skin_l - 0.5 * (skin_l - p10)))
        sides[s] = vals
        for k, v in vals.items():
            out[f"seg_{k}_{s}"] = v

    for k in SHAPE_KEYS + COLOR_KEYS:
        v = [sides[s][k] for s in ("L", "R") if np.isfinite(sides[s][k])]
        out[f"seg_{k}"] = float(np.mean(v)) if v else np.nan

    both = len(profiles) == 2
    for k in ASYM_KEYS:
        out[f"seg_{k}_asym"] = abs(sides["L"][k] - sides["R"][k]) if both else np.nan
    out["seg_thickness_asym"] = (abs(seg["seg_thickness_L"] - seg["seg_thickness_R"])
                                 if both else np.nan)
    out["seg_contour_asym"] = contour_asym(profiles["L"], profiles["R"]) if both else np.nan

    # 머리카락 색과의 관계 (눈썹 주변 다각형은 제외)
    hair = labels == HAIR_CLASS
    for s in ("L", "R"):
        hair &= ~landmark_brow_mask(lm, s)
    brow_px = [lab[masks[s]] for s in ("L", "R") if seg[f"seg_status_{s}"] != "occluded"]
    if hair.sum() / iod**2 >= MIN_HAIR_AREA_IOD2 and brow_px:
        hair_med = np.median(lab[hair], axis=0)
        brow_med = np.median(np.vstack(brow_px), axis=0)
        out["hair_lightness"] = float(hair_med[0])
        out["brow_hair_de"] = float(deltaE_ciede2000(brow_med, hair_med))
        out["brow_hair_dl"] = float(hair_med[0] - brow_med[0])
    else:
        out["hair_lightness"] = out["brow_hair_de"] = out["brow_hair_dl"] = np.nan
    return out
