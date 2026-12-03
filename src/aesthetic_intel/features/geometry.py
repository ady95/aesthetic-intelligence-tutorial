"""눈썹·얼굴 기하 특성.

좌표계 (얼굴 좌표)
- 원점: 두 홍채 중심의 중점
- x축: 인물의 오른쪽 홍채 → 왼쪽 홍채 방향 (roll 보정)
- y축: 위쪽이 양수
- 단위: 홍채 중심 간 거리(IOD) = 1. 사진 크기와 촬영 거리에 영향을 받지 않게 한다.

눈썹별 특성은 "바깥쪽(관자놀이 쪽)이 +x"인 좌표로 바꿔 계산한다.
그래서 왼쪽·오른쪽 눈썹 값을 바로 비교할 수 있다.
"""

from __future__ import annotations

import numpy as np

from .landmarks import FaceLandmarks

# 눈썹 윤곽: 바깥쪽(꼬리) → 안쪽(머리) 순서
BROW = {
    "R": {"upper": [70, 63, 105, 66, 107], "lower": [46, 53, 52, 65, 55]},
    "L": {"upper": [300, 293, 334, 296, 336], "lower": [276, 283, 282, 295, 285]},
}
EYE = {
    "R": {"lateral": 33, "medial": 133, "upper_lid": 159},
    "L": {"lateral": 263, "medial": 362, "upper_lid": 386},
}
IRIS = {"R": 468, "L": 473}
FACE = {"top": 10, "chin": 152, "cheek_r": 234, "cheek_l": 454, "jaw_r": 172, "jaw_l": 397}

SIDE_KEYS = [
    "length", "thickness", "thickness_head", "thickness_tail", "taper",
    "angle", "arch_height", "peak_pos", "arch_curvature",
    "height", "eye_gap", "head_offset", "tail_offset",
]


def face_frame(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(origin, x축 단위벡터, y축 단위벡터, IOD 픽셀) — 모두 이미지 좌표 기준."""
    r, l = xy[IRIS["R"]], xy[IRIS["L"]]
    iod = float(np.linalg.norm(l - r))
    ex = (l - r) / iod
    ey = np.array([ex[1], -ex[0]])  # 이미지 y가 아래이므로 위쪽 방향
    return (r + l) / 2, ex, ey, iod


def to_face(xy: np.ndarray, points: np.ndarray | None = None) -> np.ndarray:
    """픽셀 좌표를 얼굴 좌표로 바꾼다. points를 주면 xy(랜드마크)로 만든 좌표계에 points를 투영한다."""
    origin, ex, ey, iod = face_frame(xy)
    d = (xy if points is None else points) - origin
    return np.stack([d @ ex, d @ ey], axis=1) / iod


def _side(points: np.ndarray, side: str) -> np.ndarray:
    """바깥쪽이 +x가 되도록 오른쪽 눈썹은 x를 뒤집는다."""
    return points * np.array([-1.0, 1.0]) if side == "R" else points


def _brow_side(f: np.ndarray, side: str) -> dict:
    up = _side(f[BROW[side]["upper"]], side)
    lo = _side(f[BROW[side]["lower"]], side)
    eye = {k: _side(f[[i]], side)[0] for k, i in EYE[side].items()}

    center = (up + lo) / 2
    head, tail = center[-1], center[0]
    thick = np.linalg.norm(up - lo, axis=1)

    # 눈썹산: 위쪽 윤곽이 머리-꼬리 현(chord)에서 위로 가장 멀리 떨어진 점
    uh, ut = up[-1], up[0]
    chord = ut - uh
    chord_len = float(np.linalg.norm(chord))
    normal = np.array([-chord[1], chord[0]]) / chord_len
    dist = (up - uh) @ normal
    along = (up - uh) @ chord / chord_len
    k = int(np.argmax(dist))
    curvature = -2 * np.polyfit(along, dist, 2)[0]

    order = np.argsort(lo[:, 0])
    lower_y_at_lid = np.interp(eye["upper_lid"][0], lo[order, 0], lo[order, 1])

    return {
        "length": float(np.sum(np.linalg.norm(np.diff(center, axis=0), axis=1))),
        "thickness": float(thick.mean()),
        "thickness_head": float(thick[-1]),
        "thickness_tail": float(thick[0]),
        "taper": float(thick[0] / thick[-1]),
        "angle": float(np.degrees(np.arctan2(tail[1] - head[1], tail[0] - head[0]))),
        "arch_height": float(dist[k]),
        "peak_pos": float(along[k] / chord_len),
        "arch_curvature": float(curvature),
        "height": float(center[:, 1].mean()),
        "eye_gap": float(lower_y_at_lid - eye["upper_lid"][1]),
        "head_offset": float(head[0] - eye["medial"][0]),
        "tail_offset": float(tail[0] - eye["lateral"][0]),
    }


def geometry_features(lm: FaceLandmarks) -> dict:
    f = to_face(lm.xy)
    out: dict = {}

    # 좌우 판별 확인: 인물의 오른쪽 눈썹은 얼굴 좌표 x < 0
    out["qc_side_ok"] = bool(f[BROW["R"]["upper"], 0].mean() < 0 < f[BROW["L"]["upper"], 0].mean())

    sides = {s: _brow_side(f, s) for s in ("L", "R")}
    for key in SIDE_KEYS:
        lv, rv = sides["L"][key], sides["R"][key]
        out[f"brow_{key}_L"] = lv
        out[f"brow_{key}_R"] = rv
        out[f"brow_{key}"] = (lv + rv) / 2
        out[f"brow_{key}_asym"] = abs(lv - rv)

    # 형태 비대칭: 왼쪽 눈썹 윤곽과 좌우 반전한 오른쪽 윤곽의 평균 점 거리
    idx_l = BROW["L"]["upper"] + BROW["L"]["lower"]
    idx_r = BROW["R"]["upper"] + BROW["R"]["lower"]
    out["brow_shape_asym"] = float(
        np.linalg.norm(_side(f[idx_l], "L") - _side(f[idx_r], "R"), axis=1).mean()
    )
    head_l, head_r = f[BROW["L"]["upper"][-1]], f[BROW["R"]["upper"][-1]]
    out["inter_brow_gap"] = float(head_l[0] - head_r[0])

    xy = lm.xy
    cheek_w = np.linalg.norm(xy[FACE["cheek_l"]] - xy[FACE["cheek_r"]])
    out["face_aspect"] = float(np.linalg.norm(xy[FACE["chin"]] - xy[FACE["top"]]) / cheek_w)
    out["jaw_cheek_ratio"] = float(np.linalg.norm(xy[FACE["jaw_l"]] - xy[FACE["jaw_r"]]) / cheek_w)
    out["face_width"] = float(cheek_w / face_frame(xy)[3])

    out["pose_pitch"], out["pose_yaw"], out["pose_roll"] = lm.pitch, lm.yaw, lm.roll
    return out
