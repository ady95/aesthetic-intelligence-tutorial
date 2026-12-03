"""Aesthetic Feature Dictionary (v0.1, 초안).

각 특성의 정의·단위와, 그 특성이 관련될 것으로 보는 지각 표현(가설)을 적는다.
"가설" 열은 확정된 미적 공식이 아니라 03-5에서 인간 평가와 대조해 검증할 대상이다.
눈썹 특성은 좌우 평균이 기본이며, 같은 이름에 _L/_R(좌우 각각), _asym(좌우 차 절댓값)이 붙는다.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    group: str
    unit: str
    definition: str
    hypothesis: str = ""


IOD = "IOD"  # 홍채 중심 간 거리 = 1

FEATURES: dict[str, Feature] = {
    # 눈썹 형태
    "brow_length": Feature("brow_shape", IOD, "눈썹 중심선(위·아래 윤곽의 중점) 꺾은선 길이"),
    "brow_thickness": Feature("brow_shape", IOD, "위·아래 윤곽 대응점 거리의 평균", "강렬하다"),
    "brow_thickness_head": Feature("brow_shape", IOD, "눈썹 머리(안쪽 끝) 두께"),
    "brow_thickness_tail": Feature("brow_shape", IOD, "눈썹 꼬리(바깥쪽 끝) 두께"),
    "brow_taper": Feature("brow_shape", "비율", "꼬리 두께 / 머리 두께. 작을수록 꼬리가 가늘다", "세련되다"),
    "brow_angle": Feature("brow_shape", "도", "머리→꼬리 현의 기울기. 양수면 꼬리가 올라감", "강렬하다"),
    "brow_arch_height": Feature("brow_shape", IOD, "위쪽 윤곽이 머리-꼬리 현에서 위로 가장 멀리 떨어진 거리", "부드럽다, 우아하다"),
    "brow_peak_pos": Feature("brow_shape", "0~1", "눈썹산 위치. 0 = 머리, 1 = 꼬리"),
    "brow_arch_curvature": Feature("brow_shape", "1/IOD", "위쪽 윤곽 2차 근사의 곡률. 클수록 둥글게 휨", "부드럽다"),
    # 눈썹 위치
    "brow_height": Feature("brow_position", IOD, "눈썹 중심선 평균 높이 (홍채 중심선 기준)"),
    "brow_eye_gap": Feature("brow_position", IOD, "윗눈꺼풀 중앙에서 눈썹 아래 윤곽까지 수직 거리", "인상(온화함·또렷함)"),
    "brow_head_offset": Feature("brow_position", IOD, "눈썹 머리와 눈 안쪽 끝의 가로 차. 음수면 머리가 더 안쪽"),
    "brow_tail_offset": Feature("brow_position", IOD, "눈썹 꼬리와 눈 바깥쪽 끝의 가로 차. 양수면 꼬리가 더 바깥"),
    "inter_brow_gap": Feature("brow_position", IOD, "두 눈썹 머리 사이 거리"),
    # 대칭
    "brow_shape_asym": Feature("symmetry", IOD, "왼쪽 윤곽과 좌우 반전한 오른쪽 윤곽의 평균 점 거리", "균형 잡혀 있다"),
    # 색채
    "brow_lightness": Feature("color", "L*", "눈썹 영역 명도 중앙값"),
    "brow_lightness_p25": Feature("color", "L*", "눈썹 영역 명도 하위 25% (털 색에 가까운 값)"),
    "brow_a": Feature("color", "a*", "눈썹 영역 a* 중앙값 (+ 붉은 기)"),
    "brow_b": Feature("color", "b*", "눈썹 영역 b* 중앙값 (+ 노란 기, - 푸른 기)"),
    "skin_lightness": Feature("color", "L*", "양 볼 피부 명도 중앙값"),
    "skin_a": Feature("color", "a*", "양 볼 피부 a* 중앙값"),
    "skin_b": Feature("color", "b*", "양 볼 피부 b* 중앙값"),
    "brow_skin_contrast": Feature("color", "ΔL*", "피부 명도 - 눈썹 명도", "강렬하다, 자연스럽다"),
    "brow_skin_de": Feature("color", "ΔE00", "눈썹과 피부의 색차 (CIEDE2000)", "자연스럽다"),
    "brow_color_asym_de": Feature("symmetry", "ΔE00", "왼쪽·오른쪽 눈썹 색차"),
    # 분할 기반 눈썹 특성 (얼굴 파싱 모델 — 실제 털 영역)
    "seg_visible": Feature("brow_seg", "bool", "분할된 눈썹 면적이 0.01 IOD² 이상 (가려지지 않음)"),
    "seg_visible_sides": Feature("brow_seg", "개", "보이는 눈썹 수 (0~2)"),
    "seg_status": Feature("brow_seg", "범주", "clear / partial(앞머리 일부 가림, 형태 특성 제외) / occluded"),
    "seg_clear_sides": Feature("brow_seg", "개", "가림 없는 눈썹 수 (0~2)"),
    "seg_hair_in_landmark": Feature("brow_seg", "비율", "랜드마크 눈썹 다각형 안에서 머리카락으로 분류된 비율 (가림 지표)"),
    "seg_landmark_iou": Feature("brow_seg", "0~1", "랜드마크 다각형과 분할 마스크의 IoU (랜드마크 타당도)"),
    "seg_area": Feature("brow_seg", "IOD²", "분할 눈썹 면적", "강렬하다"),
    "seg_length": Feature("brow_seg", IOD, "분할 눈썹의 가로 길이"),
    "seg_thickness": Feature("brow_seg", IOD, "가운데 60% 구간 세로 두께의 중앙값", "강렬하다"),
    "seg_thickness_head": Feature("brow_seg", IOD, "안쪽 20% 구간 두께"),
    "seg_thickness_tail": Feature("brow_seg", IOD, "바깥쪽 20% 구간 두께"),
    "seg_lightness": Feature("brow_seg", "L*", "분할 눈썹 명도 중앙값"),
    "seg_lightness_p25": Feature("brow_seg", "L*", "분할 눈썹 명도 하위 25%"),
    "seg_skin_contrast": Feature("brow_seg", "ΔL*", "피부 명도 - 분할 눈썹 명도", "강렬하다, 자연스럽다"),
    "seg_skin_de": Feature("brow_seg", "ΔE00", "분할 눈썹과 피부의 색차", "자연스럽다"),
    "seg_color_asym_de": Feature("symmetry", "ΔE00", "분할 기준 좌우 눈썹 색차 (양쪽 모두 보일 때)"),
    # 분할 윤곽 기반 형태 (03-2) — clear 눈썹만
    "seg_angle": Feature("brow_seg_shape", "도", "중심선 머리→꼬리 기울기. 양수면 꼬리가 올라감", "강렬하다"),
    "seg_arch_height": Feature("brow_seg_shape", IOD, "위 윤곽이 머리-꼬리 현에서 위로 가장 멀리 떨어진 거리", "부드럽다, 우아하다"),
    "seg_peak_pos": Feature("brow_seg_shape", "0~1", "눈썹산 위치 (0 머리, 1 꼬리)"),
    "seg_curvature": Feature("brow_seg_shape", "1/IOD", "위 윤곽 2차 근사 곡률", "부드럽다"),
    "seg_height": Feature("brow_seg_shape", IOD, "중심선 평균 높이 (홍채선 기준)"),
    "seg_taper": Feature("brow_seg_shape", "비율", "바깥 20% 두께 / 안쪽 20% 두께", "세련되다"),
    "seg_center_arch": Feature("brow_seg_shape", IOD, "중심선이 머리-꼬리 현에서 위로 가장 멀리 떨어진 거리 (두께 영향 감소)", "부드럽다, 우아하다"),
    "seg_center_curvature": Feature("brow_seg_shape", "1/IOD", "중심선 2차 근사 곡률", "부드럽다"),
    "seg_head_rule": Feature("brow_rule", IOD, "눈썹 머리 - 코 날개 수직선. +면 머리가 기준선보다 바깥"),
    "seg_tail_rule": Feature("brow_rule", IOD, "눈썹 꼬리 - (코 날개→눈 바깥 끝) 연장선. +면 꼬리가 기준선보다 길다"),
    "seg_peak_rel": Feature("brow_rule", "비율", "눈썹산 가로 위치. 0 홍채 중심, 1 눈 바깥 끝"),
    "seg_length_eye_ratio": Feature("brow_rule", "비율", "눈썹 가로 길이 / 눈 가로 길이"),
    "seg_chroma": Feature("brow_seg_color", "C*", "분할 눈썹 채도"),
    "seg_hue": Feature("brow_seg_color", "도", "분할 눈썹 색상각 h_ab"),
    "seg_fill": Feature("brow_seg_color", "비율", "눈썹 영역 중 털로 볼 만큼 어두운 픽셀 비율 (숱·밀도 대리 지표)", "자연스럽다"),
    "seg_contour_asym": Feature("symmetry", IOD, "좌우 눈썹 위·아래 윤곽의 평균 절대 차 (공통 가로 구간)", "균형 잡혀 있다"),
    "hair_lightness": Feature("hair", "L*", "머리카락 명도 중앙값"),
    "brow_hair_de": Feature("hair", "ΔE00", "눈썹과 머리카락의 색차", "자연스럽다(색 조화)"),
    "brow_hair_dl": Feature("hair", "ΔL*", "머리카락 명도 - 눈썹 명도"),
    # 얼굴 (사람 쪽 특성 — Fit 계산의 조건 변수)
    "face_aspect": Feature("face", "비율", "얼굴 길이(이마 위-턱끝) / 광대 너비"),
    "jaw_cheek_ratio": Feature("face", "비율", "턱 너비 / 광대 너비"),
    "face_width": Feature("face", IOD, "광대 너비"),
    # 촬영 조건 (품질 점검용, 분석 변수 아님)
    "pose_pitch": Feature("pose", "도", "고개 숙임/듦"),
    "pose_yaw": Feature("pose", "도", "좌우 돌림"),
    "pose_roll": Feature("pose", "도", "기울임"),
}


def describe(name: str) -> Feature:
    """접미사(_L, _R, _asym)가 붙은 이름도 기본 특성의 정의를 돌려준다."""
    for suffix in ("_asym", "_L", "_R"):
        if name.endswith(suffix) and name[: -len(suffix)] in FEATURES:
            return FEATURES[name[: -len(suffix)]]
    return FEATURES[name]


def to_markdown() -> str:
    rows = ["| 특성 | 그룹 | 단위 | 정의 | 관련 지각 표현(가설) |", "|---|---|---|---|---|"]
    rows += [
        f"| `{n}` | {f.group} | {f.unit} | {f.definition} | {f.hypothesis or '—'} |"
        for n, f in FEATURES.items()
    ]
    return "\n".join(rows)
