"""합성 인물 데이터셋(synthetic_v1) 로더.

manifest.json의 속성(얼굴형·눈썹·입술 등)은 이미지 생성 프롬프트에 적은 의도값이다
(label_source: prompt). 실제 생성 결과와 다를 수 있으므로 정답 라벨로 쓰지 않는다.
그래서 이 로더는 속성을 `intended`라는 이름으로만 노출한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import SYNTHETIC_DIR

# 생성 기록용 필드. 분석에는 쓰지 않는다.
_META_KEYS = {"kind", "g", "size", "prompt", "latencyMs", "model", "label_source", "created"}


@dataclass(frozen=True)
class SyntheticFace:
    face_id: str
    path: Path
    gender: str  # "F" / "M"
    width: int
    height: int
    intended: dict = field(default_factory=dict)  # 프롬프트 의도값 (정답 라벨 아님)


def load_manifest(root: Path = SYNTHETIC_DIR) -> dict:
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path}가 없습니다. data/README.md를 보고 합성 인물 데이터를 준비하세요."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_faces(root: Path = SYNTHETIC_DIR, include_negative: bool = False) -> list[SyntheticFace]:
    """평가 대상 합성 인물 목록. 입력 검사용 NEG_* 이미지는 기본으로 제외한다."""
    items = load_manifest(root)["items"]
    faces = []
    for face_id, item in sorted(items.items()):
        if item.get("kind") != "positive" and not include_negative:
            continue
        size = item.get("size", {})
        faces.append(
            SyntheticFace(
                face_id=face_id,
                path=root / f"{face_id}.png",
                gender=item.get("g", ""),
                width=size.get("w", 0),
                height=size.get("h", 0),
                intended={k: v for k, v in item.items() if k not in _META_KEYS},
            )
        )
    return faces
