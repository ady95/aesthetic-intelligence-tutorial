"""얼굴 랜드마크 검출 (MediaPipe Face Landmarker, Tasks API).

478개 점(얼굴 468 + 홍채 10)을 픽셀 좌표로 돌려주고,
얼굴 변환 행렬에서 머리 자세(pitch·yaw·roll, 도)를 계산한다.
MediaPipe의 LEFT/RIGHT는 사진 속 인물 기준이다(정면 사진에서 인물의 왼쪽 = 이미지 오른쪽).
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation

from ..config import REPO_ROOT

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = REPO_ROOT / "models" / "face_landmarker.task"


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def model_sha256(path: Path = MODEL_PATH) -> str:
    return hashlib.sha256(ensure_model(Path(path)).read_bytes()).hexdigest()


def load_rgb(path: str | Path) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(image)


@dataclass(frozen=True)
class FaceLandmarks:
    xy: np.ndarray  # (478, 2) 픽셀 좌표 (x 오른쪽, y 아래)
    width: int
    height: int
    pitch: float  # 고개 숙임/듦 (도)
    yaw: float  # 좌우 돌림 (도)
    roll: float  # 기울임 (도)


class LandmarkDetector:
    """이미지 1장에서 얼굴 1개의 랜드마크를 검출한다. with 문으로 사용한다."""

    def __init__(self, model_path: Path | None = None):
        buffer = ensure_model(model_path or MODEL_PATH).read_bytes()
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=buffer),
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self._landmarker.close()

    def detect(self, rgb: np.ndarray) -> FaceLandmarks | None:
        h, w = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        xy = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=float)

        pitch = yaw = roll = float("nan")
        if result.facial_transformation_matrixes:
            m = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
            m = m / np.linalg.norm(m, axis=0)  # 스케일 제거
            pitch, yaw, roll = Rotation.from_matrix(m).as_euler("xyz", degrees=True)
        return FaceLandmarks(xy, w, h, float(pitch), float(yaw), float(roll))
