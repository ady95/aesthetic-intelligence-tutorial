"""실험 환경 점검.

    uv run python scripts/check_env.py          # 패키지·GPU·데이터·설정 점검
    uv run python scripts/check_env.py --api    # 합성 인물 1장으로 VLM 호출까지 점검

API 키와 엔드포인트 값은 출력하지 않는다.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys

from aesthetic_intel.config import SYNTHETIC_DIR, load_settings
from aesthetic_intel.synthetic import load_faces

OPTIONAL = {
    "features": ["mediapipe", "cv2", "skimage", "scipy"],
    "stats": ["statsmodels", "sklearn", "pingouin"],
    "bayes": ["pymc"],
    "ml": ["torch", "open_clip", "lightgbm", "xgboost"],
}


def check_packages() -> None:
    print(f"Python {sys.version.split()[0]}")
    for extra, modules in OPTIONAL.items():
        found = [m for m in modules if importlib.util.find_spec(m)]
        state = "OK" if len(found) == len(modules) else f"{len(found)}/{len(modules)}"
        print(f"  [{extra:8}] {state}  (uv sync --extra {extra})")


def check_gpu() -> None:
    if not importlib.util.find_spec("torch"):
        print("GPU: torch 미설치 — 확인 생략")
        return
    import torch

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {p.name}, {p.total_memory / 1024**3:.0f} GB, torch {torch.__version__}")
    else:
        print(f"GPU: CUDA 사용 불가 (torch {torch.__version__})")


def check_data() -> list:
    try:
        faces = load_faces()
    except FileNotFoundError as e:
        print(f"데이터: {e}")
        return []
    missing = [f.face_id for f in faces if not f.path.exists()]
    genders = {g: sum(f.gender == g for f in faces) for g in ("F", "M")}
    print(f"데이터: {SYNTHETIC_DIR.name} 평가 대상 {len(faces)}명 (F {genders['F']}, M {genders['M']})"
          + (f", 이미지 누락 {missing}" if missing else ""))
    return faces


def check_settings():
    try:
        s = load_settings()
    except RuntimeError as e:
        print(f"설정: {e}")
        return None
    endpoint = "호환 엔드포인트" if s.uses_custom_endpoint else "표준 OpenAI API"
    print(f"설정: VLM {s.vlm_model}, 이미지 {s.image_model}, {endpoint}")
    return s


def check_api(faces: list) -> None:
    from aesthetic_intel.vlm import ask_with_images

    if not faces:
        print("API: 합성 인물 데이터가 없어 생략")
        return
    face = faces[0]
    result = ask_with_images(
        "Describe the eyebrow shape in this photo in five words or fewer.", [face.path]
    )
    print(f"API: OK — {face.face_id}, 응답 모델 {result.model}, "
          f"토큰 {result.input_tokens}/{result.output_tokens}, {result.latency_ms} ms")
    print(f"     응답: {result.text.strip()}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):  # Windows 콘솔(cp949)에서도 한글·기호 출력
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", action="store_true", help="VLM 호출까지 점검")
    args = parser.parse_args()

    check_packages()
    check_gpu()
    faces = check_data()
    settings = check_settings()
    if args.api and settings:
        check_api(faces)


if __name__ == "__main__":
    main()
