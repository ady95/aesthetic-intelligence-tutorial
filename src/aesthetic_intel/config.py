"""경로와 API 설정.

저장소 루트의 .env를 읽는다. OPENAI_BASE_URL을 비워 두면 표준 OpenAI API를 쓴다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic_v1"
RESULTS_DIR = REPO_ROOT / "results"


@dataclass(frozen=True)
class Settings:
    vlm_model: str
    image_model: str
    base_url: str | None  # None이면 표준 OpenAI API

    @property
    def uses_custom_endpoint(self) -> bool:
        return self.base_url is not None


def load_settings() -> Settings:
    load_dotenv(REPO_ROOT / ".env")
    vlm_model = os.getenv("OPENAI_MODEL", "").strip()
    if not vlm_model:
        raise RuntimeError("OPENAI_MODEL이 설정되지 않았습니다. .env.example을 참고하세요.")
    return Settings(
        vlm_model=vlm_model,
        image_model=os.getenv("OPENAI_MODEL_IMAGE", "gpt-image-2").strip(),
        base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
    )
