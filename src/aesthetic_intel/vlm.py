"""VLM 호출 래퍼 (OpenAI Responses API).

이미지는 base64 data URL로 보낸다. 실험 재현을 위해 응답 텍스트와 함께
실제 응답 모델 ID, 토큰 사용량, 지연 시간을 돌려준다.

주의: 실제 고객 얼굴 이미지는 동의와 데이터 이전 정책이 확정되기 전에 외부 API로 보내지 않는다.
"""

from __future__ import annotations

import base64
import mimetypes
import time
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from .config import Settings, load_settings


@dataclass(frozen=True)
class VlmResult:
    text: str
    model: str  # 응답에 기록된 실제 모델 ID
    input_tokens: int
    output_tokens: int
    latency_ms: int
    reasoning_tokens: int = 0  # output_tokens에 포함된 추론 토큰


def image_to_data_url(path: str | Path) -> str:
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def make_client(settings: Settings | None = None) -> OpenAI:
    settings = settings or load_settings()
    return OpenAI(base_url=settings.base_url) if settings.base_url else OpenAI()


def ask_with_images(
    prompt: str,
    images: list[str | Path],
    *,
    model: str | None = None,
    client: OpenAI | None = None,
    detail: str = "auto",
    schema: dict | None = None,
    schema_name: str = "result",
    reasoning_effort: str | None = None,
    labels: list[str] | None = None,
) -> VlmResult:
    """텍스트 프롬프트와 이미지 여러 장을 한 번에 보내고 텍스트 응답을 받는다.

    temperature를 지원하지 않는 모델이 있으므로 샘플링 옵션은 넘기지 않는다.
    응답 일관성은 같은 입력을 반복 호출해 측정한다.

    detail: 이미지 해상도 처리 ("low" | "high" | "auto").
    schema: JSON Schema를 주면 구조화 출력(strict)으로 요청한다. 응답 text는 JSON 문자열이다.
    reasoning_effort: 추론 모델의 노력 수준. None이면 서버 기본값을 쓴다.
    labels: 이미지마다 바로 앞에 붙일 글 (예: "이미지 A"). 여러 장을 비교할 때 쓴다.
    """
    settings = load_settings()
    client = client or make_client(settings)
    content = [{"type": "input_text", "text": prompt}]
    if labels is not None and len(labels) != len(images):
        raise ValueError("labels와 images의 길이가 다릅니다")
    for i, p in enumerate(images):
        if labels is not None:
            content.append({"type": "input_text", "text": labels[i]})
        content.append({"type": "input_image", "image_url": image_to_data_url(p), "detail": detail})

    kwargs: dict = {}
    if schema is not None:
        kwargs["text"] = {"format": {"type": "json_schema", "name": schema_name,
                                     "schema": schema, "strict": True}}
    if reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": reasoning_effort}

    started = time.perf_counter()
    response = client.responses.create(
        model=model or settings.vlm_model,
        input=[{"role": "user", "content": content}],
        **kwargs,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    usage = response.usage
    return VlmResult(
        text=response.output_text,
        model=response.model,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
        latency_ms=latency_ms,
        reasoning_tokens=getattr(getattr(usage, "output_tokens_details", None),
                                 "reasoning_tokens", 0) or 0,
    )
