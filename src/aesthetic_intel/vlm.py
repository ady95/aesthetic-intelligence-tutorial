"""VLM 호출 래퍼 (OpenAI Responses API).

이미지는 base64 data URL로 보낸다. 실험 재현을 위해 응답 텍스트와 함께
실제 응답 모델 ID, 토큰 사용량, 지연 시간을 돌려준다.

주의: 실제 고객 얼굴 이미지는 동의와 데이터 이전 정책이 확정되기 전에 외부 API로 보내지 않는다.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .config import REPO_ROOT, Settings, load_settings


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


# ---------------------------------------------------------------- 다른 회사 VLM (Chat Completions 호환)
# 같은 회사 모델끼리의 일치가 계열 효과인지 보려면 다른 회사 모델이 필요하다(04-5).
# DeepSeek API는 OpenAI SDK의 Chat Completions 형식을 그대로 받는다. 서버가 미국 밖에 있으므로
# 합성 인물 이미지만 보낸다(실제 고객 사진 금지).
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def make_deepseek_client() -> OpenAI:
    """.env의 DEEPSEEK_API_KEY로 DeepSeek 클라이언트를 만든다 (DEEPSEEK_BASE_URL로 바꿀 수 있음)."""
    load_dotenv(REPO_ROOT / ".env")
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY가 설정되지 않았습니다. .env.example을 참고하세요.")
    return OpenAI(base_url=os.getenv("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL).strip(), api_key=key)


def ask_chat_with_images(
    prompt: str,
    images: list[str | Path],
    *,
    model: str,
    client: OpenAI,
    detail: str = "auto",
    schema: dict | None = None,
    schema_name: str = "result",
    max_tokens: int = 8000,
) -> VlmResult:
    """Chat Completions 형식으로 이미지와 프롬프트를 보낸다 (ask_with_images와 같은 VlmResult).

    추론 모델은 추론 토큰도 max_tokens에 포함되므로 넉넉히 준다. 답이 비었거나 길이 제한으로
    끊기면(status 200이어도) 예외를 내서 호출 실패로 집계한다 — 빈 답을 점수로 읽지 않는다.
    """
    content: list[dict] = [{"type": "text", "text": prompt}]
    content += [{"type": "image_url", "image_url": {"url": image_to_data_url(p), "detail": detail}}
                for p in images]
    kwargs: dict = {}
    if schema is not None:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema_name, "schema": schema, "strict": True}}
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": content}], **kwargs)
    latency_ms = int((time.perf_counter() - started) * 1000)
    choice = response.choices[0]
    text = choice.message.content or ""
    if choice.finish_reason == "length" or not text.strip():
        raise RuntimeError(f"빈 응답 또는 길이 제한 (finish_reason={choice.finish_reason})")
    usage = response.usage
    details = getattr(usage, "completion_tokens_details", None)
    return VlmResult(
        text=text,
        model=response.model,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_ms=latency_ms,
        reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
    )
