"""로컬 VLM 실행 (Hugging Face transformers, 단일 GPU).

이미지가 외부로 나가지 않으므로 실제 고객 사진을 다룰 때의 대안이 된다.
API 모델과 같은 VlmResult를 돌려주어 분석 코드를 함께 쓴다.

모델 가중치는 revision(커밋 해시)으로 고정한다. 내려받기 위치는 HF_HOME 환경 변수나
cache_dir 인자로 바꿀 수 있다(8B 17.5GB, 4B 8.9GB).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

# transformers 5는 기본으로 Hugging Face Hub에서 연산 커널 코드를 내려받아 실행한다(USE_HUB_KERNELS).
# 재현성과 공급망 관리를 위해 끄고 transformers 내장 구현만 쓴다. transformers를 불러오기 전에 설정한다.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .vlm import VlmResult

QWEN3_VL_8B = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_VL_8B_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
QWEN3_VL_4B = "Qwen/Qwen3-VL-4B-Instruct"
QWEN3_VL_4B_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
REVISIONS = {QWEN3_VL_8B: QWEN3_VL_8B_REVISION, QWEN3_VL_4B: QWEN3_VL_4B_REVISION}


class LocalVlm:
    def __init__(self, model_id: str = QWEN3_VL_8B, revision: str | None = None,
                 cache_dir: str | Path | None = None, max_new_tokens: int = 512) -> None:
        revision = revision or REVISIONS[model_id]
        self.model_id, self.revision, self.max_new_tokens = model_id, revision, max_new_tokens
        # 텐서를 한 번에 하나씩 GPU로 옮겨 시스템 메모리 최고점을 낮춘다
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        kw = {"revision": revision, "cache_dir": str(cache_dir) if cache_dir else None}
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", **kw).eval()

    @property
    def generation_config(self) -> dict:
        g = self.model.generation_config
        return {k: getattr(g, k, None) for k in ("do_sample", "temperature", "top_p", "top_k")}

    @torch.inference_mode()
    def ask(self, prompt: str, images: list[str | Path]) -> VlmResult:
        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in images]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to("cuda")
        n_in = inputs["input_ids"].shape[1]
        started = time.perf_counter()
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        latency_ms = int((time.perf_counter() - started) * 1000)
        new = out[0, n_in:]
        text = self.processor.decode(new, skip_special_tokens=True)
        return VlmResult(text=text, model=f"{self.model_id}@{self.revision[:7]}",
                         input_tokens=int(n_in), output_tokens=int(new.shape[0]),
                         latency_ms=latency_ms)
