"""이미지 임베딩 (06-4, 08·09장에서 재사용): CLIP·SigLIP 공개 가중치로 얼굴 전체와 눈썹 주변 크롭을 벡터로 바꾼다.

가중치는 Hugging Face 공개 모델을 커밋 해시(revision)로 고정해 내려받는다. 이미지는 로컬 GPU에서만 처리하고
외부로 보내지 않는다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLIP_B32 = "openai/clip-vit-base-patch32"
CLIP_B32_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SIGLIP_B16 = "google/siglip-base-patch16-224"
SIGLIP_B16_REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
MODELS = {"clip_b32": (CLIP_B32, CLIP_B32_REVISION), "siglip_b16": (SIGLIP_B16, SIGLIP_B16_REVISION)}
BROW_IDX = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285]


def brow_box(xy: np.ndarray, width: int, height: int, scale: float = 1.2) -> tuple[int, int, int, int]:
    """양쪽 눈썹 랜드마크를 감싸는 정사각형 (한 변 = 눈썹 전체 폭 × scale). 모델 전처리의 가운데 자르기에
    눈썹 끝이 잘리지 않도록 정사각형으로 만든다."""
    p = xy[BROW_IDX]
    cx, cy = p[:, 0].mean(), p[:, 1].mean()
    half = (p[:, 0].max() - p[:, 0].min()) * scale / 2
    x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
    return x0, y0, min(width, int(cx + half)), min(height, int(cy + half))


class Embedder:
    """with 문으로 사용. embed(이미지 리스트) → L2 정규화된 (n, d) 배열."""

    def __init__(self, key: str, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        name, rev = MODELS[key]
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(name, revision=rev)
        self.model = AutoModel.from_pretrained(name, revision=rev).to(self.device).eval()
        self.key, self.name, self.revision = key, name, rev

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()

    def embed(self, images: list[Image.Image], batch: int = 32) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), batch):
                x = self.processor(images=images[i:i + batch], return_tensors="pt").to(self.device)
                f = self.model.get_image_features(**x)
                f = f if isinstance(f, self.torch.Tensor) else f.pooler_output
                out.append(self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def load_images(paths: list[Path], box: tuple[int, int, int, int] | None = None) -> list[Image.Image]:
    ims = [Image.open(p).convert("RGB") for p in paths]
    return [im.crop(box) for im in ims] if box else ims
