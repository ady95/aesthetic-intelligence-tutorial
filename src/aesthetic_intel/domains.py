"""09장 분야 확장 공통 모듈: 입술·헤어 디자인 라이브러리, 후보 계획, VLM 절대 평가 프롬프트.

디자인 라이브러리는 기존 시술 시뮬레이션 플랫폼의 knowledge/ 초안(전문가 검토 전 draft)을 옮긴 것이다.
hex는 시뮬레이션 기준색이며 실제 시술 발색이나 염색 결과를 보장하지 않는다. 플랫폼 코드는 복제하지 않는다.

후보 구성 (얼굴마다 원본 1 + 후보 11 = 12, 05-1 눈썹과 같은 수)
- 입술 L1~L11: 컬러 12종 중 11종(얼굴마다 무작위), 기법 4종을 고르게 배정, 강도는 기법 권장 범위 안에서 무작위
- 헤어 HC1~HC7: 컬러 8종 중 7종(local 리컬러) / HS1~HS4: 얼굴의 성별 표현에 맞는 스타일 6종 중 4종(ai-edit)
- 렌더 잡음 측정용 재렌더: 입술 L1r, 헤어 HS1r
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

LIBRARY_VERSION = {"lip_techniques": "0.1", "lip_colors": "0.1", "hair_colors": "0.1", "hair_styles": "0.2"}

LIP_TECHNIQUES = {  # id: (권장 강도 min, max)
    "lip_blush": (0.2, 0.7), "gradient": (0.3, 0.9), "full_lip": (0.4, 1.0), "tone_balance": (0.3, 0.9),
}
LIP_COLORS = {  # id: (hex, tone, depth)
    "LIP-C01": ("#E3A1AA", "cool", "light"), "LIP-C02": ("#E58C84", "warm", "light"),
    "LIP-C03": ("#EA9575", "warm", "light"), "LIP-C04": ("#C8687B", "cool", "medium"),
    "LIP-C05": ("#B0706B", "neutral", "medium"), "LIP-C06": ("#C99686", "neutral", "light"),
    "LIP-C07": ("#C33241", "cool", "medium"), "LIP-C08": ("#B82B2E", "warm", "medium"),
    "LIP-C09": ("#9E3456", "cool", "deep"), "LIP-C10": ("#7F3B50", "cool", "deep"),
    "LIP-C11": ("#A8483B", "warm", "deep"), "LIP-C12": ("#DE684C", "warm", "medium"),
}
HAIR_COLORS = {  # id: (hex, tone, level 1=가장 어두움)
    "HAIR-C01": ("#221E1D", "neutral", 2), "HAIR-C02": ("#3D2B22", "neutral", 4),
    "HAIR-C03": ("#5C3A27", "warm", 5), "HAIR-C04": ("#655850", "cool", 6),
    "HAIR-C05": ("#9E8570", "neutral", 8), "HAIR-C06": ("#8C8A8A", "cool", 9),
    "HAIR-C07": ("#5A2230", "cool", 5), "HAIR-C08": ("#8A4A28", "warm", 7),
}
HAIR_STYLES = {  # id: (gender, length)
    "HAIR-S01": ("F", "short"), "HAIR-S02": ("F", "medium"), "HAIR-S03": ("F", "medium"),
    "HAIR-S04": ("F", "long"), "HAIR-S05": ("F", "medium"), "HAIR-S06": ("F", "short"),
    "HAIR-S07": ("M", "short"), "HAIR-S08": ("M", "short"), "HAIR-S09": ("M", "short"),
    "HAIR-S10": ("M", "short"), "HAIR-S11": ("M", "short"), "HAIR-S12": ("M", "short"),
}
TONE_NUM = {"cool": -1.0, "neutral": 0.0, "warm": 1.0}
N_LIP, N_HAIR_COLOR, N_HAIR_STYLE = 11, 7, 4
HAIR_COLOR_INTENSITY = 0.85  # 플랫폼 기본값


def lip_plan(face_ids: list[str], seed: int = 0) -> pd.DataFrame:
    rows = []
    for i, f in enumerate(face_ids):
        rng = np.random.default_rng([seed, 9, i])
        colors = list(rng.permutation(list(LIP_COLORS))[:N_LIP])
        techs = list(rng.permutation(np.resize(list(LIP_TECHNIQUES), N_LIP)))
        rows.append({"face_id": f, "candidate_id": f"{f}_before", "slot": "before", "kind": "before"})
        for k, (c, t) in enumerate(zip(colors, techs, strict=True), 1):
            lo, hi = LIP_TECHNIQUES[t]
            inten = float(np.round(rng.uniform(lo, hi) / 0.05) * 0.05)
            hexc, tone, depth = LIP_COLORS[c]
            rows.append({"face_id": f, "candidate_id": f"{f}_L{k}", "slot": f"L{k}", "kind": "lip",
                         "technique": t, "color_id": c, "intensity": round(inten, 2), "saturation": 0.5,
                         "hex": hexc, "tone": tone, "depth": depth})
    return pd.DataFrame(rows)


def hair_plan(face_ids: list[str], genders: dict[str, str], seed: int = 0) -> pd.DataFrame:
    rows = []
    for i, f in enumerate(face_ids):
        rng = np.random.default_rng([seed, 10, i])
        rows.append({"face_id": f, "candidate_id": f"{f}_before", "slot": "before", "kind": "before"})
        for k, c in enumerate(rng.permutation(list(HAIR_COLORS))[:N_HAIR_COLOR], 1):
            hexc, tone, level = HAIR_COLORS[c]
            rows.append({"face_id": f, "candidate_id": f"{f}_HC{k}", "slot": f"HC{k}", "kind": "hair_color",
                         "color_id": c, "color_intensity": HAIR_COLOR_INTENSITY, "hex": hexc, "tone": tone,
                         "level": level})
        pool = [s for s, (g, _) in HAIR_STYLES.items() if g == genders[f]]
        for k, s in enumerate(rng.permutation(pool)[:N_HAIR_STYLE], 1):
            rows.append({"face_id": f, "candidate_id": f"{f}_HS{k}", "slot": f"HS{k}", "kind": "hair_style",
                         "style_id": s, "length": HAIR_STYLES[s][1]})
    return pd.DataFrame(rows)


def platform_spec(row: dict) -> tuple[str, dict]:
    """계획표 한 행 → (분야, 플랫폼 렌더 spec)."""
    if row["kind"] == "lip":
        return "lip", {"technique": row["technique"], "color_id": row["color_id"],
                       "intensity": float(row["intensity"]), "saturation": float(row["saturation"])}
    if row["kind"] == "hair_color":
        return "hair", {"color_id": row["color_id"], "color_intensity": float(row["color_intensity"])}
    if row["kind"] == "hair_style":
        return "hair", {"style_id": row["style_id"]}
    raise ValueError(row["kind"])


# ---------------------------------------------------------------- VLM 절대 평가 프롬프트 (04장 abs_v1과 같은 세 층)
# 속성(보이는 그대로) / 이미지 자연스러움(렌더 품질) / 어울림(스타일과 얼굴의 관계). 분야마다 속성 항목만 바꾼다.
DOMAIN_ATTRIBUTES = {
    "lip": {
        "depth": "색 진하기: 1 매우 연하다 … 5 매우 진하다",
        "warmth": "색 온도: 1 차가운 톤(푸른 기의 핑크·버건디), 3 중간, 5 따뜻한 톤(코랄·오렌지·브릭)",
        "vividness": "채도: 1 차분하고 탁하다 … 5 선명하다",
        "coverage": "채움: 1 입술 안쪽에만 색이 있다(그라데이션) … 5 입술 전체가 고르게 채워졌다",
        "edge": "경계: 1 입술 윤곽이 흐릿하다 … 5 입술 윤곽이 또렷하다",
    },
    "hair": {
        "length": "길이: 1 매우 짧다 … 5 매우 길다",
        "volume": "볼륨: 1 납작하다 … 5 풍성하다",
        "lightness": "밝기: 1 매우 어둡다 … 5 매우 밝다",
        "warmth": "색 온도: 1 차가운 톤(애쉬·회색), 3 중간, 5 따뜻한 톤(구리·골드·적갈색)",
        "bangs": "앞머리: 1 이마가 모두 드러난다 … 5 앞머리가 이마를 덮는다",
    },
}
DOMAIN_PROMPT_VERSION = {"lip": "lip_abs_v1", "hair": "hair_abs_v1"}
_ROLE = {"lip": ("입술 반영구 시술(립 블러시·틴트)", "입술", "입술 색·기법",
                 "피부톤, 이목구비 비율, 눈썹·머리카락 색"),
         "hair": ("헤어스타일·염색", "머리카락", "헤어스타일과 머리색",
                  "얼굴형, 이목구비 비율, 피부톤, 눈썹 색")}


def domain_prompt(domain: str) -> str:
    service, part, style, cues = _ROLE[domain]
    attrs = "\n".join(f"- {k} {v}" for k, v in DOMAIN_ATTRIBUTES[domain].items())
    return f"""당신은 {service} 상담을 돕는 평가자입니다.
사진은 한 사람의 정면 얼굴입니다. {part}은 실제 모습일 수도 있고, 시술 결과를 합성한 시뮬레이션일 수도 있습니다.

원칙
- 사람의 외모 자체를 평가하지 않습니다. {style}과 이 사람 얼굴의 관계만 평가합니다.
- 사진에 보이는 것만 근거로 판단합니다.

1. attributes: {part} 속성을 보이는 그대로 1~5로 기술합니다.
{attrs}
2. image_quality: {part} 부분 이미지의 자연스러움 (1~5). 1 합성 흔적이 뚜렷하다 … 5 실제 사진과 구분되지 않는다
3. reasons: 아래 fit 판단의 근거 1~3개. 짧은 한국어 문장
4. fit: 이 {style}이 이 사람의 얼굴({cues})과 얼마나 어울리는가 (1~7).
   1 전혀 어울리지 않는다, 4 보통, 7 매우 잘 어울린다. 이미지 자연스러움과 별개로 판단합니다.
"""


def domain_schema(domain: str) -> dict:
    l5 = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    attrs = list(DOMAIN_ATTRIBUTES[domain])
    return {"type": "object", "additionalProperties": False,
            "required": ["attributes", "image_quality", "reasons", "fit"],
            "properties": {"attributes": {"type": "object", "additionalProperties": False, "required": attrs,
                                          "properties": dict.fromkeys(attrs, l5)},
                           "image_quality": l5, "reasons": {"type": "array", "items": {"type": "string"}},
                           "fit": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6, 7]}}}


def domain_prompt_sha256(domain: str) -> str:
    blob = json.dumps({"prompt": domain_prompt(domain), "schema": domain_schema(domain)}, ensure_ascii=False,
                      sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def parse_domain(domain: str, text: str) -> dict:
    """응답 JSON → 평탄화 dict(속성 + image_quality + fit). 범위를 벗어나면 ValueError."""
    d = json.loads(text)
    out = {k: int(d["attributes"][k]) for k in DOMAIN_ATTRIBUTES[domain]}
    out["image_quality"], out["fit"] = int(d["image_quality"]), int(d["fit"])
    if not all(1 <= v <= 5 for k, v in out.items() if k != "fit") or not 1 <= out["fit"] <= 7:
        raise ValueError(f"범위 밖 값: {d}")
    return out


# ---------------------------------------------------------------- 09-3 얼굴 전체 조화 프롬프트
HARMONY_VERSION = "harmony_v1"
HARMONY_PROMPT = """당신은 눈썹·입술 반영구 시술과 헤어 컬러를 함께 상담하는 평가자입니다.
사진은 한 사람의 정면 얼굴입니다. 눈썹·입술·머리색은 실제 모습일 수도 있고, 시술 결과를 합성한 시뮬레이션일 수도 있습니다.

원칙
- 사람의 외모 자체를 평가하지 않습니다. 스타일(눈썹·입술·머리색)과 이 사람 얼굴의 관계만 평가합니다.
- 사진에 보이는 것만 근거로 판단합니다.

1. brow_fit: 눈썹 스타일이 이 얼굴과 얼마나 어울리는가 (1~7)
2. lip_fit: 입술 색·기법이 이 얼굴과 얼마나 어울리는가 (1~7)
3. hair_fit: 머리색이 이 얼굴과 얼마나 어울리는가 (1~7)
4. image_quality: 이미지 전체의 자연스러움 (1~5). 1 합성 흔적이 뚜렷하다 … 5 실제 사진과 구분되지 않는다
5. reasons: 아래 harmony 판단의 근거 1~3개. 짧은 한국어 문장
6. harmony: 눈썹·입술·머리색이 서로, 그리고 얼굴과 하나의 스타일로 조화를 이루는가 (1~7).
   1 전혀 조화롭지 않다, 4 보통, 7 매우 조화롭다. 부분별 어울림의 평균이 아니라 전체 인상으로 판단합니다.
"""
_L7 = {"type": "integer", "enum": [1, 2, 3, 4, 5, 6, 7]}
HARMONY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["brow_fit", "lip_fit", "hair_fit", "image_quality", "reasons", "harmony"],
    "properties": {"brow_fit": _L7, "lip_fit": _L7, "hair_fit": _L7,
                   "image_quality": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                   "reasons": {"type": "array", "items": {"type": "string"}}, "harmony": _L7},
}


def harmony_sha256() -> str:
    blob = json.dumps({"prompt": HARMONY_PROMPT, "schema": HARMONY_SCHEMA}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def parse_harmony(text: str) -> dict:
    d = json.loads(text)
    out = {k: int(d[k]) for k in ["brow_fit", "lip_fit", "hair_fit", "harmony", "image_quality"]}
    if not all(1 <= out[k] <= 7 for k in out) or out["image_quality"] > 5:
        raise ValueError(f"범위 밖 값: {d}")
    return out
