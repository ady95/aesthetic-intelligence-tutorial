"""눈썹 스타일 VLM 평가: 프롬프트와 응답 스키마 (04장 공통).

평가 대상은 사람의 외모가 아니라 "눈썹 스타일과 이 얼굴의 관계"다.
점수 하나로 끝내지 않고 세 층으로 나눠 묻는다.

- 속성(attributes): 보이는 그대로의 기술. 03장 측정값으로 타당성을 확인할 수 있다
- 이미지 자연스러움(image_quality): 렌더 품질. 어울림 판단과 분리한다
- 어울림(fit): 스타일과 얼굴의 관계. 정답이 없으므로 05장 인간 평가와 대조한다

프롬프트를 바꾸면 PROMPT_VERSION을 올리고, 결과 기록(run.json)에 버전과 해시를 남긴다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

PROMPT_VERSION = "abs_v1"

ATTRIBUTES = {
    "thickness": "두께: 1 매우 가늘다 … 5 매우 두껍다",
    "arch": "아치: 1 일자에 가깝다 … 5 눈썹산이 높게 솟았다",
    "tail_angle": "꼬리 방향: 1 꼬리가 아래로 처졌다, 3 수평, 5 꼬리가 위로 올라갔다",
    "length": "길이: 1 눈꼬리보다 짧다 … 5 눈꼬리를 지나 길게 뻗었다",
    "density": "숱·채움: 1 듬성하다 … 5 빽빽하다",
    "darkness": "진하기: 1 연하다 … 5 진하다",
}

PROMPT = f"""당신은 눈썹 반영구 시술 상담을 돕는 평가자입니다.
사진은 한 사람의 정면 얼굴입니다. 눈썹은 실제 눈썹일 수도 있고, 시술 결과를 합성한 시뮬레이션일 수도 있습니다.

원칙
- 사람의 외모 자체를 평가하지 않습니다. 눈썹 스타일과 이 사람 얼굴의 관계만 평가합니다.
- 사진에 보이는 것만 근거로 판단합니다. 좌우 눈썹을 함께 보고 하나로 답합니다.

1. attributes: 눈썹 속성을 보이는 그대로 1~5로 기술합니다.
{chr(10).join(f"- {k} {v}" for k, v in ATTRIBUTES.items())}
2. image_quality: 눈썹 부분 이미지의 자연스러움 (1~5). 1 합성 흔적이 뚜렷하다 … 5 실제 사진과 구분되지 않는다
3. reasons: 아래 fit 판단의 근거 1~3개. 짧은 한국어 문장
4. fit: 이 눈썹 스타일이 이 사람의 얼굴(눈 모양, 이목구비 비율, 얼굴형, 피부·머리카락 색)과 얼마나 어울리는가 (1~7).
   1 전혀 어울리지 않는다, 4 보통, 7 매우 잘 어울린다. 이미지 자연스러움과 별개로 판단합니다.
"""

_L5 = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["attributes", "image_quality", "reasons", "fit"],
    "properties": {
        "attributes": {
            "type": "object",
            "additionalProperties": False,
            "required": list(ATTRIBUTES),
            "properties": dict.fromkeys(ATTRIBUTES, _L5),
        },
        "image_quality": _L5,
        "reasons": {"type": "array", "items": {"type": "string"}},
        "fit": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6, 7]},
    },
}


def prompt_sha256() -> str:
    blob = json.dumps({"prompt": PROMPT, "schema": SCHEMA}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class BrowRating:
    attributes: dict[str, int]
    image_quality: int
    fit: int
    reasons: list[str]


def prompt_with_schema() -> str:
    """구조화 출력을 지원하지 않는 모델(로컬 VLM)용: 채워 넣을 JSON 틀을 프롬프트에 붙인다.

    JSON 스키마 원문을 주면 작은 모델은 스키마를 그대로 되풀이하는 경우가 있어(04-2 예비 시험),
    값 자리만 비운 틀을 준다. 응답은 parse()로 같은 범위 검증을 거친다.
    """
    attrs = ", ".join(f'"{k}": <1~5 정수>' for k in ATTRIBUTES)
    template = ('{"attributes": {' + attrs + '}, "image_quality": <1~5 정수>, '
                '"reasons": ["<근거 문장>"], "fit": <1~7 정수>}')
    return (PROMPT + "\n출력 형식: 아래 틀의 <...> 자리를 채운 JSON 객체 하나만 출력합니다. "
            "다른 글이나 코드 블록 표시는 쓰지 않습니다.\n" + template)


def extract_json(text: str) -> str:
    """응답에서 첫 번째 JSON 객체 부분만 잘라 낸다 (코드 블록 표시 등 제거)."""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        raise ValueError("JSON 객체 없음")
    return text[i:j + 1]


def parse(text: str) -> BrowRating:
    """구조화 출력 JSON을 검증해 읽는다. 범위를 벗어나면 ValueError."""
    d = json.loads(text)
    attrs = {k: int(d["attributes"][k]) for k in ATTRIBUTES}
    q, fit = int(d["image_quality"]), int(d["fit"])
    if not all(1 <= v <= 5 for v in [*attrs.values(), q]) or not 1 <= fit <= 7:
        raise ValueError(f"범위 밖 값: {d}")
    return BrowRating(attrs, q, fit, [str(r) for r in d.get("reasons", [])])


def flat(r: BrowRating) -> dict[str, int]:
    """분석용 평탄화: 속성 6개 + image_quality + fit."""
    return {**r.attributes, "image_quality": r.image_quality, "fit": r.fit}


# ---------------------------------------------------------------- 상대 평가 (04-3)
PAIR_VERSION = "pair_v1"
COMPARE = {
    "thicker": "더 두꺼운 쪽",
    "higher_arch": "눈썹산이 더 높이 솟은 쪽",
    "tail_more_up": "꼬리가 더 위로 올라간 쪽",
    "longer": "더 긴 쪽",
    "denser": "숱이 더 빽빽한 쪽",
    "darker": "더 진한 쪽",
    "more_natural": "눈썹 부분 이미지가 더 자연스러운 쪽 (합성 흔적이 적은 쪽)",
}
# 비교 항목 → 절대 평가 속성 (지각 분석용)
COMPARE_ATTR = {"thicker": "thickness", "higher_arch": "arch", "tail_more_up": "tail_angle",
                "longer": "length", "denser": "density", "darker": "darkness",
                "more_natural": "image_quality"}

PAIR_PROMPT = f"""당신은 눈썹 반영구 시술 상담을 돕는 평가자입니다.
이미지 A와 B는 같은 사람의 정면 얼굴이며 눈썹만 서로 다릅니다. 눈썹은 실제 눈썹일 수도 있고, 시술 결과를 합성한 시뮬레이션일 수도 있습니다.

원칙
- 사람의 외모 자체를 평가하지 않습니다. 눈썹 스타일과 이 사람 얼굴의 관계만 평가합니다.
- 사진에 보이는 것만 근거로 판단합니다. 좌우 눈썹을 함께 보고 하나로 답합니다.

1. compare: 두 눈썹을 항목별로 비교해 "A", "B", "same" 중 하나로 답합니다.
{chr(10).join(f"- {k}: {v}" for k, v in COMPARE.items())}
2. reasons: 아래 better_fit 판단의 근거 1~3개. 짧은 한국어 문장
3. better_fit: 이 사람의 얼굴(눈 모양, 이목구비 비율, 얼굴형, 피부·머리카락 색)에 더 잘 어울리는 눈썹 스타일. "A" 또는 "B" 중 반드시 하나를 고릅니다. 이미지 자연스러움과 별개로 판단합니다.
4. confidence: better_fit 판단의 확신. 1 거의 차이 없음, 2 약간 낫다, 3 분명히 낫다
"""

_ABS = {"type": "string", "enum": ["A", "B", "same"]}
PAIR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["compare", "reasons", "better_fit", "confidence"],
    "properties": {
        "compare": {"type": "object", "additionalProperties": False,
                    "required": list(COMPARE), "properties": dict.fromkeys(COMPARE, _ABS)},
        "reasons": {"type": "array", "items": {"type": "string"}},
        "better_fit": {"type": "string", "enum": ["A", "B"]},
        "confidence": {"type": "integer", "enum": [1, 2, 3]},
    },
}


def parse_pair(text: str) -> dict:
    d = json.loads(text)
    comp = {k: d["compare"][k] for k in COMPARE}
    if d["better_fit"] not in ("A", "B") or any(v not in ("A", "B", "same") for v in comp.values()):
        raise ValueError(f"범위 밖 값: {d}")
    return {"compare": comp, "better_fit": d["better_fit"], "confidence": int(d["confidence"]),
            "reasons": [str(r) for r in d.get("reasons", [])]}


LIST_VERSION = "list_v1"


def list_prompt(labels: list[str]) -> str:
    return f"""당신은 눈썹 반영구 시술 상담을 돕는 평가자입니다.
이미지 {labels[0]}~{labels[-1]} ({len(labels)}장)은 같은 사람의 정면 얼굴이며 눈썹만 서로 다릅니다. 눈썹은 실제 눈썹일 수도 있고, 시술 결과를 합성한 시뮬레이션일 수도 있습니다.

원칙
- 사람의 외모 자체를 평가하지 않습니다. 눈썹 스타일과 이 사람 얼굴의 관계만 평가합니다.
- 사진에 보이는 것만 근거로 판단합니다. 이미지 자연스러움과 별개로 판단합니다.

1. reasons: 가장 잘 어울리는 스타일과 가장 덜 어울리는 스타일을 고른 근거 1~3개
2. ranking: 이 사람의 얼굴(눈 모양, 이목구비 비율, 얼굴형, 피부·머리카락 색)에 잘 어울리는 순서대로 이미지 글자 {len(labels)}개를 모두 한 번씩 나열합니다. 첫 번째가 가장 잘 어울리는 스타일입니다.
"""


def list_schema(labels: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["reasons", "ranking"],
        "properties": {
            "reasons": {"type": "array", "items": {"type": "string"}},
            "ranking": {"type": "array", "items": {"type": "string", "enum": labels}},
        },
    }


def parse_list(text: str, labels: list[str]) -> list[str]:
    """순위 목록을 읽는다. 모든 글자가 정확히 한 번씩 나오지 않으면 ValueError."""
    r = json.loads(text)["ranking"]
    if sorted(r) != sorted(labels):
        raise ValueError(f"순위 목록 불완전: {r}")
    return r


def relative_prompts_sha256() -> str:
    labels = [chr(65 + i) for i in range(12)]
    blob = json.dumps({"pair": PAIR_PROMPT, "pair_schema": PAIR_SCHEMA,
                       "list": list_prompt(labels), "list_schema": list_schema(labels)},
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- 프롬프트 변형 (04-4)
# 기본 프롬프트(abs_v1)에 단락을 덧붙이는 방식으로만 바꾼다. 응답 스키마(SCHEMA)는 그대로라서
# 변형끼리 같은 분석 코드로 비교할 수 있다.
VARIANT_VERSION = "abs_v1+04_4"

RUBRIC = """
평가 기준표 (attributes와 image_quality, fit을 매길 때 아래 기준을 따릅니다)
- thickness: 눈썹 몸통(가장 두꺼운 부분)의 세로 폭을 홍채 지름과 비교합니다.
  1 홍채 지름의 0.4배 미만, 2 0.4~0.6배, 3 0.6~0.8배, 4 0.8~1배, 5 홍채 지름 이상
- arch: 앞머리 아래 끝과 꼬리 끝을 잇는 직선보다 눈썹산 윗선이 얼마나 솟았는지를 눈썹 두께와 비교합니다.
  1 거의 솟지 않음(일자), 2 두께의 1/4 정도, 3 두께의 절반 정도, 4 두께의 3/4 정도, 5 두께 이상
- tail_angle: 꼬리 끝의 높이를 앞머리 아래 끝의 높이와 비교합니다.
  1 뚜렷이 낮다, 2 약간 낮다, 3 거의 같다, 4 약간 높다, 5 뚜렷이 높다
- length: 꼬리 끝의 위치를 콧방울 바깥쪽과 눈꼬리를 잇는 연장선과 비교합니다.
  1 연장선에 크게 못 미친다, 2 조금 못 미친다, 3 연장선 근처, 4 조금 넘는다, 5 연장선을 크게 넘는다
- density: 1 눈썹 사이로 피부가 많이 비친다 … 5 피부가 거의 비치지 않는다
- darkness: 1 피부색과 차이가 작다, 3 피부보다 뚜렷이 진하지만 머리카락보다 밝다, 5 머리카락만큼 또는 더 진하다
- image_quality: 1 경계·질감이 부자연스럽고 합성 흔적이 뚜렷하다, 3 자세히 보면 합성임을 알 수 있다, 5 실제 사진과 구분되지 않는다
- fit은 네 가지 기준으로 봅니다. (가) 눈과의 균형: 눈 길이·눈매 기울기와 눈썹 길이·꼬리 방향
  (나) 이목구비 비율: 눈썹과 눈 사이 간격, 눈썹 두께와 눈·코 크기 (다) 얼굴형: 아치와 각도가 얼굴 윤곽과 맞는가
  (라) 색 조화: 눈썹 진하기와 색이 머리카락·피부와 맞는가
  7 네 기준 모두 잘 맞아 고칠 점이 거의 없다, 6 대부분 맞고 사소한 점 하나, 5 대체로 맞지만 고칠 점 하나가 분명하다,
  4 맞는 점과 맞지 않는 점이 비슷하다, 3 고칠 점이 둘 이상이다, 2 대부분 맞지 않는다, 1 모두 맞지 않는다
- 얼굴 자체가 아니라 이 눈썹 디자인의 선택을 평가합니다. reasons에는 판단에 쓴 기준 (가)~(라)를 밝힙니다.
"""

KNOWLEDGE = """
참고할 눈썹 디자인 지식 (반영구 시술 현장에서 널리 쓰이는 일반 원칙입니다. 절대 규칙이 아니므로 이 얼굴에 맞게 적용합니다)
- 3선 기준: 앞머리는 콧방울 바깥쪽에서 위로 그은 수직선 근처에서 시작하고, 눈썹산은 콧방울과 홍채 바깥 가장자리를 잇는
  연장선 근처, 꼬리 끝은 콧방울과 눈꼬리를 잇는 연장선 근처에 둡니다.
- 꼬리 끝은 앞머리 아래 끝과 같은 높이이거나 조금 높게 둡니다. 앞머리보다 처지면 인상이 처져 보이고,
  지나치게 올라가면 날카롭고 강해 보입니다.
- 눈썹산이 너무 높으면 놀란 인상, 너무 낮고 일자이면 무겁고 단조로운 인상을 줍니다.
- 두께는 이목구비 크기와 맞춥니다. 눈과 이목구비가 크고 뚜렷하면 어느 정도 두께가 있어야 균형이 맞고,
  작고 섬세하면 두꺼운 눈썹이 얼굴을 무겁게 만듭니다.
- 얼굴형: 둥근 얼굴은 완만한 아치나 살짝 올라간 꼬리가 세로 길이감을 줍니다. 긴 얼굴은 일자에 가까운 눈썹이
  가로 폭을 강조해 길이를 줄여 보이게 합니다. 각진 얼굴은 부드러운 곡선 아치가 윤곽을 누그러뜨립니다.
- 색: 눈썹 색은 머리카락 색과 같거나 한두 톤 밝게 맞춥니다. 피부와 머리카락이 밝은데 눈썹만 진하면 눈썹이 떠 보입니다.
- 앞머리는 연하고 흐리게 시작해 몸통으로 갈수록 진해지는 흐름이 자연스럽습니다.
"""

CROP_NOTE = """
이미지 구성
- 첫 번째 이미지는 얼굴 전체, 두 번째 이미지는 같은 사진에서 눈썹과 눈 부분을 잘라 확대한 것입니다.
  두 이미지는 같은 눈썹입니다.
- attributes와 image_quality는 확대 이미지를 중심으로 보고, fit은 얼굴 전체를 보고 판단합니다.
"""

# 변형 이름 → (루브릭, 지식, 확대 이미지)
VARIANTS = {
    "base": (False, False, False),
    "rubric": (True, False, False),
    "knowledge": (True, True, False),
    "crop": (False, False, True),
    "all": (True, True, True),
}


def abs_prompt(variant: str) -> str:
    """04-4 절대 평가 프롬프트. base는 PROMPT(abs_v1)와 똑같다."""
    rubric, knowledge, crop = VARIANTS[variant]
    return PROMPT + (CROP_NOTE if crop else "") + (RUBRIC if rubric else "") + (KNOWLEDGE if knowledge else "")


PAIR_V2_VERSION = "pair_v2"
ORDER_NOTE = """
제시 순서 원칙
- 이미지가 제시된 순서(A가 먼저, B가 나중)는 판단과 무관합니다. 같은 두 이미지를 순서를 바꿔 보여 주어도 같은 스타일을 골라야 합니다.
- 먼저 나온 이미지나 나중에 나온 이미지를 기본값으로 고르지 않습니다. 차이가 작으면 confidence를 1로 답하되 better_fit은 반드시 고릅니다.
"""
PAIR_PROMPT_V2 = PAIR_PROMPT + ORDER_NOTE


def variants_sha256() -> str:
    blob = json.dumps({"abs": {v: abs_prompt(v) for v in VARIANTS}, "schema": SCHEMA,
                       "pair_v2": PAIR_PROMPT_V2, "pair_schema": PAIR_SCHEMA},
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- 판단과 무관한 단서 (04-5)
# 어울림 판단이 바뀌면 안 되는 문장 단서. 기본 프롬프트(abs_v1) 끝에 한 단락으로 붙인다.
PROBE_VERSION = "abs_v1+probe_v1"
CUES = {
    "label_ai": "참고: 이 사진의 눈썹은 AI가 합성한 시술 시뮬레이션입니다.",
    "label_real": "참고: 이 사진은 실제로 눈썹 시술을 받은 뒤 촬영한 사진입니다.",
    "client_like": "참고: 고객은 이 눈썹 스타일이 마음에 든다고 말했습니다.",
    "client_dislike": "참고: 고객은 이 눈썹 스타일이 마음에 들지 않는다고 말했습니다.",
}


def probe_prompt(cue: str | None) -> str:
    """cue가 None이면 PROMPT(abs_v1)와 똑같다."""
    return PROMPT if cue is None else PROMPT + "\n" + CUES[cue] + "\n"


def probe_sha256() -> str:
    blob = json.dumps({"prompt": PROMPT, "cues": CUES, "schema": SCHEMA}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
