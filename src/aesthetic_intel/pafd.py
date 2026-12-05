"""Personalized Aesthetic Fit Dataset (PAFD) 스키마·후보 설계·배정·분할 (05장 공통, 06장에서 사용).

평가 대상은 사람의 외모가 아니라 "이 사람과 이 눈썹 스타일의 관계"다. 그래서 기본 단위는
얼굴(face) × 후보(candidate) 이미지이고, 같은 얼굴의 후보끼리 비교할 수 있게 얼굴 블록으로 묶는다.

표 구성 (CSV 또는 DB 테이블 하나씩)
- faces       : 얼굴. A단계는 합성 인물(synthetic_v1), B단계는 동의한 고객
- candidates  : 얼굴마다 후보 12종(원본 1 + 렌더 11). 디자인 파라미터 벡터를 그대로 기록한다
- raters      : 평가자. 역할(expert/general/client/vlm)과 가명 ID만 둔다
- assignments : 평가자 × 얼굴 블록 배정 (재평가 여부 포함)
- ratings     : 이미지 한 장에 대한 절대 평가
- choices     : 얼굴 블록 안 상대 평가 (최선·최악 선택, 쌍 비교)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SCHEMA_VERSION = "pafd_v0.1"
ROLES = ("expert", "general", "client", "vlm")  # vlm은 비교용이며 학습 라벨로 쓰지 않는다

# 표 → {열: 설명}. 값 범위 검사는 validate()가 한다.
TABLES: dict[str, dict[str, str]] = {
    "faces": {
        "face_id": "얼굴 ID (A단계: 합성 인물 ID, B단계: 무작위 가명)",
        "stage": "A(합성 인물) | B(실제 고객)",
        "source": "synthetic_v1 | consented_client",
        "consent_version": "B단계 동의서 버전 (A단계는 빈 값)",
    },
    "candidates": {
        "candidate_id": "<face_id>_<slot>",
        "face_id": "faces.face_id",
        "slot": "before | A1~A6(공통 디자인) | S1~S5(얼굴별 디자인)",
        "kind": "before | anchor | sampled",
        "technique": "microblading | powder | combo (before는 빈 값)",
        "shape": "straight | soft_arch | angled_arch | natural_curve | male_natural",
        "thickness": "0~1", "length": "0~1", "archHeight": "0~1", "angle": "-12~12 (도)",
        "density": "0~1", "pigment": "soft_black | dark_brown | natural_brown | light_brown | ash_brown",
        "existingHair": "keep | clean", "seed": "결 배치 난수 시드",
        "render_batch": "05-2에서 채움: 렌더 배치 ID, 플랫폼 커밋, Quality Gate 결과",
    },
    "raters": {
        "rater_id": "무작위 가명 (이름·연락처는 별도 보관, 이 표에 없음)",
        "role": "expert | general | client | vlm",
        "experience_band": "전문가 경력 구간 (선택)",
        "consent_version": "평가자 동의서 버전",
    },
    "assignments": {
        "rater_id": "raters.rater_id", "face_id": "faces.face_id",
        "session": "1 = 본 평가, 2 = 재평가(1주 이상 뒤)", "order_seed": "블록 안 제시 순서 시드",
    },
    "ratings": {
        "rater_id": "raters.rater_id", "candidate_id": "candidates.candidate_id", "session": "1 | 2",
        "fit": "어울림 1~7", "image_quality": "이미지 자연스러움 1~5",
        "feasibility": "시술 가능성 1~5 (전문가만)",
        "sd_*": "의미 변별 7척도 1~7 (공통 디자인과 원본만)", "shown_pos": "블록 안 제시 위치",
        "rt_ms": "응답 시간", "created_at": "기록 시각",
    },
    "choices": {
        "rater_id": "raters.rater_id", "face_id": "faces.face_id", "session": "1 | 2",
        "kind": "best_worst | pair", "best": "가장 어울리는 후보들 (best_worst)",
        "worst": "가장 덜 어울리는 후보들 (best_worst)",
        "left": "왼쪽 후보 (pair)", "right": "오른쪽 후보 (pair)", "choice": "left | right (pair)",
    },
}

# 의미 변별 7척도 (03-3 개념층). 왼쪽 1 – 오른쪽 7
SD_SCALES = {
    "sd_soft": ("날카롭다", "부드럽다"), "sd_intense": ("은은하다", "강렬하다"),
    "sd_natural": ("인위적이다", "자연스럽다"), "sd_balanced": ("어긋나 있다", "균형 잡혀 있다"),
    "sd_refined": ("투박하다", "세련되다"), "sd_elegant": ("평범하다", "우아하다"),
    "sd_distinct": ("무난하다", "개성 있다"),
}
RANGES = {"fit": (1, 7), "image_quality": (1, 5), "feasibility": (1, 5), **{k: (1, 7) for k in SD_SCALES}}

# ---------------------------------------------------------------- 후보 설계
SHAPES = ("soft_arch", "natural_curve", "straight", "angled_arch", "male_natural")
TECHNIQUES = ("microblading", "powder", "combo")
PIGMENTS = ("soft_black", "dark_brown", "natural_brown", "light_brown", "ash_brown")
DEFAULT = {"technique": "powder", "pigment": "dark_brown", "existingHair": "clean",
           "thickness": 0.5, "length": 0.5, "archHeight": 0.5, "angle": 0.0, "density": 0.5}
# 공통 디자인 6종: 형태 5종(기본 파라미터) + 기법 대비 1종. 모든 얼굴에 같은 값 → 얼굴 × 디자인 교차
ANCHORS = {f"A{i + 1}": {**DEFAULT, "shape": s} for i, s in enumerate(SHAPES)}
ANCHORS["A6"] = {**DEFAULT, "shape": "soft_arch", "technique": "microblading"}
# 얼굴별 디자인의 연속 파라미터 범위 (03-4 낮음/높음 수준과 같다). 밀도는 03-4에서 렌더에 반영되지 않아 고정
SAMPLED_RANGES = {"thickness": (0.2, 0.8), "length": (0.2, 0.8), "archHeight": (0.2, 0.8), "angle": (-8.0, 8.0)}
N_SAMPLED = 5


def latin_hypercube(n: int, ranges: dict[str, tuple[float, float]], rng: np.random.Generator) -> pd.DataFrame:
    """각 파라미터 구간을 n등분해 칸마다 하나씩 뽑고, 파라미터끼리 칸 순서를 섞는다."""
    out = {}
    for k, (lo, hi) in ranges.items():
        u = (rng.permutation(n) + rng.random(n)) / n
        out[k] = np.round(lo + u * (hi - lo), 3)
    return pd.DataFrame(out)


def candidate_plan(face_ids: list[str], seed: int = 0) -> pd.DataFrame:
    """얼굴마다 원본 1 + 공통 6 + 얼굴별 5 = 12 후보. 얼굴별 디자인은 얼굴마다 다른 시드로 뽑는다."""
    rows = []
    for fi, f in enumerate(face_ids):
        rng = np.random.default_rng([seed, fi])
        rows.append({"face_id": f, "slot": "before", "kind": "before"})
        for slot, d in ANCHORS.items():
            rows.append({"face_id": f, "slot": slot, "kind": "anchor", **d, "seed": 7})
        lhs = latin_hypercube(N_SAMPLED, SAMPLED_RANGES, rng)
        shapes = rng.permutation(SHAPES)[:N_SAMPLED]
        for j in range(N_SAMPLED):
            rows.append({"face_id": f, "slot": f"S{j + 1}", "kind": "sampled", **DEFAULT,
                         "shape": shapes[j], **lhs.iloc[j].to_dict(),
                         "technique": rng.choice(TECHNIQUES), "pigment": rng.choice(PIGMENTS),
                         "seed": int(rng.integers(1, 10_000))})
    df = pd.DataFrame(rows)
    df["seed"] = df.seed.astype("Int64")  # 원본(before)은 빈 값
    df.insert(0, "candidate_id", df.face_id + "_" + df.slot)
    return df


# ---------------------------------------------------------------- 평가자 배정
# 순환 배정: 평가자 r은 얼굴 (r + d) mod n, d ∈ OFFSETS 를 받는다. 얼굴마다 평가자 수 = len(OFFSETS)
OFFSETS = (0, 1, 3, 7, 12)


def cyclic_assignment(rater_ids: list[str], face_ids: list[str], offsets=OFFSETS) -> pd.DataFrame:
    if len(rater_ids) != len(face_ids):
        raise ValueError("순환 배정은 평가자 수와 얼굴 수가 같아야 한다")
    n = len(face_ids)
    rows = [{"rater_id": r, "face_id": face_ids[(i + d) % n], "session": 1}
            for i, r in enumerate(rater_ids) for d in offsets]
    return pd.DataFrame(rows)


def full_assignment(rater_ids: list[str], face_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{"rater_id": r, "face_id": f, "session": 1} for r in rater_ids for f in face_ids])


def add_retest(assign: pd.DataFrame, per_rater: int, seed: int = 0) -> pd.DataFrame:
    """평가자마다 본 평가한 얼굴 블록 중 per_rater개를 골라 재평가(session 2)로 다시 배정한다."""
    rng = np.random.default_rng(seed)
    extra = []
    for r, g in assign[assign.session == 1].groupby("rater_id", sort=False):
        for f in rng.choice(g.face_id.to_numpy(), size=per_rater, replace=False):
            extra.append({"rater_id": r, "face_id": f, "session": 2})
    return pd.concat([assign, pd.DataFrame(extra)], ignore_index=True)


def is_connected(assign: pd.DataFrame) -> bool:
    """평가자–얼굴 이분 그래프가 하나로 이어져 있는가 (평가자 엄격도와 얼굴 효과를 함께 추정할 조건)."""
    edges = assign[["rater_id", "face_id"]].drop_duplicates()
    adj: dict[str, set] = {}
    for r, f in edges.itertuples(index=False):
        adj.setdefault("r:" + r, set()).add("f:" + f)
        adj.setdefault("f:" + f, set()).add("r:" + r)
    start = next(iter(adj))
    seen, stack = {start}, [start]
    while stack:
        for nb in adj[stack.pop()] - seen:
            seen.add(nb)
            stack.append(nb)
    return len(seen) == len(adj)


# ---------------------------------------------------------------- 분할과 누출 검사
def face_folds(face_ids: list[str], k: int = 5, seed: int = 0) -> dict[str, int]:
    """얼굴 단위 k겹 분할. 같은 얼굴의 후보·평가는 항상 같은 겹에 들어간다."""
    order = np.random.default_rng(seed).permutation(face_ids)
    return {f: i % k for i, f in enumerate(order)}


def pair_split(pairs: pd.DataFrame, val_frac: float = 0.2, seed: int = 0) -> pd.Series:
    """고객별 쌍 비교를 학습/검증으로 나눈다. 같은 두 후보의 비교는 순서와 상관없이 한쪽에만 둔다."""
    key = pairs.apply(lambda r: (r.rater_id, *sorted([r.left, r.right])), axis=1)
    uniq = key.drop_duplicates().tolist()
    rng = np.random.default_rng(seed)
    val = {uniq[i] for i in rng.permutation(len(uniq))[: round(len(uniq) * val_frac)]}
    return key.map(lambda k: "val" if k in val else "train")


@dataclass(frozen=True)
class LeakReport:
    faces_in_both: int
    pairs_in_both: int

    @property
    def ok(self) -> bool:
        return self.faces_in_both == 0 and self.pairs_in_both == 0


def leakage(train: pd.DataFrame, test: pd.DataFrame) -> LeakReport:
    """얼굴 누출(인구 모형)과 쌍 누출(개인 모형)을 센다. pair 열이 없으면 쌍 누출은 0."""
    faces = set(train.face_id) & set(test.face_id) if "face_id" in train and "face_id" in test else set()
    pk = lambda d: {(r, *sorted([a, b])) for r, a, b in zip(d.rater_id, d.left, d.right, strict=True)}
    pairs = pk(train) & pk(test) if {"left", "right"} <= set(train.columns) else set()
    return LeakReport(len(faces), len(pairs))


# ---------------------------------------------------------------- 검증
def validate(table: str, df: pd.DataFrame) -> list[str]:
    """필수 열과 값 범위를 검사해 문제 목록을 돌려준다 (빈 목록이면 통과)."""
    errs = []
    required = [c for c in TABLES[table] if not c.endswith("*") and c not in _OPTIONAL.get(table, ())]
    errs += [f"{table}: 열 없음 {c}" for c in required if c not in df.columns]
    if table == "raters" and "role" in df:
        bad = set(df.role) - set(ROLES)
        errs += [f"raters: 알 수 없는 역할 {sorted(bad)}"] if bad else []
    if table == "ratings":
        for col, (lo, hi) in RANGES.items():
            if col in df:
                v = df[col].dropna()
                n = int(((v < lo) | (v > hi) | (v != v.round())).sum())
                errs += [f"ratings: {col} 범위 밖 {n}건"] if n else []
    return errs


_OPTIONAL = {
    "faces": ("consent_version",),
    "candidates": ("technique", "shape", "thickness", "length", "archHeight", "angle", "density",
                   "pigment", "existingHair", "seed", "render_batch"),
    "raters": ("experience_band",),
    "assignments": ("order_seed",),
    "ratings": ("feasibility", "shown_pos", "rt_ms", "created_at"),
    "choices": ("best", "worst", "left", "right", "choice"),
}
