"""08장 Aesthetic Intelligence Engine v0.1 (연구용).

구조 (08-1)
  입력층 : 후보 설계값(05-1), 렌더 측정값(05-2 seg_*), 얼굴 측정(03-1·03-2), VLM 응답(08-2), 고객 문진·쌍 비교
  엔진층 : G 형태 조화(온톨로지 규칙) · S 집단 선호 · E 전문가 · P 고객 본인 평가 · I 목표 적합도 · V VLM 어울림
  결합층 : 점수 = 공통 가중치 · 특성 + 고객별 후보 보정 b (로지스틱 쌍 비교 모형, 06-2·06-3)
           특성 블록: X 디자인 특성, XG 디자인 × 얼굴 기하, 엔진값(얼굴 안 z)
  불확실성: 공통 가중치의 사후 공분산(라플라스) + b의 사후 분산 + 값이 없는 엔진의 몫(가중치²)
  검증층 : 품질·실현 가능성 게이트 → fail은 순위에서 빼고, flag는 순위에 두되 표시
  설명층 : 점수(얼굴 안 평균 기준) = Σ 블록 기여 + b 기여. 합이 점수와 정확히 같다(가법성, 07-5)

엔진값이 없으면(사람 평가 미수집, 측정 실패) 그 칸은 0(얼굴 안 평균)으로 두고 불확실성에 더한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aesthetic_intel import ontology as on
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.config import DATA_DIR, RESULTS_DIR
from aesthetic_intel.synthetic import load_faces

VERSION = "aie_v0.1"
RENDER_BATCH = DATA_DIR / "renders" / "05_2_20261205_224555"
ENGINES = ("G", "S", "E", "P", "I", "V")
KO = {"X": "디자인 특성", "XG": "디자인 × 얼굴 기하", "G": "형태 조화(온톨로지 규칙)", "S": "집단 선호",
      "E": "전문가 평가", "P": "고객 본인 평가", "I": "목표 적합도", "V": "VLM 어울림", "b": "고객 쌍 비교 보정"}
XG_NAMES = [f"{k}*{g}" for k in pf.CONT for g in pf.GEOM]
LIMITS = {"thickness": (0, 1), "length": (0, 1), "archHeight": (0, 1), "density": (0, 1), "angle": (-12, 12)}
BFS_PRIOR = {"G": 0.20, "S": 0.15, "E": 0.25, "P": 0.25, "I": 0.15}  # 01-5·06-1 Beauty Fit Score (검증 전 가설)


def face_ids() -> list[str]:
    return [f.face_id for f in load_faces()]


def latest(pattern: str):
    runs = sorted(RESULTS_DIR.glob(pattern))
    if not runs:
        raise FileNotFoundError(f"결과 없음: {pattern}")
    return runs[-1]


# ---------------------------------------------------------------- 실제 입력 (A단계: 합성 인물 30명)
def render_table() -> pd.DataFrame:
    """05-2 렌더 검사 결과(렌더 360장: 후보 330 + A1 재렌더 30) → candidate_id 색인."""
    return pd.read_csv(latest("*_05_2_render_check_*") / "renders.csv").set_index("candidate_id")


def face_table() -> pd.DataFrame:
    """03-2 원본 얼굴 측정값 (온톨로지 z 기준, 원본 눈썹 측정 포함)."""
    d = pd.read_csv(latest("*_03_2_shape_color_*") / "features.csv")
    return d[d.variant == "original"].set_index("face_id")


def plan(faces: list[str] | None = None) -> pd.DataFrame:
    return pafd.candidate_plan(faces or face_ids(), seed=0)


def design_dict(row: pd.Series) -> dict:
    if row.slot == "before":
        return {}
    return {k: row[k] for k in ("thickness", "length", "archHeight", "angle", "density", "shape", "technique",
                                "pigment") if pd.notna(row[k])}


def reasoner(F: pd.DataFrame | None = None, onto: dict | None = None) -> on.Reasoner:
    onto = onto or on.load()
    F = face_table() if F is None else F
    cols = sorted({f["source"]["field"] for f in onto["features"] if f["source"]["field"] in F.columns})
    return on.Reasoner(onto, on.Reference.from_frame(F, cols))


def ontology_scores(rs: on.Reasoner, P: pd.DataFrame, R: pd.DataFrame, F: pd.DataFrame,
                    statuses: set[str] | None = None) -> tuple[pd.Series, dict[str, list[dict]]]:
    """G 원점수(규칙 기여 합)와 규칙 발화 기록. 원본은 규칙이 평가하지 않으므로 NaN."""
    statuses = on.USABLE["research"] if statuses is None else statuses
    g, fires = {}, {}
    for _, row in P.iterrows():
        cid = row.candidate_id
        if row.slot == "before":
            g[cid], fires[cid] = np.nan, []
            continue
        meas = R.loc[cid].to_dict() if cid in R.index else {}
        fi = rs.evaluate(on.Case(face=F.loc[row.face_id].to_dict(), design=design_dict(row), measured=meas),
                         statuses=statuses)
        g[cid], fires[cid] = rs.score(fi), fi
    return pd.Series(g, name="G"), fires


def measured_intensity(P: pd.DataFrame, R: pd.DataFrame, F: pd.DataFrame) -> pd.Series:
    """강도 = z(두께) + 0.5 z(산 높이). z 기준은 렌더 330장(재렌더 제외), 원본은 03-2 원본 눈썹 측정값."""
    ref = R[~R.index.str.endswith("r")]
    mu = {c: ref[c].mean() for c in ("seg_thickness", "seg_arch_height")}
    sd = {c: ref[c].std(ddof=1) for c in ("seg_thickness", "seg_arch_height")}

    def val(src) -> float:
        return (src["seg_thickness"] - mu["seg_thickness"]) / sd["seg_thickness"] + \
            0.5 * (src["seg_arch_height"] - mu["seg_arch_height"]) / sd["seg_arch_height"]

    out = {}
    for _, row in P.iterrows():
        cid = row.candidate_id
        out[cid] = val(F.loc[row.face_id]) if row.slot == "before" else val(R.loc[cid])
    for cid in R.index[R.index.str.endswith("r")]:  # 재렌더도 계산해 둔다 (08-2 렌더 잡음)
        out[cid] = val(R.loc[cid])
    return pd.Series(out, name="intensity", dtype=float)


def goal_fit(intensity: np.ndarray, goal: int) -> np.ndarray:
    """I 원점수: 강도와 고객 목표(0 은은함 … 4 또렷함 → -2 … +2)의 거리 제곱의 음수. NaN 유지."""
    return -(np.asarray(intensity, float) - (goal - 2)) ** 2


# ---------------------------------------------------------------- 품질·실현 가능성 게이트
@dataclass(frozen=True)
class GateResult:
    status: str               # pass | flag | fail
    reasons: tuple[str, ...]


def gate(design: dict, render: dict | None, vlm_quality: float | None = None) -> GateResult:
    """원본(design 비어 있음)은 렌더가 없으므로 실현 가능성만 통과로 본다.
    fail: 설계값 범위 밖, 범주값 미지원, 렌더 Gate 미통과 / flag: 눈썹 측정 실패, 플랫폼 경고, VLM 자연스러움 ≤ 2."""
    fail, flag = [], []
    for k, (lo, hi) in LIMITS.items():
        if k in design and not lo <= float(design[k]) <= hi:
            fail.append(f"{k} 범위 밖 ({design[k]})")
    for k, allowed in (("shape", pafd.SHAPES), ("technique", pafd.TECHNIQUES), ("pigment", pafd.PIGMENTS)):
        if k in design and design[k] not in allowed:
            fail.append(f"{k} 미지원 ({design[k]})")
    if design:
        if render is None:
            fail.append("렌더 없음")
        else:
            if not (bool(render.get("accepted", False)) and bool(render.get("ok", False))):
                fail.append("렌더 Gate 미통과")
            th = render.get("seg_thickness")
            if th is None or (isinstance(th, float) and np.isnan(th)):
                flag.append("눈썹 측정 실패 (가림·번짐 의심)")
            if bool(render.get("warn", False)):
                flag.append("플랫폼 경고 (편집 주변 밝기 변화)")
    if vlm_quality is not None and vlm_quality <= 2:
        flag.append(f"VLM 이미지 자연스러움 {vlm_quality:.1f} ≤ 2")
    status = "fail" if fail else "flag" if flag else "pass"
    return GateResult(status, tuple(fail + flag))


# ---------------------------------------------------------------- 특성 행렬
def xg(X: np.ndarray, geom_z: np.ndarray) -> np.ndarray:
    """디자인 연속 파라미터 4 × 얼굴 기하 3 = 12열 (이상점이 얼굴 기하로 옮겨 가는 몫을 선형으로 흉내)."""
    cont = X[:, 6:10]
    return np.column_stack([cont[:, i] * geom_z[j] for i in range(len(pf.CONT)) for j in range(len(pf.GEOM))])


def features(blocks: tuple[str, ...], X: np.ndarray, geom_z: np.ndarray,
             eng: dict[str, np.ndarray | None]) -> tuple[np.ndarray, list[str], dict[str, bool]]:
    """후보 12 × 특성. 엔진값은 얼굴 안 z (NaN·없음 → 0). 돌려주는 missing[엔진] = 값이 전혀 없음."""
    cols, names, missing = [], [], {}
    for b in blocks:
        if b == "X":
            cols.append(X)
            names += [f"X:{i}" for i in range(X.shape[1])]
        elif b == "XG":
            cols.append(xg(X, geom_z))
            names += [f"XG:{n}" for n in XG_NAMES]
        else:
            v = eng.get(b)
            if v is None or np.all(np.isnan(np.asarray(v, float))):
                cols.append(np.zeros((len(X), 1)))
                missing[b] = True
            else:
                v = np.asarray(v, float)
                ok = ~np.isnan(v)
                z = np.zeros(len(v))
                z[ok] = pf.zscore_within(v[ok])
                cols.append(z[:, None])
                missing[b] = False
            names.append(b)
    return np.column_stack(cols), names, missing


def block_of(name: str) -> str:
    return name.split(":")[0]


# ---------------------------------------------------------------- 결합 모형
@dataclass
class Prediction:
    score: np.ndarray                    # 얼굴 안 평균을 뺀 점수 (12)
    sd: np.ndarray                       # 점수 불확실성 (12)
    contrib: dict[str, np.ndarray]       # 블록별 기여 (얼굴 안 평균 기준), "b" 포함
    b: np.ndarray
    missing: dict[str, bool] = field(default_factory=dict)

    def pair_prob(self, li, ri) -> np.ndarray:
        """왼쪽 선택 확률 (불확실성을 MacKay 근사로 반영, 후보 간 공분산은 무시)."""
        mu = self.score[li] - self.score[ri]
        s2 = self.sd[li] ** 2 + self.sd[ri] ** 2
        return pf.sigmoid(mu / np.sqrt(1 + np.pi * s2 / 8))


@dataclass
class Model:
    """공통 가중치 w (+ 사후 공분산) 와 고객 보정의 사전 정밀도 lam_b. 블록 목록이 모형 정의다."""
    blocks: tuple[str, ...]
    w: np.ndarray | None = None
    cov: np.ndarray | None = None
    names: list[str] = field(default_factory=list)
    lam_common: float = 1.0
    lam_b: float = 0.5
    personal: bool = True
    source: str = ""

    # ---- 학습: 학습 고객들의 쌍 비교(재질문 제외)로 공통 가중치
    def fit(self, F: dict[str, np.ndarray], data: dict[str, tuple], train: list[str]) -> Model:
        keep = {f: data[f][3] != "repeat" for f in train}
        D = np.vstack([pf.diff(F[f], *data[f][:2])[keep[f]] for f in train])
        y = np.concatenate([data[f][2][keep[f]] for f in train])
        self.w, H = pf.logit_map(D, y, self.lam_common)
        self.cov = np.linalg.inv(H)
        return self

    @classmethod
    def prior(cls, weights: dict[str, float] | None = None, lam_b: float = 0.5) -> Model:
        """학습 데이터가 없을 때(A단계·신규 서비스): 엔진 가중치를 사전값으로 둔다. 공분산 없음."""
        weights = weights or BFS_PRIOR
        blocks = tuple(weights)
        return cls(blocks, np.array([weights[b] for b in blocks], float), np.zeros((len(blocks),) * 2),
                   list(blocks), lam_b=lam_b, source="prior")

    # ---- 예측: 공통 점수 + 고객 보정 + 불확실성 + 기여
    def predict(self, F: np.ndarray, names: list[str], missing: dict[str, bool] | None = None,
                pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> Prediction:
        missing = missing or {}
        Fc = F - F.mean(0)
        base = Fc @ self.w
        var = np.einsum("ij,jk,ik->i", Fc, self.cov, Fc) if self.cov is not None else np.zeros(len(F))
        for k, nm in enumerate(names):  # 값이 없는 엔진: 그 엔진의 z는 N(0, 1)로 모른다
            if missing.get(nm):
                var = var + self.w[k] ** 2
        b = np.zeros(len(F))
        if not self.personal:
            bvar = np.zeros(len(F))
        elif pairs is None or not len(pairs[0]):
            bvar = np.full(len(F), 1 / self.lam_b)  # 신규 고객: 개인 보정을 사전분포만큼 모른다
        else:
            li, ri, y = pairs
            b, H = pf.logit_map(pf.diff(np.eye(len(F)), li, ri), y, self.lam_b, offset=base[li] - base[ri])
            bvar = np.diag(np.linalg.inv(H))
            b = b - b.mean()
        contrib: dict[str, np.ndarray] = {}
        for k, nm in enumerate(names):
            blk = block_of(nm)
            contrib[blk] = contrib.get(blk, 0) + Fc[:, k] * self.w[k]
        contrib["b"] = b
        return Prediction(base + b, np.sqrt(var + bvar), contrib, b, missing)

    def to_json(self) -> str:
        return json.dumps({"version": VERSION, "blocks": list(self.blocks), "names": self.names,
                           "w": self.w.tolist(), "cov": self.cov.tolist(), "lam_common": self.lam_common,
                           "lam_b": self.lam_b, "personal": self.personal, "source": self.source},
                          ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> Model:
        d = json.loads(s)
        return cls(tuple(d["blocks"]), np.array(d["w"]), np.array(d["cov"]), d["names"], d["lam_common"],
                   d["lam_b"], d["personal"], d["source"])


# ---------------------------------------------------------------- 순위와 근거
def rank(pred: Prediction, cids: list[str], gates: dict[str, GateResult],
         exclude_flagged: bool = False) -> pd.DataFrame:
    """게이트 fail(과 선택 시 flag)을 빼고 점수 순. 동점은 후보 순서."""
    rows = []
    for i, c in enumerate(cids):
        g = gates.get(c, GateResult("pass", ()))
        rows.append({"candidate_id": c, "score": float(pred.score[i]), "sd": float(pred.sd[i]), "gate": g.status,
                     "gate_reasons": " / ".join(g.reasons),
                     "eligible": g.status == "pass" or (g.status == "flag" and not exclude_flagged)})
    df = pd.DataFrame(rows)
    el = df[df.eligible].sort_values("score", ascending=False, kind="stable")
    df["rank"] = pd.Series(np.arange(1, len(el) + 1), index=el.index)
    return df.sort_values(["rank", "candidate_id"], na_position="last").reset_index(drop=True)


def explain(pred: Prediction, j: int, top: int = 3, firings: list[dict] | None = None,
            rs: on.Reasoner | None = None) -> list[str]:
    """후보 j의 근거: 기여가 큰 블록 top개(얼굴 안 평균 대비) + G가 들어가면 온톨로지 규칙 근거 1줄 + 불확실성."""
    items = sorted(((k, float(v[j])) for k, v in pred.contrib.items() if abs(v[j]) > 1e-12),
                   key=lambda kv: -abs(kv[1]))
    lines = [f"{KO.get(k, k)} {v:+.2f}" for k, v in items[:top]]
    if firings and rs is not None and any(k == "G" for k, _ in items[:top]):
        ex = rs.explain(firings, top=1)
        if ex:
            lines.append("규칙 근거: " + ex[0])
    miss = [KO[k] for k, m in pred.missing.items() if m]
    if miss:
        lines.append("미관측 엔진: " + ", ".join(miss))
    lines.append(f"불확실성 ±{pred.sd[j]:.2f}")
    return lines


def additivity_error(pred: Prediction) -> float:
    total = sum(pred.contrib.values())
    return float(np.max(np.abs(total - pred.score)))


# ---------------------------------------------------------------- VLM 응답 (08-2 수집 결과)
def vlm_ratings(run_dir=None) -> pd.DataFrame:
    """08-2 calls.jsonl → (model, image, rep)별 어울림·자연스러움·속성. 성공한 응답만, 같은 키는 성공 1건."""
    from aesthetic_intel import brow_eval as be

    run_dir = run_dir or latest("*_08_2_engines_*")
    rows, seen = [], set()
    for line in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        k = (d["model"], d["image"], d["rep"])
        if not d["ok"] or k in seen:
            continue
        seen.add(k)
        r = be.parse(d["text"])
        rows.append({"model": d["model"], "image": d["image"], "rep": d["rep"], "face": d["image"].split("_")[0],
                     **be.flat(r)})
    return pd.DataFrame(rows)


def vlm_signal(v: pd.DataFrame, model: str, reps: tuple[int, ...], cids: list[str]) -> np.ndarray:
    """후보 순서대로 어울림 평균 (지정한 반복만). 없는 후보는 NaN."""
    s = v[(v.model == model) & v.rep.isin(reps)].groupby("image").fit.mean()
    return s.reindex(cids).to_numpy(dtype=float)
