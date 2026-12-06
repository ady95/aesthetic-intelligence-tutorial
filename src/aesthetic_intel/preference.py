"""06장 개인 취향 학습 공통 모듈: 가상 취향 세계, 선호 모형(로지스틱 MAP + 라플라스 근사), 평가 지표.

사람 평가를 모으기 전이므로, 06장은 "답을 아는 가상 세계"에서 학습 방법과 평가 절차를 검증한다.
세계의 재료 중 후보 디자인 파라미터(05-1 후보 설계)와 얼굴 기하 특성(03-1 측정값)은 실제 값이고,
사람의 취향(효용)과 응답만 가상이다. 결과는 세계의 가정에 따라 달라지므로 "가상 시나리오"로만 보고한다.

고객 c가 자기 얼굴의 후보 j를 얼마나 원하는지(효용, 얼굴 안 분산 1로 맞춤)
    u_cj = sqrt(1 - π) · S_j + sqrt(π) · Pers_cj
    S_j      : 집단이 공유하는 취향. 얼굴 기하에 따라 옮겨 가는 "이상적인 디자인"에 가까울수록 높다(이상점 모형)
               + 형태·기법·색소에 대한 집단 선호
    Pers_cj  : 고객 개인 취향 = sqrt(1 - ι) · (개인 이상점·범주 선호) + sqrt(ι) · (디자인 특성으로 설명 안 되는 몫)
전문가는 S와 전문가 고유 관점(몫 ε)을 섞어 보고, 일반 평가자는 각자 개인 취향이 섞인 S를 본다.
형태 규칙 G는 S의 이상점 부분을 계수 오차가 있는 식으로 흉내 낸다. 목표 적합도 I는 고객이 사전 문진에서
고른 "원하는 인상(은은함~또렷함) 5단계"와 후보 강도의 거리다.

이상점 모형은 디자인 파라미터의 2차 함수이므로, 선형 특성 모형은 일부러 틀린 모형(오지정)이 된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aesthetic_intel import pafd
from aesthetic_intel.config import REPO_ROOT

CONT = ("thickness", "length", "archHeight", "angle")
GEOM = ("face_aspect", "brow_eye_gap", "jaw_cheek_ratio")  # 03-1 측정값 (얼굴 기하)
K_PAIR, N_REPEAT = 8, 6  # 05-4 결정: 후보마다 8번 → 48쌍 + 재질문 6쌍
TEST_EVERY = 3  # 일정의 3번째 쌍마다 검증용 (48쌍 → 검증 16 + 학습 32)


# ---------------------------------------------------------------- 실제 재료: 후보 설계와 얼굴 기하
def design_features(plan: pd.DataFrame) -> pd.DataFrame:
    """후보 → 수치 특성. 연속 파라미터는 범위 가운데를 0으로 옮긴다(두께 등 (v-0.5)/0.3, 각도 v/8).
    원본(before)은 before=1, 나머지 0 (디자인이 없으므로 가운데 값)."""
    X = pd.DataFrame(index=plan.candidate_id.values)
    b = (plan.slot == "before").to_numpy()
    X["before"] = b.astype(float)
    for s in pafd.SHAPES:
        X[f"shape_{s}"] = ((plan["shape"] == s) & ~b).astype(float).to_numpy()
    for k in CONT:
        v = plan[k].astype(float).to_numpy()
        X[k] = np.where(b, 0.0, v / 8 if k == "angle" else (v - 0.5) / 0.3)
    for t in pafd.TECHNIQUES:
        X[f"tech_{t}"] = ((plan.technique == t) & ~b).astype(float).to_numpy()
    for p in pafd.PIGMENTS:
        X[f"pig_{p}"] = ((plan.pigment == p) & ~b).astype(float).to_numpy()
    return X


def face_geometry(face_ids: list[str]) -> pd.DataFrame:
    """03-1 실행 결과(원본 얼굴)의 기하 특성을 표준화해 돌려준다. 03-1을 먼저 실행해야 한다."""
    runs = sorted((REPO_ROOT / "results").glob("*_03_1_extract_features_*/features.csv"))
    if not runs:
        raise FileNotFoundError("03-1 결과가 없습니다: experiments/ch03_features/03_1_extract_features.py 실행")
    d = pd.read_csv(runs[-1])
    d = d[d.variant == "original"].set_index("face_id").loc[face_ids, list(GEOM)]
    return (d - d.mean()) / d.std(ddof=0)


@dataclass
class Faces:
    """세계를 만들 고정 재료 (반복마다 바뀌지 않는다)."""
    face_ids: list[str]
    plan: pd.DataFrame
    X: pd.DataFrame          # 후보 × 특성
    geom: pd.DataFrame       # 얼굴 × 기하(표준화)
    cids: dict[str, list[str]] = field(default_factory=dict)        # 얼굴 → 후보 12
    schedule: dict[str, pd.DataFrame] = field(default_factory=dict)  # 얼굴(=고객) → 쌍 일정

    @classmethod
    def load(cls, face_ids: list[str], plan_seed: int = 0) -> Faces:
        plan = pafd.candidate_plan(face_ids, seed=plan_seed)
        f = cls(face_ids, plan, design_features(plan), face_geometry(face_ids))
        for i, fid in enumerate(face_ids):
            c = plan.loc[plan.face_id == fid, "candidate_id"].tolist()
            f.cids[fid] = c
            f.schedule[fid] = pafd.pair_schedule(c, K_PAIR, N_REPEAT, seed=1000 + i)
        return f


# ---------------------------------------------------------------- 가상 취향 세계
@dataclass(frozen=True)
class World:
    personal: float = 0.5    # π: 고객 효용 중 개인 취향 몫 (분산 비율)
    idio: float = 0.3        # ι: 개인 취향 중 디자인 특성으로 설명되지 않는 몫
    expert_gap: float = 0.3  # ε: 전문가 관점 중 집단 취향과 다른 몫
    rule_error: float = 0.5  # 형태 규칙 G의 계수 오차 크기
    kappa: float = 2.0       # 쌍 선택의 선명도: P(왼쪽) = σ(κ (u_l - u_r))
    general_personal: float = 0.5  # 일반 평가자 판단 중 각자 취향 몫
    n_expert: int = 5
    n_general_per_face: int = 5


def _z(v: np.ndarray) -> np.ndarray:
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def _orth(v: np.ndarray, S: np.ndarray) -> np.ndarray:
    """v에서 S(표준화됨) 방향을 빼고 표준화한다 → S와 상관 0. π·ε가 정확히 분산 몫이 되게 한다."""
    v = _z(v)
    return _z(v - (v @ S / len(S)) * S)


def ideal_point(Xf: np.ndarray, curv: np.ndarray, ideal: np.ndarray, before: float,
                cat: np.ndarray | None = None) -> np.ndarray:
    """이상점 점수: -Σ 곡률 × (디자인 - 이상점)² (+ 범주 선호). 원본 제외 11개를 표준화하고 원본 값을 붙인 뒤
    12개 전체를 다시 표준화한다. Xf 열 순서는 design_features와 같다."""
    b = Xf[:, 0] == 1
    raw = -((Xf[:, 6:10] - ideal) ** 2 * curv).sum(1)
    if cat is not None:
        raw = raw + Xf[:, 1:6] @ cat[:5] + Xf[:, 10:18] @ cat[5:]
    out = np.empty(len(Xf))
    out[~b] = _z(raw[~b])
    out[b] = before
    return _z(out)


def _rate(v: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    """잠재값 → 어울림 1~7 (반올림 후 자름)."""
    return np.clip(np.round(4 + 1.2 * v + rng.normal(0, noise, v.shape)), 1, 7)


class Taste:
    """이상점 + 범주 선호로 된 취향 하나 (집단·개인·전문가 관점 모두 같은 꼴)."""

    def __init__(self, rng: np.random.Generator, ideal_sd: float, cat_sd: float, before_mean: float = 0.0):
        self.ideal = rng.normal(0, ideal_sd, len(CONT))
        self.shape = rng.normal(0, cat_sd, len(pafd.SHAPES))
        self.tech = rng.normal(0, cat_sd * 0.6, len(pafd.TECHNIQUES))
        self.pig = rng.normal(0, cat_sd * 0.6, len(pafd.PIGMENTS))
        self.before = rng.normal(before_mean, 0.7)

    def score(self, Xf: np.ndarray, curv: np.ndarray, ideal_shift: np.ndarray | None = None) -> np.ndarray:
        ideal = self.ideal + (0 if ideal_shift is None else ideal_shift)
        return ideal_point(Xf, curv, ideal, self.before, np.r_[self.shape, self.tech, self.pig])


@dataclass
class Draw:
    """세계 한 번 뽑기의 결과. 고객 = 얼굴마다 한 명 (05-4의 가상 고객 C01~C30과 같은 구조)."""
    u: dict[str, np.ndarray]        # 고객 효용 (12)
    S: dict[str, np.ndarray]        # 집단 취향 참값
    G: dict[str, np.ndarray]        # 형태 규칙 점수
    E: dict[str, np.ndarray]        # 전문가 5명 평균 어울림
    Sg: dict[str, np.ndarray]       # 일반 평가자 5명 평균 어울림
    P: dict[str, np.ndarray]        # 고객 본인 어울림 (평가 블록)
    I: dict[str, np.ndarray]        # 목표 적합도
    goal: dict[str, int]            # 사전 문진 답 (0~4)
    pairs: dict[str, pd.DataFrame]  # 쌍 일정 + 선택 y(왼쪽=1) + 분할(train/test/repeat)


def _person(rng: np.random.Generator, w: World, Xf: np.ndarray, curv: np.ndarray, S: np.ndarray,
            share: float) -> tuple[np.ndarray, Taste]:
    """한 사람의 효용: 집단 취향 S와, S와 상관 0인 개인 취향(디자인 특성 몫 1-ι + 설명 안 되는 몫 ι)을 섞는다."""
    t = Taste(rng, 0.7, 0.7)
    pf = t.score(Xf, curv)
    pers = _orth(np.sqrt(1 - w.idio) * pf + np.sqrt(w.idio) * _z(rng.normal(size=len(Xf))), S)
    return np.sqrt(1 - share) * S + np.sqrt(share) * pers, t


def draw(faces: Faces, w: World, rng: np.random.Generator,
         B_set: dict[tuple[str, str], float] | None = None,
         S_anchor: dict[str, np.ndarray] | None = None, anchor_share: float = 0.0) -> Draw:
    """B_set: {(디자인 특성, 얼굴 기하): 값} — 얼굴 기하가 집단 이상점을 옮기는 계수를 고정한다 (07-3 규칙 검증용).
    S_anchor·anchor_share(ν): 집단 취향을 S = z(√(1-ν)·S_디자인 + √ν·z(anchor))로 바꾼다 (08-4: 실제 VLM 판단을
    집단 취향의 일부로 두는 시나리오). 둘 다 난수를 쓰지 않으므로, 주지 않으면 06장과 같은 세계가 나온다."""
    curv = rng.uniform(0.5, 1.5, len(CONT))
    m0 = rng.normal(0, 0.3, len(CONT))
    B = rng.normal(0, 0.5, (len(CONT), len(GEOM)))
    for (k, j), v in (B_set or {}).items():
        B[CONT.index(k), GEOM.index(j)] = v
    pop = Taste(rng, 0.0, 0.7, before_mean=-0.5)
    expert_view = Taste(rng, 0.5, 0.5)
    B_rule = B + rng.normal(0, 0.5 * w.rule_error, B.shape)
    curv_rule = curv * np.exp(rng.normal(0, 0.3 * w.rule_error, len(CONT)))
    m_rule = m0 + rng.normal(0, 0.3 * w.rule_error, len(CONT))
    ex_bias = rng.normal(0, 0.3, w.n_expert)
    out = Draw(*({} for _ in range(9)))
    for fid in faces.face_ids:
        cids = faces.cids[fid]
        Xf = faces.X.loc[cids].to_numpy()
        z = faces.geom.loc[fid].to_numpy()
        S = pop.score(Xf, curv, m0 + B @ z)
        if S_anchor is not None and anchor_share > 0:
            S = _z(np.sqrt(1 - anchor_share) * S + np.sqrt(anchor_share) * _z(np.asarray(S_anchor[fid], float)))

        u, t = _person(rng, w, Xf, curv, S, w.personal)
        # 전문가: 집단 취향 + 전문가 공통 관점, 전문가마다 판단 흔들림과 관대함(편향)
        Et = np.sqrt(1 - w.expert_gap) * S + np.sqrt(w.expert_gap) * _orth(expert_view.score(Xf, curv), S)
        E = np.mean([_rate(Et + rng.normal(0, 0.5, len(cids)) + ex_bias[k], 0.6, rng)
                     for k in range(w.n_expert)], 0)
        Sg = np.mean([_rate(_person(rng, w, Xf, curv, S, w.general_personal)[0], 0.8, rng)
                      for _ in range(w.n_general_per_face)], 0)
        g = ideal_point(Xf, curv_rule, m_rule + B_rule @ z, before=0.0)  # 규칙은 원본을 평가하지 않는다(가운데 값)
        # 목표 적합도: 강도 = 두께 + 0.5 산 높이, 원본은 가장 은은함(-1.5)
        inten = np.where(Xf[:, 0] == 1, -1.5, Xf[:, 6] + 0.5 * Xf[:, 8])
        ideal_c = (np.sqrt(1 - w.personal) * (m0 + B @ z) + np.sqrt(w.personal) * t.ideal)
        goal = int(np.clip(np.round(2 + (ideal_c[0] + 0.5 * ideal_c[2]) + rng.normal(0, 0.7)), 0, 4))
        I = _z(-(inten - (goal - 2)) ** 2)
        P = _rate(u, 0.8, rng)
        sch = faces.schedule[fid].copy()
        iu = {c: u[i] for i, c in enumerate(cids)}
        pl = 1 / (1 + np.exp(-w.kappa * (sch.left.map(iu) - sch.right.map(iu))))
        sch["y"] = (rng.random(len(sch)) < pl).astype(int)
        sch["split"] = np.where(sch.repeat_of.notna(), "repeat",
                                np.where(sch.seq % TEST_EVERY == 0, "test", "train"))
        for name, v in zip(["u", "S", "G", "E", "Sg", "P", "I"], (u, S, g, E, Sg, P, I), strict=True):
            getattr(out, name)[fid] = v
        out.goal[fid] = goal
        out.pairs[fid] = sch
    return out


# ---------------------------------------------------------------- 모형: 로지스틱 MAP + 라플라스 근사
def logit_map(D: np.ndarray, y: np.ndarray, prior_prec, prior_mean=None, offset=None,
              iters: int = 100, tol: float = 1e-9, init=None) -> tuple[np.ndarray, np.ndarray]:
    """P(y=1) = σ(offset + D w), 사전분포 w ~ N(prior_mean, prior_prec⁻¹). 뉴턴법으로 사후 최빈값(MAP)을 찾고
    그 점의 헤시안(사후 정밀도, 라플라스 근사)을 함께 돌려준다. prior_prec: 스칼라·벡터(대각)·행렬.
    init: 뉴턴법 시작점 (기본은 사전분포 평균). 볼록 문제라 답은 시작점과 상관없다."""
    m, p = D.shape
    P0 = (np.eye(p) * prior_prec if np.ndim(prior_prec) == 0 else
          np.diag(prior_prec) if np.ndim(prior_prec) == 1 else np.asarray(prior_prec))
    mu = np.zeros(p) if prior_mean is None else np.asarray(prior_mean, float)
    o = np.zeros(m) if offset is None else np.asarray(offset, float)
    w = mu.copy() if init is None else np.asarray(init, float).copy()
    H = P0
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-(o + D @ w)))
        g = D.T @ (y - pr) - P0 @ (w - mu)
        H = (D * (pr * (1 - pr))[:, None]).T @ D + P0
        step = np.linalg.solve(H, g)
        w = w + step
        if np.abs(step).max() < tol:
            break
    pr = 1 / (1 + np.exp(-(o + D @ w)))
    H = (D * (pr * (1 - pr))[:, None]).T @ D + P0
    return w, H


def pair_index(sch: pd.DataFrame, cids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ix = {c: i for i, c in enumerate(cids)}
    return sch.left.map(ix).to_numpy(), sch.right.map(ix).to_numpy()


def diff(M: np.ndarray, li: np.ndarray, ri: np.ndarray) -> np.ndarray:
    """후보 × 특성 M에서 쌍마다 왼쪽 - 오른쪽."""
    return M[li] - M[ri]


# ---------------------------------------------------------------- 지표
def pair_acc(score: np.ndarray, li: np.ndarray, ri: np.ndarray, y: np.ndarray) -> float:
    """관측된 선택과의 일치율. 점수 동점은 0.5."""
    d = score[li] - score[ri]
    return float(np.mean(np.where(d == 0, 0.5, (d > 0) == (y == 1))))


def true_acc(score: np.ndarray, u: np.ndarray) -> float:
    """66쌍 전부에서 참 효용 순서와의 일치율 (잡음 없는 기준, 가상 세계에서만 계산 가능)."""
    i, j = np.triu_indices(len(u), 1)
    d, t = score[i] - score[j], u[i] - u[j]
    return float(np.mean(np.where(d == 0, 0.5, np.sign(d) == np.sign(t))))


def ndcg(score: np.ndarray, u: np.ndarray, k: int) -> float:
    """이득 = 참 효용을 고객 안에서 0~1로 옮긴 값."""
    g = (u - u.min()) / (u.max() - u.min())
    disc = 1 / np.log2(np.arange(2, k + 2))
    order = np.argsort(-score, kind="stable")[:k]
    return float((g[order] * disc).sum() / (np.sort(g)[::-1][:k] * disc).sum())


def top_hit(score: np.ndarray, u: np.ndarray, k: int) -> float:
    """참 최선 후보가 추천 상위 k에 드는가."""
    return float(np.argmax(u) in np.argsort(-score, kind="stable")[:k])


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """기대 보정 오차: 예측 확률 구간마다 |평균 예측 - 실제 비율|의 가중 평균."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def zscore_within(v: np.ndarray) -> np.ndarray:
    return _z(np.asarray(v, float))


def ci(v, level: float = 0.95) -> tuple[float, float, float]:
    v = np.asarray(v, float)
    a = (1 - level) / 2
    return float(v.mean()), float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


# ---------------------------------------------------------------- 06장 공통 입력
COMPONENTS = ("G", "S", "E", "P", "I")


def components(d: Draw, fid: str, cols=COMPONENTS) -> np.ndarray:
    """고객 12후보 × 성분, 고객 안에서 표준화. S는 관측된 일반 평가자 평균(d.Sg)이다(참값 d.S가 아니다)."""
    src = {"G": d.G, "S": d.Sg, "E": d.E, "P": d.P, "I": d.I}
    return np.column_stack([zscore_within(src[c][fid]) for c in cols])


def client_data(faces: Faces, d: Draw) -> dict[str, tuple]:
    """고객 → (왼쪽 index, 오른쪽 index, 선택 y, 분할). 학습용은 일정 순서 그대로 둔다(앞에서부터 n개 사용)."""
    out = {}
    for fid in faces.face_ids:
        sch = d.pairs[fid]
        li, ri = pair_index(sch, faces.cids[fid])
        out[fid] = (li, ri, sch.y.to_numpy(), sch.split.to_numpy())
    return out


def ranking_metrics(score: np.ndarray, u: np.ndarray, li, ri, y) -> dict:
    """검증 쌍 정확도(관측) + 잡음 없는 지표(참 효용 순서 일치율, NDCG@3·5, Top-1·Top-3)."""
    return {"acc": pair_acc(score, li, ri, y), "true_acc": true_acc(score, u), "ndcg3": ndcg(score, u, 3),
            "ndcg5": ndcg(score, u, 5), "top1": top_hit(score, u, 1), "top3": top_hit(score, u, 3)}


# ---------------------------------------------------------------- 06-3·06-5: 계층 모형 (공통 가중치 + 고객별 후보 보정)
TAU_BOUNDS = (0.1, 5.0)


def joint_design(tr: list[str], F: dict[str, np.ndarray], data: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """학습용 고객 전원의 쌍(재질문 제외) → [공통 특성 차이 | 고객 블록의 후보 차이] 설계 행렬."""
    p, C = F[tr[0]].shape[1], len(tr)
    rows, ys = [], []
    for ci, f in enumerate(tr):
        li, ri, yy, sp = data[f]
        keep = sp != "repeat"
        l, r = li[keep], ri[keep]
        D = np.zeros((len(l), p + 12 * C))
        D[:, :p] = diff(F[f], l, r)
        D[np.arange(len(l)), p + 12 * ci + l] += 1
        D[np.arange(len(l)), p + 12 * ci + r] -= 1
        rows.append(D)
        ys.append(yy[keep])
    return np.vstack(rows), np.concatenate(ys), p


def joint_evidence(D, y, p, tau, lam_common: float = 1.0, init=None) -> tuple[float, np.ndarray]:
    """결합 모형의 라플라스 근사 주변 로그 우도와 MAP."""
    prec = np.r_[np.full(p, lam_common), np.full(D.shape[1] - p, 1 / tau**2)]
    th, H = logit_map(D, y, prec, tol=1e-7, init=init)
    z = D @ th
    ll = np.sum(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z))
    ev = ll - 0.5 * np.sum(prec * th**2) - 0.5 * np.linalg.slogdet(H)[1] + 0.5 * np.sum(np.log(prec))
    return float(ev), th


def hier_fit(tr: list[str], F: dict[str, np.ndarray], data: dict, lam_common: float = 1.0) -> tuple[float, np.ndarray]:
    """공통 가중치 + 고객별 b를 함께 맞추고 τ는 주변 우도 최대화(경험적 베이즈)로 정한다 → (τ, 공통 가중치)."""
    from scipy.optimize import minimize_scalar

    D, y, p = joint_design(tr, F, data)
    cache: dict = {}

    def neg(lt):
        ev, th = joint_evidence(D, y, p, float(np.exp(lt)), lam_common, cache.get("th"))
        cache["th"] = th
        return -ev

    res = minimize_scalar(neg, bounds=tuple(np.log(TAU_BOUNDS)), method="bounded", options={"xatol": 0.02})
    tau = float(np.exp(res.x))
    _, th = joint_evidence(D, y, p, tau, lam_common, cache.get("th"))
    return tau, th[:p]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_bayes(common: np.ndarray, m: np.ndarray, Sigma: np.ndarray | None, l, r) -> np.ndarray:
    """쌍 선택 확률. Sigma가 있으면 사후분포로 적분(MacKay 근사), 없으면 점추정."""
    mu = common[l] - common[r] + m[l] - m[r]
    if Sigma is None:
        return sigmoid(mu)
    s2 = Sigma[l, l] + Sigma[r, r] - 2 * Sigma[l, r]
    return sigmoid(mu / np.sqrt(1 + np.pi * s2 / 8))
