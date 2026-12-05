"""평가자 신뢰도 분석 (05-4 선별 규칙, 05-5 신뢰도 절차). PAFD 표(ratings, choices)를 받는다.

행렬 규칙: 행 = 평가 대상(후보), 열 = 평가자(또는 평가 회차). 결측은 NaN.
PAFD 배정에서는 한 얼굴 블록(후보 12개)을 같은 평가자들이 모두 보므로, 얼굴마다 12 × k 행렬이 생긴다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# ---------------------------------------------------------------- 급내상관 (ICC)


def icc1(y: np.ndarray) -> float:
    """ICC(1): 일원, 단일 평가. 대상마다 평가자가 다를 때 (일반 평가자 순환 배정). y: n × k."""
    y = np.asarray(y, float)
    n, k = y.shape
    msb = k * y.mean(axis=1).var(ddof=1)
    msw = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def icc_a1(y: np.ndarray) -> float:
    """ICC(A,1): 이원, 절대 일치, 단일 평가 (McGraw & Wong, 1996). 같은 평가자가 모든 대상을 볼 때."""
    y = np.asarray(y, float)
    n, k = y.shape
    g = y.mean()
    msr = k * ((y.mean(axis=1) - g) ** 2).sum() / (n - 1)
    msc = n * ((y.mean(axis=0) - g) ** 2).sum() / (k - 1)
    sse = ((y - y.mean(axis=1, keepdims=True) - y.mean(axis=0, keepdims=True) + g) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def icc1_long(ratings: pd.DataFrame, col: str = "fit") -> float:
    """ICC(1)의 불균형 일반형 (후보마다 평가자 수가 달라도 됨). ratings: candidate_id, col."""
    g = ratings.groupby("candidate_id")[col]
    n_i, m_i = g.size().to_numpy(), g.mean().to_numpy()
    n, k = n_i.sum(), len(n_i)
    grand = ratings[col].mean()
    msb = (n_i * (m_i - grand) ** 2).sum() / (k - 1)
    msw = ((ratings[col] - ratings.candidate_id.map(g.mean())) ** 2).sum() / (n - k)
    k0 = (n - (n_i**2).sum() / n) / (k - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def within_face_consistency(blocks: list[np.ndarray]) -> tuple[float, float]:
    """얼굴 안 일관성 ICC(C,1)과 평균 신뢰도 ICC(C,k): 얼굴마다 12 × k 이원 분해를 하고 제곱합을 모은다.
    얼굴 효과와 평가자 엄격도를 빼고 '같은 얼굴의 후보 순서'에 대한 합의만 본다 (06장의 개인화 대상)."""
    ss_c = ss_e = 0.0
    df_c = df_e = 0
    k_sum = 0.0  # 얼굴마다 평가자 수가 다를 수 있다 (선별 뒤). ICC(C,1)에는 자유도 가중 평균 k를 쓴다
    for b in blocks:
        b = np.asarray(b, float)
        n, k = b.shape
        g = b.mean()
        ss_c += k * ((b.mean(axis=1) - g) ** 2).sum()
        ss_e += ((b - b.mean(axis=1, keepdims=True) - b.mean(axis=0, keepdims=True) + g) ** 2).sum()
        df_c += n - 1
        df_e += (n - 1) * (k - 1)
        k_sum += k * (n - 1)
    k = k_sum / df_c
    msc, mse = ss_c / df_c, ss_e / df_e
    return float((msc - mse) / (msc + (k - 1) * mse)), float((msc - mse) / msc)


def kendall_w(block: np.ndarray) -> float:
    """Kendall의 일치 계수 W (동점 보정). block: 대상 n × 평가자 k, 평가자마다 대상의 순위를 매긴다."""
    b = np.asarray(block, float)
    n, k = b.shape
    r = np.column_stack([rankdata(b[:, j]) for j in range(k)])
    s = ((r.sum(axis=1) - k * (n + 1) / 2) ** 2).sum()
    t = 0.0
    for j in range(k):
        _, c = np.unique(b[:, j], return_counts=True)
        t += (c**3 - c).sum()
    return float(12 * s / (k**2 * (n**3 - n) - k * t))


# ---------------------------------------------------------------- Krippendorff's alpha
def kripp_alpha(data: np.ndarray, level: str = "interval") -> float:
    """Krippendorff's alpha (Krippendorff, 2011). data: 대상 × 평가자, 결측 NaN.
    level: nominal | ordinal | interval. 값이 2개 이상인 대상만 쓴다 (짝지을 수 있는 값)."""
    d = np.asarray(data, float)
    vals = np.unique(d[~np.isnan(d)])
    idx = {v: i for i, v in enumerate(vals)}
    m = len(vals)
    o = np.zeros((m, m))  # 일치 행렬
    for row in d:
        x = row[~np.isnan(row)]
        mu = len(x)
        if mu < 2:
            continue
        c = np.zeros(m)
        for v in x:
            c[idx[v]] += 1
        o += (np.outer(c, c) - np.diag(c)) / (mu - 1)
    nc = o.sum(axis=1)
    n = nc.sum()
    if level == "nominal":
        delta = 1.0 - np.eye(m)
    elif level == "interval":
        delta = (vals[:, None] - vals[None, :]) ** 2
    elif level == "ordinal":
        cum = np.cumsum(nc)
        delta = np.zeros((m, m))
        for a in range(m):
            for b in range(m):
                lo, hi = min(a, b), max(a, b)
                delta[a, b] = (cum[hi] - cum[lo] + nc[lo] - (nc[lo] + nc[hi]) / 2) ** 2 if a != b else 0.0
    else:
        raise ValueError(level)
    do = (o * delta).sum() / n
    de = (np.outer(nc, nc) * delta).sum() / (n * (n - 1))
    return float(1 - do / de)


# ---------------------------------------------------------------- 역할 비교 (RQ2~RQ4)
def centered_means(blocks: dict[str, np.ndarray]) -> np.ndarray:
    """얼굴별 12 × k 행렬 → 얼굴 안 중심화한 후보 평균 (얼굴 순서대로 이어 붙임)."""
    out = []
    for b in blocks.values():
        m = np.asarray(b, float).mean(axis=1)
        out.append(m - m.mean())
    return np.concatenate(out)


def disattenuated(r: float, rel_x: float, rel_y: float) -> float:
    """희석 보정 상관 (Spearman, 1904): 측정 오차가 없을 때의 상관 추정. 신뢰도가 0 이하면 NaN."""
    if rel_x <= 0 or rel_y <= 0:
        return float("nan")
    return float(r / np.sqrt(rel_x * rel_y))


def role_agreement(blocks_x: dict[str, np.ndarray], blocks_y: dict[str, np.ndarray]) -> dict:
    """두 역할(예: 전문가·일반인)의 얼굴 안 판단이 얼마나 같은가. 같은 얼굴 키를 써야 한다."""
    faces = sorted(set(blocks_x) & set(blocks_y))
    bx, by = {f: blocks_x[f] for f in faces}, {f: blocks_y[f] for f in faces}
    r = float(np.corrcoef(centered_means(bx), centered_means(by))[0, 1])
    _, rel_x = within_face_consistency(list(bx.values()))
    _, rel_y = within_face_consistency(list(by.values()))
    return {"r_obs": r, "rel_x": rel_x, "rel_y": rel_y, "r_true": disattenuated(r, rel_x, rel_y)}


# ---------------------------------------------------------------- 무성의 응답 선별 (05-4에서 정한 규칙)
STRAIGHT_BLOCKS = 3  # Q1: 본 평가 5블록 중 3블록 이상에서 어울림을 한 값으로만 답함
N_CAND = 12


def consistency(fit_by_cid: dict, best: list, worst: list) -> float:
    """최선 3 × 최악 3 = 9쌍 중 자기 점수가 최선 > 최악인 비율 (같으면 0.5)."""
    s = [1.0 if fit_by_cid[b] > fit_by_cid[w] else 0.5 if fit_by_cid[b] == fit_by_cid[w] else 0.0
         for b in best for w in worst]
    return float(np.mean(s))


def null_threshold(n_blocks: int, seed: int, n: int = 100_000, q: float = 95) -> float:
    """무작위 응답자의 자기 일관성 분포 상위 5% 경계. 이 값 이하면 '무작위와 구별되지 않음'."""
    rng = np.random.default_rng(seed)
    fit = rng.integers(1, 8, size=(n, n_blocks, N_CAND))
    sel = np.argsort(rng.random((n, n_blocks, N_CAND)), axis=2)
    b = np.take_along_axis(fit, sel[..., :3], axis=2)[..., :, None]
    w = np.take_along_axis(fit, sel[..., 3:6], axis=2)[..., None, :]
    c = ((b > w) + 0.5 * (b == w)).mean(axis=(2, 3)).mean(axis=1)
    return float(np.percentile(c, q))


def screen(ratings: pd.DataFrame, choices: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """05-4 사전 규칙. ratings: rater_id, assignment_id, candidate_id, fit (본 평가)
    choices: assignment_id, best, worst (리스트)."""
    rows = []
    for rid, g in ratings.groupby("rater_id"):
        straight = int((g.groupby("assignment_id").fit.nunique() == 1).sum())
        cons = []
        for aid, b in g.groupby("assignment_id"):
            ch = choices[choices.assignment_id == aid].iloc[0]
            cons.append(consistency(dict(zip(b.candidate_id, b.fit, strict=True)), ch.best, ch.worst))
        c = float(np.mean(cons))
        rows.append({"rater_id": rid, "straight_blocks": straight, "consistency": c,
                     "q1": straight >= STRAIGHT_BLOCKS, "q2": c <= threshold})
    out = pd.DataFrame(rows)
    out["flag"] = out.q1 | out.q2
    return out
