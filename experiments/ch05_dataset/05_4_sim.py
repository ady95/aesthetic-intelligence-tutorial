"""05-4 수집 설계 시뮬레이션 (가상 시나리오, 사람 데이터 없음). 05_4_collection.py가 불러 쓴다.

1) 고객 쌍 비교 설계: 쌍 수와 배치(균형 vs 무작위)에 따라 고객 한 명의 후보 순위를 얼마나 되찾는가
2) 일반 평가자 무성의 응답 선별: 사전 규칙이 심어 둔 무성의 응답자를 잡는가, 정직한 평가자를 잘못 잡는가
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from aesthetic_intel import pafd
from aesthetic_intel.pairwise import bradley_terry
from aesthetic_intel.rater_reliability import (  # noqa: F401
    STRAIGHT_BLOCKS,
    consistency,
    icc1_long,
    null_threshold,
    screen,
)

N_CAND = 12
# ---------------------------------------------------------------- 1) 쌍 비교 설계
# 고객 효용 u ~ N(0, 1) (후보 12개), P(i 선택 | i, j) = 1 / (1 + exp(−β(u_i − u_j)))
BETAS = {"noisy": 1.0, "mid": 2.0, "crisp": 4.0}
KS = (2, 3, 4, 6, 8)  # 후보마다 비교 횟수 → 쌍 6k개. 전수는 66쌍(k = 11)


def implied_repeat_agreement(beta: float, rng: np.random.Generator, n: int = 4000) -> float:
    """같은 쌍을 두 번 물었을 때 같은 쪽을 고를 확률 (모든 쌍 평균). 사람 데이터와 시나리오를 잇는 다리."""
    u = rng.normal(size=(n, N_CAND))
    i, j = np.triu_indices(N_CAND, 1)
    p = 1 / (1 + np.exp(-beta * (u[:, i] - u[:, j])))
    return float((p**2 + (1 - p) ** 2).mean())


def _fit(u: np.ndarray, pairs: list[tuple[int, int]], beta: float, rng: np.random.Generator) -> dict:
    w = np.zeros((N_CAND, N_CAND))
    for a, b in pairs:
        p = 1 / (1 + np.exp(-beta * (u[a] - u[b])))
        if rng.random() < p:
            w[a, b] += 1
        else:
            w[b, a] += 1
    est = bradley_terry(w)
    top3 = set(np.argsort(-u)[:3]) & set(np.argsort(-est)[:3])
    return {"tau": float(kendalltau(est, u).statistic), "top1": int(np.argmax(est) == np.argmax(u)),
            "top3": len(top3) / 3}


def pair_design(n_rep: int, seed: int) -> pd.DataFrame:
    rows = []
    for scen, beta in BETAS.items():
        rng = np.random.default_rng(seed)
        allp = [(i, j) for i in range(N_CAND) for j in range(i + 1, N_CAND)]
        for rep in range(n_rep):
            u = rng.normal(size=N_CAND)
            for k in KS:
                # 같은 고객(u)으로 두 설계를 비교한다 (짝지은 비교)
                for design, pairs in (("balanced", pafd.regular_pairs(N_CAND, k, rng, swaps=60)),
                                      ("random", pafd.random_pairs(N_CAND, N_CAND * k // 2, rng))):
                    rows.append({"scenario": scen, "beta": beta, "rep": rep, "k": k, "pairs": len(pairs),
                                 "design": design, **_fit(u, pairs, beta, rng)})
            rows.append({"scenario": scen, "beta": beta, "rep": rep, "k": 11, "pairs": len(allp), "design": "full",
                         **_fit(u, allp, beta, rng)})
    return pd.DataFrame(rows)


def summarize_design(df: pd.DataFrame, seed: int, n_boot: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for (scen, k, design), g in df.groupby(["scenario", "k", "design"]):
        out.append({"scenario": scen, "k": k, "pairs": int(g.pairs.iloc[0]), "design": design,
                    "tau_mean": g.tau.mean(), "tau_p10": g.tau.quantile(.1), "top1": g.top1.mean(),
                    "top3": g.top3.mean()})
    s = pd.DataFrame(out)
    diffs = []
    for (scen, k), g in df[df.design != "full"].groupby(["scenario", "k"]):
        d = (g[g.design == "balanced"].set_index("rep").tau - g[g.design == "random"].set_index("rep").tau).to_numpy()
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        diffs.append({"scenario": scen, "k": k, "diff": d.mean(), "diff_lo": lo, "diff_hi": hi})
    return s.merge(pd.DataFrame(diffs), on=["scenario", "k"], how="left")


# ---------------------------------------------------------------- 2) 무성의 응답 선별
# 05-1 가상 시나리오와 같은 분산 구성 (점수 단위): 잡음 분산 1, 평가자 엄격도 0.1, 합의된 판단은 ICC(1)로 정한다.
# 잡음의 절반은 평가자 고유의 지속적 취향(같은 평가자의 점수와 선택에 함께 작용), 절반은 순간 잡음으로 둔다 (가정).
ICC_SCEN = {"low": 0.2, "mid": 0.4, "high": 0.6}
SPLIT = {"face": 0.5, "design": 0.2, "inter": 0.3}
RATER_VAR, NOISE_VAR, PERSIST = 0.1, 1.0, 0.5
CARELESS = ("straight", "random", "late")  # 한 값만 / 전부 무작위 / 처음 2블록만 성실하고 나머지 무작위
NOISY_SCALE = 2.0  # 정직하지만 판단이 흔들리는 평가자: 잡음 SD 2배
# 선별 규칙 Q1·Q2와 ICC(1)은 공통 모듈(rater_reliability)에 있다 (05-5에서도 쓴다)


def simulate_general(assign: pd.DataFrame, plan: pd.DataFrame, icc: float, kinds: dict[str, str],
                     seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """본 평가(session 1)만. kinds: rater_id → honest | noisy | straight | random | late.
    난수는 (seed, 블록)마다 따로 뽑아, 다른 평가자의 유형을 바꿔도 정직한 평가자의 데이터는 그대로다."""
    rng = np.random.default_rng(seed)
    faces, slots = sorted(plan.face_id.unique()), sorted(plan.slot.unique())
    c = icc / (1 - icc) * (RATER_VAR + NOISE_VAR)
    face = dict(zip(faces, rng.normal(0, np.sqrt(c * SPLIT["face"]), len(faces)), strict=True))
    design = dict(zip(slots, rng.normal(0, np.sqrt(c * SPLIT["design"]), len(slots)), strict=True))
    truth = {r.candidate_id: face[r.face_id] + design[r.slot] + rng.normal(0, np.sqrt(c * SPLIT["inter"]))
             for r in plan.itertuples()}
    by_face = plan.groupby("face_id").candidate_id.apply(list).to_dict()
    raters = sorted(assign.rater_id.unique())
    sev = {x: float(np.random.default_rng([seed, i, 1]).normal(0, np.sqrt(RATER_VAR))) for i, x in enumerate(raters)}
    straight = {x: int(np.random.default_rng([seed, i, 2]).integers(3, 6)) for i, x in enumerate(raters)}
    rat, cho = [], []
    a1 = assign[assign.session == 1].reset_index(drop=True)
    a1["block"] = a1.groupby("rater_id").cumcount()
    for aid, r in enumerate(a1.itertuples()):
        g = np.random.default_rng([seed, aid, 3])
        kind = kinds.get(r.rater_id, "honest")
        if kind == "late":
            kind = "honest" if r.block < 2 else "random"
        cids = by_face[r.face_id]
        scale = NOISY_SCALE if kind == "noisy" else 1.0
        if kind in ("honest", "noisy"):
            persist = g.normal(0, scale * np.sqrt(NOISE_VAR * PERSIST), len(cids))
            base = np.array([truth[x] for x in cids]) + sev[r.rater_id] + persist
            mom = scale * np.sqrt(NOISE_VAR * (1 - PERSIST))
            fit = np.clip(np.round(4 + base + g.normal(0, mom, len(cids))), 1, 7).astype(int)
            order = np.argsort(-(base + g.normal(0, mom, len(cids))))
        elif kind == "straight":
            fit = np.full(len(cids), straight[r.rater_id])
            order = g.permutation(len(cids))
        else:  # random
            fit = g.integers(1, 8, len(cids))
            order = g.permutation(len(cids))
        rat += [{"rater_id": r.rater_id, "assignment_id": aid, "candidate_id": x, "fit": int(v)}
                for x, v in zip(cids, fit, strict=True)]
        cho.append({"assignment_id": aid, "rater_id": r.rater_id, "best": [cids[i] for i in order[:3]],
                    "worst": [cids[i] for i in order[-3:]]})
    return pd.DataFrame(rat), pd.DataFrame(cho)


def screening(assign: pd.DataFrame, plan: pd.DataFrame, n_rep: int, seed: int,
              threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """반복마다 일반 평가자 30명 중 무성의 3명(유형별 1명)과 흔들리는 정직 평가자 3명을 무작위로 정한다.
    같은 난수로 '모두 정직' 데이터를 함께 만들어 오염 전 ICC와 비교한다."""
    raters = sorted(assign.rater_id.unique())
    per_rater, per_rep = [], []
    for scen, icc in ICC_SCEN.items():
        rng = np.random.default_rng(seed)
        for rep in range(n_rep):
            ids = rng.permutation(raters)
            kinds = {**dict(zip(ids[:3], CARELESS, strict=True)), **{x: "noisy" for x in ids[3:6]}}
            s = int(rng.integers(2**31))
            clean_kinds = {x: ("noisy" if k == "noisy" else "honest") for x, k in kinds.items()}
            r0, _ = simulate_general(assign, plan, icc, clean_kinds, s)
            r1, c1 = simulate_general(assign, plan, icc, kinds, s)
            sc = screen(r1, c1, threshold)
            sc["kind"] = [kinds.get(x, "honest") for x in sc.rater_id]
            sc["scenario"], sc["rep"] = scen, rep
            per_rater.append(sc)
            flagged = set(sc[sc.flag].rater_id)
            careless = set(ids[:3])
            per_rep.append({"scenario": scen, "rep": rep, "icc_clean": icc1_long(r0), "icc_contaminated": icc1_long(r1),
                            "icc_screened": icc1_long(r1[~r1.rater_id.isin(flagged)]),
                            "icc_oracle": icc1_long(r1[~r1.rater_id.isin(careless)]), "n_flagged": len(flagged)})
    return pd.concat(per_rater, ignore_index=True), pd.DataFrame(per_rep)


def summarize_screening(per_rater: pd.DataFrame, per_rep: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rate = per_rater.groupby(["scenario", "kind"]).agg(n=("flag", "size"), flagged=("flag", "mean"),
                                                       q1=("q1", "mean"), q2=("q2", "mean"),
                                                       consistency_median=("consistency", "median"),
                                                       consistency_p05=("consistency",
                                                                        lambda s: s.quantile(.05))).reset_index()
    icc = per_rep.groupby("scenario").agg(
        icc_clean=("icc_clean", "mean"), icc_contaminated=("icc_contaminated", "mean"),
        icc_screened=("icc_screened", "mean"), icc_oracle=("icc_oracle", "mean"),
        flagged_mean=("n_flagged", "mean")).reset_index()
    icc["icc_true"] = icc.scenario.map(ICC_SCEN)
    return rate, icc
