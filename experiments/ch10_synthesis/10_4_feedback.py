"""10-4 실제 서비스 피드백 연구: 상담에서 고객이 고른 스타일과 시술 뒤 만족을 엔진이 다시 배울 때 생기는 문제.

실제 고객 자료가 아직 없으므로, 06장의 가상 취향 세계에서 "서비스 운영"을 흉내 낸다 (06·09-4와 같은 원칙).
세계의 재료 중 후보 디자인 파라미터와 얼굴 기하는 실제 값이고, 고객의 취향·선택·만족만 가상이다.

운영 흐름 (한 세계에서 고객 600명이 차례로 방문)
1. 방문 고객의 얼굴은 합성 인물 30명 중 하나 (같은 얼굴형의 다른 사람이 계속 온다). 효용 u는 06장 세계와 같은 식
2. 엔진이 후보 12개 중 3개를 보여 준다
   - greedy  : 현재 점수 상위 3개
   - explore : 상위 2개 + 나머지 10개 중 무작위 1개 (탐색 슬롯, 자리는 무작위)
3. 고객은 보여 준 3개 중 하나를 고른다: P(j) ∝ exp(κ(u_j + δ·강도_j + 자리 효과)), κ = 2, 자리 효과 (0.3, 0.15, 0)
   δ = 선택 순간의 "또렷함 쏠림" (만족에는 없는 몫). δ = 0이면 고르는 기준과 만족 기준이 같다
4. 시술 뒤 고른 스타일 하나에 대해서만 만족(1~7)을 남긴다: 06장 어울림 응답과 같은 식(4 + 1.2u + 잡음 0.8)
5. 고객 50명마다 엔진을 다시 학습한다 (월 단위 재학습을 흉내 냄)
   - choice  : 보여 준 3개 중 무엇을 골랐는지로 조건부 로짓 (보여 준 집합 조건)
   - outcome : 고른 스타일의 만족만으로 능형 회귀
   특성은 08장 엔진과 같은 X(디자인) + XG(디자인 × 얼굴 기하) + G(형태 규칙 점수) 31개,
   사전 평균은 "G 계수 1, 나머지 0" (학습 전에는 형태 규칙 순위 = 08장 엔진의 출발점), 사전 정밀도 1
6. 공통 난수: 방문 순서·고객 취향·선택 난수(굼벨)·만족 잡음·탐색 슬롯을 세계마다 미리 뽑아 모든 정책·학습 방식이 공유한다

지표
- 엔진 점수의 NDCG@3 (집단 만족 기준 S, 얼굴 30개 평균): 재학습 시점마다
- 방문 고객의 실제 효용 u (고른 스타일): 600명 누적 평균 = 운영 중 고객이 받은 결과

    uv sync --extra features --extra ontology
    uv run python experiments/ch10_synthesis/10_4_feedback.py [--worlds 50]

가설 (실행 전에 고정, 가상 세계 기준)
- H10-4a (피드백 고리) δ = 0, choice: 고객 600명 뒤 NDCG@3에서 explore가 greedy보다 높다 (차이 95% 범위가 0 제외)
- H10-4b (탐색 비용) δ = 0, choice: 600명 누적 평균 u에서 greedy - explore의 95% 범위 상한 < 0.05
- H10-4c (선택 ≠ 만족) δ = 0.5, explore: 600명 뒤 NDCG@3에서 outcome이 choice보다 높다 (차이 95% 범위가 0 제외)
- H10-4d (학습 효과) δ = 0, explore + choice: 600명 뒤 NDCG@3 - 학습 전(형태 규칙만) 95% 범위 하한 > 0.05
"95% 범위"는 06장과 같이 세계 50개에 걸친 값의 2.5~97.5% 분위다 (평균의 신뢰구간이 아니다).

사후 탐색 (가설 판정 뒤 추가): δ = 1(쏠림 2배)에서 explore의 choice·outcome, 얼굴 안 강도~S 상관,
세계별로 학습 뒤가 학습 전보다 나빠진 비율. 본 결과는 미리 뽑은 난수만 쓰므로 사후 탐색을 더해도 바뀌지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

from aesthetic_intel import engine as en
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run

SEED = 0
N_CUST, REFIT, K_SHOW = 600, 50, 3
POS = np.array([0.3, 0.15, 0.0])  # 자리 효과 (가정: 첫 자리를 더 고른다)
DELTAS = (0.0, 0.5)
POLICIES = ("greedy", "explore")
LEARNERS = ("choice", "outcome")
BLOCKS = ("X", "XG", "G")
LAM = 1.0
POST_DELTA = 1.0  # 사후 탐색
HYP = {
    "H10-4a": "δ = 0, choice: 600명 뒤 NDCG@3 explore - greedy > 0 (95% 범위 0 제외)",
    "H10-4b": "δ = 0, choice: 600명 누적 평균 u greedy - explore 상한 < 0.05",
    "H10-4c": "δ = 0.5, explore: 600명 뒤 NDCG@3 outcome - choice > 0 (95% 범위 0 제외)",
    "H10-4d": "δ = 0, explore + choice: 600명 뒤 NDCG@3 - 학습 전 하한 > 0.05",
}


def softmax_fit(Phi: np.ndarray, ch: np.ndarray, m: np.ndarray) -> np.ndarray:
    """조건부 로짓 MAP. Phi: (n, 3, p), ch: 고른 자리 (n,), 사전 N(m, I/LAM)."""
    idx = np.arange(len(ch))

    def f(b):
        z = Phi @ b
        zm = z.max(1, keepdims=True)
        lse = zm[:, 0] + np.log(np.exp(z - zm).sum(1))
        pr = np.exp(z - lse[:, None])
        nll = -(z[idx, ch] - lse).sum() + LAM / 2 * ((b - m) ** 2).sum()
        g = -(Phi[idx, ch] - (pr[..., None] * Phi).sum(1)).sum(0) + LAM * (b - m)
        return nll, g

    return minimize(f, m, jac=True, method="L-BFGS-B").x


def ridge_fit(Phi: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """만족 회귀 MAP. 절편은 벌점 없음. 돌려주는 값은 절편을 뺀 계수."""
    A = np.column_stack([np.ones(len(y)), Phi])
    P = LAM * np.eye(A.shape[1])
    P[0, 0] = 0.0
    mm = np.r_[0.0, m]
    return np.linalg.solve(A.T @ A + P, A.T @ y + P @ mm)[1:]


def one_world(r: int, faces: pf.Faces, w: pf.World) -> dict:
    seed = SEED + 1000 * r
    d = pf.draw(faces, w, np.random.default_rng(seed))
    curv = np.random.default_rng(seed).uniform(0.5, 1.5, len(pf.CONT))  # draw()의 첫 난수와 같다
    fids = faces.face_ids
    X = {f: faces.X.loc[faces.cids[f]].to_numpy() for f in fids}
    Phi = {f: en.features(BLOCKS, X[f], faces.geom.loc[f].to_numpy(), {"G": d.G[f]})[0] for f in fids}
    p = Phi[fids[0]].shape[1]
    m = np.zeros(p)
    m[-1] = 1.0  # G 계수
    inten = {f: pf.zscore_within(np.where(X[f][:, 0] == 1, -1.5, X[f][:, 6] + 0.5 * X[f][:, 8])) for f in fids}

    rng = np.random.default_rng(seed + 1)
    seq = rng.integers(0, len(fids), N_CUST)
    U = np.array([pf._person(rng, w, X[fids[i]], curv, d.S[fids[i]], w.personal)[0] for i in seq])
    gum = rng.gumbel(size=(N_CUST, 12))
    sat_noise = rng.normal(0, 0.8, N_CUST)
    ex_pick = rng.random(N_CUST)
    ex_pos = rng.integers(0, K_SHOW, N_CUST)

    def ndcg(b):
        return float(np.mean([pf.ndcg(Phi[f] @ b, d.S[f], 3) for f in fids]))

    def simulate(delta: float, pol: str, lrn: str) -> dict:
        b = m.copy()
        log_phi, log_ch, sat_phi, sat_y, got = [], [], [], [], []
        curve = [ndcg(b)]
        for t in range(N_CUST):
            f = fids[seq[t]]
            order = np.argsort(-(Phi[f] @ b), kind="stable")
            shown = list(order[:K_SHOW])
            if pol == "explore":
                rest = order[K_SHOW - 1:]
                extra = rest[int(ex_pick[t] * len(rest))]
                shown = list(order[:K_SHOW - 1])
                shown.insert(int(ex_pos[t]), extra)
            shown = np.array(shown)
            k = int(np.argmax(w.kappa * (U[t][shown] + delta * inten[f][shown] + POS) + gum[t][shown]))
            j = shown[k]
            got.append(U[t][j])
            log_phi.append(Phi[f][shown])
            log_ch.append(k)
            s = np.clip(np.round(4 + 1.2 * U[t][j] + sat_noise[t]), 1, 7)
            sat_phi.append(Phi[f][j])
            sat_y.append((s - 4) / 1.2)
            if (t + 1) % REFIT == 0:
                if lrn == "choice":
                    b = softmax_fit(np.array(log_phi), np.array(log_ch), m)
                else:
                    b = ridge_fit(np.array(sat_phi), np.array(sat_y), m)
                curve.append(ndcg(b))
        return {"curve": curve, "u_mean": float(np.mean(got)), "u_first100": float(np.mean(got[:100]))}

    out = {"before": ndcg(m)}
    for delta in DELTAS:
        for pol in POLICIES:
            for lrn in LEARNERS:
                out[f"{delta}|{pol}|{lrn}"] = simulate(delta, pol, lrn)
    # 사후 탐색 (가설 판정 뒤 추가): 쏠림을 키운 δ = 1, 강도와 집단 취향의 얼굴 안 상관
    for lrn in LEARNERS:
        out[f"post|{POST_DELTA}|explore|{lrn}"] = simulate(POST_DELTA, "explore", lrn)
    out["corr_inten_S"] = float(np.mean([np.corrcoef(inten[f], d.S[f])[0, 1] for f in fids]))
    # 참고 기준: 집단 참값 S 상위 3개를 보여 줄 때 (학습이 완벽한 엔진), δ = 0
    ref = []
    for t in range(N_CUST):
        f = fids[seq[t]]
        shown = np.argsort(-d.S[f], kind="stable")[:K_SHOW]
        ref.append(U[t][shown[int(np.argmax(w.kappa * (U[t][shown] + POS) + gum[t][shown]))]])
    out["oracle_u_mean"] = float(np.mean(ref))
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=50)
    a = ap.parse_args()
    t0 = time.time()
    faces = pf.Faces.load(en.face_ids())
    w = pf.World()
    run_dir = start_run("10_4_feedback", models={},
                        data={"dataset": "synthetic_v1", "faces": len(faces.face_ids), "candidates": 12,
                              "customers_per_world": N_CUST, "worlds": a.worlds, "virtual": True},
                        params={"refit_every": REFIT, "shown": K_SHOW, "position_effect": POS.tolist(),
                                "deltas": list(DELTAS), "lambda": LAM, "blocks": list(BLOCKS),
                                "world": w.__dict__, "hypotheses": HYP})
    res = [one_world(r, faces, w) for r in range(a.worlds)]
    (run_dir / "worlds.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")

    def c3(v):
        return [round(x, 4) for x in pf.ci(v)]

    keys = [k for k in res[0] if "|" in k and not k.startswith("post")]
    cps = [REFIT * i for i in range(N_CUST // REFIT + 1)]
    S = {"before": c3([o["before"] for o in res]), "oracle_u_mean": c3([o["oracle_u_mean"] for o in res]),
         "checkpoints": cps, "combos": {}}
    for k in keys:
        cur = np.array([o[k]["curve"] for o in res])
        S["combos"][k] = {"ndcg": {str(c): c3(cur[:, i]) for i, c in enumerate(cps)},
                          "u_mean": c3([o[k]["u_mean"] for o in res]),
                          "u_first100": c3([o[k]["u_first100"] for o in res])}

    def fin(k):
        return np.array([o[k]["curve"][-1] for o in res])

    def um(k):
        return np.array([o[k]["u_mean"] for o in res])

    da = fin("0.0|explore|choice") - fin("0.0|greedy|choice")
    db = um("0.0|greedy|choice") - um("0.0|explore|choice")
    dc = fin("0.5|explore|outcome") - fin("0.5|explore|choice")
    dd = fin("0.0|explore|choice") - np.array([o["before"] for o in res])
    S["diff"] = {"a_explore_minus_greedy": c3(da), "b_greedy_minus_explore_u": c3(db),
                 "c_outcome_minus_choice_d05": c3(dc), "d_learned_minus_before": c3(dd)}
    S["verdict"] = {"H10-4a": bool(pf.ci(da)[1] > 0), "H10-4b": bool(pf.ci(db)[2] < 0.05),
                    "H10-4c": bool(pf.ci(dc)[1] > 0), "H10-4d": bool(pf.ci(dd)[1] > 0.05)}
    pk = [k for k in res[0] if k.startswith("post")]
    S["posthoc"] = {k: {"ndcg600": c3([o[k]["curve"][-1] for o in res]), "u_mean": c3([o[k]["u_mean"] for o in res])}
                    for k in pk}
    S["posthoc"]["outcome_minus_choice_d1"] = c3(fin(pk[1]) - fin(pk[0]))
    S["posthoc"]["corr_inten_S"] = c3([o["corr_inten_S"] for o in res])
    S["posthoc"]["share_worse_than_before"] = {k: round(float(np.mean(fin(k) < np.array([o["before"] for o in res]))), 3)
                                               for k in keys}
    S["posthoc"]["mean_diff"] = {"a": round(float(da.mean()), 4), "b": round(float(db.mean()), 4),
                                 "c": round(float(dc.mean()), 4), "d": round(float(dd.mean()), 4)}
    S["minutes"] = round((time.time() - t0) / 60, 1)
    finish_run(run_dir, S)
    print(json.dumps({k: S[k] for k in ("before", "oracle_u_mean", "diff", "verdict", "posthoc", "minutes")},
                     ensure_ascii=False, indent=1))
    for k in keys:
        print(k, S["combos"][k]["ndcg"]["0"], S["combos"][k]["ndcg"]["100"], S["combos"][k]["ndcg"]["600"],
              "u", S["combos"][k]["u_mean"])
    print(run_dir.name)


if __name__ == "__main__":
    main()
