"""06-5 Active Learning 기반 취향 학습: 다음에 어떤 쌍을 물을지 고르는 전략 비교 + RQ6 가상 시나리오 종합.

    uv sync --extra features
    uv run python experiments/ch06_preference/06_5_active_learning.py [--reps 100]

06-3의 계층 모형(결합 모형 공통 점수 + 후보별 개인 보정 b ~ N(0, τ²), τ는 경험적 베이즈)으로 고객의 취향을 갱신하면서
매번 다음 질문(후보 쌍)을 고른다. 질문 후보는 66쌍 중 검증용 16쌍을 뺀 50쌍이고, 같은 쌍은 다시 묻지 않는다.
- random     : 무작위
- schedule   : 05-4 균형 일정의 학습용 쌍을 정해진 순서대로 (현재 수집 설계)
- uncertain  : 현재 예측 확률이 0.5에 가장 가까운 쌍
- bald       : 답이 b에 대해 주는 정보량(상호정보량)이 가장 큰 쌍. 로지스틱을 프로빗으로 근사한 닫힌 식
               (Houlsby 외 2011의 BALD 근사)
- duel_ts    : 사후분포에서 두 번 뽑아 각각 1등인 후보끼리 비교 (Dueling Thompson sampling; 같은 후보면 두 번째 뽑기의
               2등). 이미 물은 쌍이면 1등 후보가 포함된 쌍 중 bald 값이 가장 큰 쌍
고객의 답은 가상 세계의 참 효용으로 만든다. 쌍마다 난수를 미리 정해 두어 전략끼리 같은 쌍에는 같은 답이 나오게 한다
(공통 난수). 지표는 질문 n = 0, 2, 4, 6, 8, 12, 16, 24개 뒤의 참 효용 순서 일치율·NDCG@3·Top-1·Top-3,
검증 16쌍 정확도 / π = 0.25·0.5·0.75 / 반복 100회

가설 (실행 전에 고정)
- H5-1 n = 8에서 bald의 참 순서 일치율이 random보다 높다 (차이 95% 범위가 0 제외, 세 시나리오)
- H5-2 n = 8에서 bald의 참 순서 일치율이 schedule(05-4 균형 일정)보다 높다 (차이 95% 범위가 0 제외, 세 시나리오)
- H5-3 n = 8에서 duel_ts의 Top-1 적중률이 schedule보다 높다 (차이 95% 범위가 0 제외, π = 0.5·0.75)
- H5-4 (RQ6 가상) 가장 좋은 전략으로 n = 8이면 Top-3 적중률이 질문 전(n = 0)보다 높다 (차이 95% 범위 하한 > 0.05, π = 0.5)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

SCEN = (0.25, 0.5, 0.75)
NS = (0, 2, 4, 6, 8, 12, 16, 24)
N_REP, N_FOLD = 100, 5
STRATS = ("random", "schedule", "uncertain", "bald", "duel_ts")
NOP = ("G", "S", "E", "I")
EYE = np.eye(12)
C_PROBIT = np.sqrt(np.pi * np.log(2) / 2)
HYP = {
    "H5-1": "n = 8 bald 참 순서 일치율 > random (세 시나리오)",
    "H5-2": "n = 8 bald 참 순서 일치율 > schedule (세 시나리오)",
    "H5-3": "n = 8 duel_ts Top-1 > schedule (π = 0.5·0.75)",
    "H5-4": "(RQ6 가상) 최선 전략 n = 8 Top-3 - n = 0 Top-3 하한 > 0.05 (π = 0.5)",
}


def h2(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def bald(mu: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """로지스틱 σ(z) ≈ Φ(√(π/8) z)로 바꾼 뒤 Houlsby 외(2011)의 프로빗 근사: H[E p] - E[H p] (비트)."""
    a = np.pi / 8
    m, v = mu * np.sqrt(a), s2 * a
    return h2(norm.cdf(m / np.sqrt(1 + v))) - C_PROBIT / np.sqrt(v + C_PROBIT**2) * np.exp(-m**2 / (2 * (v + C_PROBIT**2)))


class Client:
    """고객 한 명의 능동 학습 상태."""

    def __init__(self, common, tau, pool, u_rand, sched):
        self.common, self.tau = common, tau
        self.pool = list(pool)          # 아직 묻지 않은 (i, j)
        self.u_rand = u_rand            # (i, j) → 미리 정한 난수
        self.sched = list(sched)        # schedule 전략의 순서
        self.L, self.R, self.Y = [], [], []
        self.m, self.S = np.zeros(12), EYE * tau**2

    def update(self):
        if not self.L:
            return
        De = pf.diff(EYE, np.array(self.L), np.array(self.R))
        off = self.common[self.L] - self.common[self.R]
        self.m, H = pf.logit_map(De, np.array(self.Y), 1 / self.tau**2, offset=off)
        self.S = np.linalg.inv(H)

    def moments(self, pairs):
        i, j = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        mu = self.common[i] - self.common[j] + self.m[i] - self.m[j]
        s2 = self.S[i, i] + self.S[j, j] - 2 * self.S[i, j]
        return mu, s2

    def choose(self, strat: str, rng: np.random.Generator):
        if strat == "random":
            return self.pool[rng.integers(len(self.pool))]
        if strat == "schedule":
            while self.sched[0] not in self.pool:
                self.sched.pop(0)
            return self.sched[0]
        mu, s2 = self.moments(self.pool)
        if strat == "uncertain":
            p = pf.sigmoid(mu / np.sqrt(1 + np.pi * s2 / 8))
            return self.pool[int(np.argmin(np.abs(p - 0.5)))]
        if strat == "bald":
            return self.pool[int(np.argmax(bald(mu, s2)))]
        # duel_ts
        Lc = np.linalg.cholesky(self.S + 1e-9 * EYE)
        s1 = self.common + self.m + Lc @ rng.standard_normal(12)
        s2_ = self.common + self.m + Lc @ rng.standard_normal(12)
        a = int(np.argmax(s1))
        order = np.argsort(-s2_)
        b = int(order[0] if order[0] != a else order[1])
        pair = (min(a, b), max(a, b))
        if pair in self.pool:
            return pair
        cand = [p for p in self.pool if a in p] or self.pool
        mu, s2 = self.moments(cand)
        return cand[int(np.argmax(bald(mu, s2)))]

    def ask(self, pair, u, kappa):
        i, j = pair
        y = int(self.u_rand[pair] < pf.sigmoid(kappa * (u[i] - u[j])))
        self.pool.remove(pair)
        self.L.append(i)
        self.R.append(j)
        self.Y.append(y)


def one_rep(faces, w, rng, folds, seed) -> list[dict]:
    d = pf.draw(faces, w, rng)
    data = pf.client_data(faces, d)
    F = {f: np.column_stack([faces.X.loc[faces.cids[f]].to_numpy(), pf.components(d, f, NOP)])
         for f in faces.face_ids}
    rows = []
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        tau, w_com = pf.hier_fit(tr, F, data)
        for fid in (f for f in faces.face_ids if folds[f] == k):
            li, ri, yy, sp = data[fid]
            te = sp == "test"
            test_pairs = {(min(a, b), max(a, b)) for a, b in zip(li[te], ri[te], strict=True)}
            pool = [(i, j) for i in range(12) for j in range(i + 1, 12) if (i, j) not in test_pairs]
            sched = [(min(a, b), max(a, b)) for a, b in zip(li[sp == "train"], ri[sp == "train"], strict=True)]
            crng = np.random.default_rng([seed, k, faces.face_ids.index(fid), int(rng.integers(1 << 30))])
            u_rand = {p: float(crng.random()) for p in pool}
            u = d.u[fid]
            common = F[fid] @ w_com
            for s_i, strat in enumerate(STRATS):
                srng = np.random.default_rng([seed, k, faces.face_ids.index(fid), s_i, int(crng.integers(1 << 30))])
                cl = Client(common, tau, pool, u_rand, sched)
                for n in range(max(NS) + 1):
                    if n in NS:
                        score = common + cl.m
                        rows.append({"face": fid, "strategy": strat, "n": n, "tau": tau,
                                     **pf.ranking_metrics(score, u, li[te], ri[te], yy[te])})
                    if n < max(NS):
                        cl.ask(cl.choose(strat, srng), u, w.kappa)
                        cl.update()
    return rows


def simulate(reps: int, seed: int) -> pd.DataFrame:
    ids = [f.face_id for f in load_faces()]
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, N_FOLD, seed)
    out = []
    for pi in SCEN:
        w = pf.World(personal=pi)
        for r in range(reps):
            rows = one_rep(faces, w, np.random.default_rng([seed, int(pi * 100), r]), folds, seed)
            df = pd.DataFrame(rows).groupby(["strategy", "n"]).mean(numeric_only=True).reset_index()
            df["scenario"], df["rep"] = pi, r
            out.append(df)
    return pd.concat(out, ignore_index=True)


METRICS = ("acc", "true_acc", "ndcg3", "top1", "top3")


def summarize(reps: pd.DataFrame):
    rows = []
    for (sc, s, n), g in reps.groupby(["scenario", "strategy", "n"]):
        row = {"scenario": sc, "strategy": s, "n": n}
        for k in METRICS:
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = pf.ci(g[k])
        rows.append(row)
    drows = []
    for (sc, n), g in reps.groupby(["scenario", "n"]):
        for metric in ("true_acc", "top1", "top3", "ndcg3"):
            p = g.pivot(index="rep", columns="strategy", values=metric)
            for a in STRATS:
                for b in ("random", "schedule"):
                    if a != b:
                        m, lo, hi = pf.ci(p[a] - p[b])
                        drows.append({"scenario": sc, "n": n, "metric": metric, "diff": f"{a} - {b}",
                                      "mean": m, "lo": lo, "hi": hi})
    # 질문 전 대비 향상 (같은 반복 안의 짝지은 차이)
    for (sc, s), g in reps.groupby(["scenario", "strategy"]):
        base = g[g.n == 0].set_index("rep")
        for n in NS[1:]:
            cur = g[g.n == n].set_index("rep")
            for metric in ("true_acc", "top3", "top1"):
                m, lo, hi = pf.ci(cur[metric] - base[metric])
                drows.append({"scenario": sc, "n": n, "metric": metric, "diff": f"{s} - n0", "mean": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    run_dir = start_run("06_5_active_learning", models={},
                        data={"faces": "synthetic_v1 30명 (후보 설계 05-1, 얼굴 기하 03-1)", "clients": 30},
                        params={"world": pf.World().__dict__, "scenarios": SCEN, "ns": NS, "reps": args.reps,
                                "strategies": STRATS, "folds": N_FOLD, "seed": args.seed, "hypotheses": HYP})
    t0 = time.time()
    reps = simulate(args.reps, args.seed)
    reps.to_csv(run_dir / "reps.csv", index=False, encoding="utf-8-sig")
    summ, diffs = summarize(reps)
    summ.to_csv(run_dir / "summary.csv", index=False, encoding="utf-8-sig")
    diffs.to_csv(run_dir / "diffs.csv", index=False, encoding="utf-8-sig")
    minutes = (time.time() - t0) / 60
    dd = diffs.set_index(["scenario", "n", "metric", "diff"])
    ss = summ.set_index(["scenario", "strategy", "n"])
    best = max(STRATS, key=lambda s: ss.loc[(0.5, s, 8)].top3)
    verdict = {
        "H5-1": all(dd.loc[(s, 8, "true_acc", "bald - random")].lo > 0 for s in SCEN),
        "H5-2": all(dd.loc[(s, 8, "true_acc", "bald - schedule")].lo > 0 for s in SCEN),
        "H5-3": all(dd.loc[(s, 8, "top1", "duel_ts - schedule")].lo > 0 for s in (0.5, 0.75)),
        "H5-4": bool(dd.loc[(0.5, 8, "top3", f"{best} - n0")].lo > 0.05),
    }
    verdict = {k: bool(v) for k, v in verdict.items()}
    finish_run(run_dir, {"minutes": round(minutes, 2), "best_strategy_top3_n8": best,
                         "summary": summ.round(4).to_dict(orient="records"),
                         "diffs": diffs.round(4).to_dict(orient="records"), "verdict": verdict})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = ["scenario", "strategy", "n", "acc", "true_acc", "ndcg3", "top1", "top3"]
    print(summ[cols].round(3).to_string(index=False))
    sel = diffs[diffs.n.isin([4, 8, 12]) & diffs.metric.isin(["true_acc", "top1", "top3"])]
    print(sel.round(3).to_string(index=False))
    print("n = 8 Top-3 최선 전략(π = 0.5):", best)
    print(json.dumps(verdict, ensure_ascii=False))
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n{minutes:.1f}분, 결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
