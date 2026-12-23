"""06-3·06-5 보완(사후 분석): 라플라스 근사로 고른 다음 질문이 중요도 표집으로 고른 질문과 같은가.

    uv run python experiments/ch06_preference/06_3_query_check.py [--reps 10] [--workers 8]

06-3은 MCMC를 한 세계에서만 대조했고, 06-5의 질문 선택은 라플라스 평균·공분산을 쓴다. 공통 점수와 τ를 고정하면 고객 한 명의
b는 12차원이라, 라플라스 근사를 제안분포(자유도 5의 다변량 t)로 하는 중요도 표집으로 사후분포를 더 세밀하게 계산할 수 있다.
- 같은 응답 이력(라플라스 BALD로 물은 이력)에서 n = 0~11의 다음 질문을 두 방법으로 고른다
  exact: H[E p] − E[H p]를 표본으로 계산.  floor: 독립 표본 두 벌의 exact끼리 비교 (표집 오차만으로 갈리는 정도)
- 고른 질문의 정보량 손실 = 1 − exact 정보량(라플라스 선택) / exact 정보량(exact 선택)
- top1_tv: 최선 후보 분포 P(1위 = j)의 총변동 거리 (듀얼 톰슨 표집이 쓰는 분포)
- 두 방법으로 각각 끝까지 물었을 때 n = 8·12의 참 순서 일치율·Top-1 (응답 난수는 같음)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import engine as en
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

_spec = importlib.util.spec_from_file_location("m065", Path(__file__).with_name("06_5_active_learning.py"))
m065 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m065)
N_MAX, N_DRAW, DF = 12, 20000, 5


def posterior(cl, rng) -> tuple[np.ndarray, np.ndarray, float]:
    """중요도 표집으로 얻은 b의 사후분포 표본 (표본, 가중치, 유효 표본 비율)."""
    if not cl.L:
        return rng.standard_normal((N_DRAW, 12)) * cl.tau, np.full(N_DRAW, 1 / N_DRAW), 1.0
    Lc = np.linalg.cholesky(cl.S)
    z = rng.standard_normal((N_DRAW, 12)) / np.sqrt(rng.chisquare(DF, N_DRAW) / DF)[:, None]
    b = cl.m + z @ Lc.T
    logq = -(DF + 12) / 2 * np.log1p((z**2).sum(1) / DF)
    L, R, Y = np.array(cl.L), np.array(cl.R), np.array(cl.Y)
    e = cl.common[L] - cl.common[R] + b[:, L] - b[:, R]
    logp = -(b**2).sum(1) / (2 * cl.tau**2) - np.logaddexp(0, np.where(Y == 1, -e, e)).sum(1)
    lw = logp - logq
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return b, w, float(1 / (w**2).sum() / N_DRAW)


def exact_info(cl, b, w) -> np.ndarray:
    i, j = np.array(cl.pool).T
    p = pf.sigmoid(cl.common[i] - cl.common[j] + b[:, i] - b[:, j])
    return m065.h2(w @ p) - w @ m065.h2(p)


def one(args) -> tuple[list, list]:
    pi, r = args
    ids = en.face_ids()
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, 5, SEED)
    w = pf.World(personal=pi)
    d = pf.draw(faces, w, np.random.default_rng([SEED, int(pi * 100), r]))  # 06-5와 같은 세계
    data = pf.client_data(faces, d)
    F = {f: np.column_stack([faces.X.loc[faces.cids[f]].to_numpy(), pf.components(d, f, m065.NOP)]) for f in ids}
    sel, fin = [], []
    for k in range(5):
        tau, wc = pf.hier_fit([f for f in ids if folds[f] != k], F, data)
        for f in (f for f in ids if folds[f] == k):
            li, ri, _, sp = data[f]
            tst = {(min(a, b), max(a, b)) for a, b in zip(li[sp == "test"], ri[sp == "test"], strict=True)}
            pool = [(i, j) for i in range(12) for j in range(i + 1, 12) if (i, j) not in tst]
            rng = np.random.default_rng([SEED, 63, r, int(pi * 100), ids.index(f)])
            ur = {p: float(rng.random()) for p in pool}
            for strat in ("laplace", "exact"):
                cl = m065.Client(F[f] @ wc, tau, pool, ur, [])
                for n in range(N_MAX + 1):
                    if n in (8, 12):
                        s = cl.common + cl.m
                        fin.append({"pi": pi, "rep": r, "face": f, "strategy": strat, "n": n,
                                    "true_acc": pf.true_acc(s, d.u[f]), "top1": pf.top_hit(s, d.u[f], 1)})
                    if n == N_MAX:
                        break
                    b, wt, ess = posterior(cl, rng)
                    info = exact_info(cl, b, wt)
                    ie = int(np.argmax(info))
                    if strat == "exact":
                        pick = cl.pool[ie]
                    else:
                        il = int(np.argmax(m065.bald(*cl.moments(cl.pool))))
                        b2, w2, _ = posterior(cl, rng)
                        i2 = exact_info(cl, b2, w2)
                        top = np.bincount(np.argmax(cl.common + b, 1), weights=wt, minlength=12)
                        bl = cl.m + rng.standard_normal((N_DRAW, 12)) @ np.linalg.cholesky(cl.S).T
                        tl = np.bincount(np.argmax(cl.common + bl, 1), minlength=12) / N_DRAW
                        sel.append({"pi": pi, "rep": r, "face": f, "n": n, "same": il == ie,
                                    "floor": int(np.argmax(i2)) == ie, "loss": 1 - i2[il] / i2[ie],
                                    "rank": int((i2 > i2[il]).sum()) + 1, "ess": ess,
                                    "top1_tv": float(np.abs(top - tl).sum() / 2)})
                        pick = cl.pool[il]
                    cl.ask(pick, d.u[f], w.kappa)
                    cl.update()
    return sel, fin


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run_dir = start_run("06_3_query_check", models={}, data={"faces": "synthetic_v1 30명", "clients": 30},
                        params={"reps": a.reps, "scenarios": m065.SCEN, "n_max": N_MAX, "draws": N_DRAW, "t_df": DF,
                                "status": "사후 분석 (가설 없음)"})
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, [(pi, r) for r in range(a.reps) for pi in m065.SCEN]))
    sel, fin = pd.DataFrame([x for s, _ in out for x in s]), pd.DataFrame([x for _, f in out for x in f])
    sel.to_csv(run_dir / "selection.csv", index=False, encoding="utf-8-sig")
    fin.to_csv(run_dir / "final.csv", index=False, encoding="utf-8-sig")
    cols = ["same", "floor", "loss", "rank", "ess", "top1_tv"]
    p = fin.groupby(["pi", "n", "rep", "strategy"])[["true_acc", "top1"]].mean().unstack("strategy")
    dd = []
    for (pi, n), g in p.groupby(level=[0, 1]):
        for met in ("true_acc", "top1"):
            x = (g[(met, "exact")] - g[(met, "laplace")]).to_numpy()
            se, tq = x.std(ddof=1) / np.sqrt(len(x)), stats.t.ppf(0.975, len(x) - 1)  # 반복 수가 적어 t 분포를 쓴다
            dd.append({"pi": pi, "n": n, "metric": met, "laplace": round(float(g[(met, "laplace")].mean()), 4),
                       "exact": round(float(g[(met, "exact")].mean()), 4), "diff": round(float(x.mean()), 4),
                       "lo": round(float(x.mean() - tq * se), 4), "hi": round(float(x.mean() + tq * se), 4)})
    summary = {"overall": sel[sel.n > 0][cols].mean().round(4).to_dict(), "min_ess": round(float(sel.ess.min()), 4),
               "loss_p95": round(float(sel[sel.n > 0].loss.quantile(0.95)), 4),
               "by_n": sel.groupby("n")[cols].mean().round(4).reset_index().to_dict("records"),
               "by_pi": sel[sel.n > 0].groupby("pi")[cols].mean().round(4).reset_index().to_dict("records"),
               "final": dd, "questions": len(sel), "minutes": round((time.time() - t0) / 60, 2)}
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
