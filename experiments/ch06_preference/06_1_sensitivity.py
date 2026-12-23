"""06-1~06-3 보완(사후 분석): 응답 방식을 바꾸면 결론이 유지되는가, 고객 수와 고객당 쌍 수 중 무엇을 늘려야 하는가.

    uv run python experiments/ch06_preference/06_1_sensitivity.py [--reps 100] [--workers 8]

1. 응답 방식 (π = 0.5, 고객 30명). 06장 세계는 본인 평가 P와 쌍 선택을 같은 효용 u에서 만든다. 이것을 깨 본다
   base  : 06장 그대로 (로지스틱 선택)
   lapse : 선택의 15%를 효용과 무관하게 무작위로
   dead  : 효용 차이가 0.5보다 작으면 무작위, 크면 06장 그대로 (구별 못 하는 구간)
   gap   : P를 u가 아니라 √0.7·u + √0.3·(u와 무관한 값)에서 만든다 (평점과 선택의 괴리)
   방법마다 고객에게 받는 응답 수를 함께 적는다
2. 검증 규모 (π = 0.5): 학습 − 고정 가중치의 검증 쌍 정확도 차이를 고객 수 N과 고객당 검증 쌍 수 m을 따로 바꾸며 잰다
   검출 = 고객 단위 짝 t검정(양측 5%)에서 학습 > 고정
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import engine as en
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

FIXED = np.array([0.20, 0.15, 0.25, 0.25, 0.15])  # G, S, E, P, I
WORLDS = ("base", "lapse", "dead", "gap")
N_CLIENT, M_TEST = (30, 45, 60, 90), (16, 32, 48)
PI = 0.5
I_, J_ = np.triu_indices(12, 1)


def respond(d: pf.Draw, faces: pf.Faces, kind: str, rng: np.random.Generator, rng_lapse: np.random.Generator) -> None:
    """응답만 다시 만든다 (취향은 그대로). 무작위 선택 추첨은 따로 뽑아 다른 난수의 순서를 바꾸지 않는다."""
    for f in faces.face_ids:
        u, sch = d.u[f], d.pairs[f]
        li, ri = pf.pair_index(sch, faces.cids[f])
        du, coin = u[li] - u[ri], rng.random(len(sch)) < 0.5
        y = rng.random(len(sch)) < pf.sigmoid(2.0 * du)
        z, noise = pf.zscore_within(rng.normal(size=12)), rng.normal(0, 0.8, 12)
        if kind == "lapse":
            y = np.where(rng_lapse.random(len(sch)) < 0.15, coin, y)
        elif kind == "dead":
            y = np.where(np.abs(du) < 0.5, coin, y)
        lat = np.sqrt(0.7) * u + np.sqrt(0.3) * z if kind == "gap" else u
        sch["y"] = y.astype(int)
        d.P[f] = np.clip(np.round(4 + 1.2 * lat + noise), 1, 7)


def pooled(C, data, fids, cols):
    keep = {f: data[f][3] != "repeat" for f in fids}
    D = np.vstack([pf.diff(C[f][:, cols], *data[f][:2])[keep[f]] for f in fids])
    return pf.logit_map(D, np.concatenate([data[f][2][keep[f]] for f in fids]), 1e-3)[0]


def part1(r: int) -> list[dict]:
    ids = en.face_ids()
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, 5, SEED)
    out = []
    for kind in WORLDS:
        d = pf.draw(faces, pf.World(personal=PI), np.random.default_rng([SEED, 61, r]))
        # 방식끼리 같은 난수 (lapse 추첨만 별도 난수열)
        respond(d, faces, kind, np.random.default_rng([SEED, 611, r]), np.random.default_rng([SEED, 612, r]))
        data = pf.client_data(faces, d)
        C = {f: pf.components(d, f) for f in ids}
        F = {f: np.column_stack([faces.X.loc[faces.cids[f]].to_numpy(), C[f][:, [0, 1, 2, 4]]]) for f in ids}
        rows = []
        for k in range(5):
            tr = [f for f in ids if folds[f] != k]
            w_all = pooled(C, data, tr, list(range(5)))
            keep = {f: data[f][3] != "repeat" for f in tr}
            w_com = pf.logit_map(np.vstack([pf.diff(F[f], *data[f][:2])[keep[f]] for f in tr]),
                                 np.concatenate([data[f][2][keep[f]] for f in tr]), 1.0)[0]
            for f in (f for f in ids if folds[f] == k):
                li, ri, y, sp = data[f]
                te, tri = sp == "test", np.flatnonzero(sp == "train")
                com, bfs = F[f] @ w_com, C[f] @ w_all

                def corr(base, n, li=li, ri=ri, y=y, tri=tri):
                    ix = tri[:n]
                    return base + pf.logit_map(pf.diff(np.eye(12), li[ix], ri[ix]), y[ix], 0.5,
                                               offset=base[li[ix]] - base[ri[ix]])[0]
                sc = {("고정 BFS", 13): C[f] @ FIXED, ("P 하나", 12): C[f][:, 3], ("학습 BFS", 13): bfs,
                      ("공통만", 1): com, ("공통 + 쌍", 13): corr(com, 12), ("공통 + 쌍", 33): corr(com, 32),
                      ("학습 BFS + 쌍", 45): corr(bfs, 32)}
                rows += [{"model": m, "responses": n, "true_acc": pf.true_acc(s, d.u[f]),
                          "acc": pf.pair_acc(s, li[te], ri[te], y[te])} for (m, n), s in sc.items()]
        g = pd.DataFrame(rows).groupby(["model", "responses"]).mean().reset_index()
        out += g.assign(world=kind, rep=r).to_dict("records")
    return out


def part2(r: int) -> list[dict]:
    base = pf.Faces.load(en.face_ids())
    n_all = max(N_CLIENT)
    cl = [f"K{i:03d}" for i in range(n_all)]
    face_of = {c: base.face_ids[i % 30] for i, c in enumerate(cl)}
    ff = pf.Faces(cl, base.plan, base.X, base.geom.loc[[face_of[c] for c in cl]].set_index(pd.Index(cl)))
    for i, c in enumerate(cl):
        ff.cids[c] = base.cids[face_of[c]]
        ff.schedule[c] = pafd.pair_schedule(ff.cids[c], pf.K_PAIR, pf.N_REPEAT, seed=7000 + i)
    folds = pafd.face_folds(base.face_ids, 5, SEED)
    d = pf.draw(ff, pf.World(personal=PI), np.random.default_rng([SEED, 62, r]))
    data, C = pf.client_data(ff, d), {c: pf.components(d, c) for c in cl}
    rng = np.random.default_rng([SEED, 622, r])
    test = {}
    for c in cl:  # 검증 쌍은 66쌍에서 새로 뽑고 응답도 새로 만든다. 학습은 다른 얼굴의 고객으로만 한다
        ix = rng.permutation(66)[:max(M_TEST)]
        li, ri = I_[ix], J_[ix]
        test[c] = li, ri, (rng.random(len(ix)) < pf.sigmoid(2.0 * (d.u[c][li] - d.u[c][ri]))).astype(int)
    out = []
    for n in N_CLIENT:
        use, dd = cl[:n], {m: [] for m in M_TEST}
        for k in range(5):
            w = pooled(C, data, [c for c in use if folds[face_of[c]] != k], list(range(5)))
            for c in (c for c in use if folds[face_of[c]] == k):
                li, ri, y = test[c]
                for m in M_TEST:
                    dd[m].append(pf.pair_acc(C[c] @ w, li[:m], ri[:m], y[:m])
                                 - pf.pair_acc(C[c] @ FIXED, li[:m], ri[:m], y[:m]))
        for m in M_TEST:
            t = stats.ttest_1samp(dd[m], 0)
            out.append({"rep": r, "N": n, "m": m, "diff": float(np.mean(dd[m])), "sd_client": float(np.std(dd[m], ddof=1)),
                        "hit": bool(t.pvalue < 0.05 and t.statistic > 0)})
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--reps2", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run_dir = start_run("06_1_sensitivity", models={}, data={"faces": "synthetic_v1 30명 (후보 설계 05-1, 얼굴 기하 03-1)"},
                        params={"reps": a.reps, "reps2": a.reps2, "pi": PI, "worlds": WORLDS, "N": N_CLIENT, "m": M_TEST,
                                "status": "사후 분석 (가설 없음)"})
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        p1 = pd.DataFrame([x for y in ex.map(part1, range(a.reps)) for x in y])
        p2 = pd.DataFrame([x for y in ex.map(part2, range(a.reps2)) for x in y])
    p1.to_csv(run_dir / "responses.csv", index=False, encoding="utf-8-sig")
    p2.to_csv(run_dir / "sample_size.csv", index=False, encoding="utf-8-sig")
    s1 = [{"world": k[0], "model": k[1], "responses": int(k[2]),
           **{f"{c}{s}": round(v, 4) for c in ("true_acc", "acc") for s, v in zip(("", "_lo", "_hi"), pf.ci(g[c]), strict=True)}}
          for k, g in p1.groupby(["world", "model", "responses"])]
    s2 = []
    for (n, m), g in p2.groupby(["N", "m"]):
        mean, lo, hi = pf.ci(g["diff"])
        ci = stats.binomtest(int(g.hit.sum()), len(g)).proportion_ci(method="wilson")
        s2.append({"N": int(n), "m": int(m), "pairs": int(n * m), "diff": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                   "power": round(float(g.hit.mean()), 4), "p_lo": round(float(ci.low), 4), "p_hi": round(float(ci.high), 4)})
    finish_run(run_dir, summary={"responses": s1, "sample_size": s2, "minutes": round((time.time() - t0) / 60, 2)})
    print(pd.DataFrame(s1).pivot_table(index=["model", "responses"], columns="world", values="true_acc").to_string())
    print(pd.DataFrame(s2).to_string(index=False))
    print(f"{(time.time() - t0) / 60:.1f}분")


if __name__ == "__main__":
    main()
