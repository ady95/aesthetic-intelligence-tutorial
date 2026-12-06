"""06-1 Beauty Fit Score 기본 모델: 사람이 정한 가중치 vs 데이터로 학습한 가중치 vs 고객별 가중치 (가상 시나리오).

    uv sync --extra features
    uv run python experiments/ch06_preference/06_1_bfs.py [--reps 100]

BFS = 0.20 G + 0.15 S + 0.25 E + 0.25 P + 0.15 I 는 검증 전 가설이다. 사람 평가가 없으므로 aesthetic_intel.preference의
가상 취향 세계(후보 설계·얼굴 기하는 실제 값, 취향과 응답은 가상)에서 고객 30명 연구를 반복해 다음을 본다.
- 성분 (모두 고객의 12후보 안에서 표준화)
  G 형태 규칙 점수 / S 일반 평가자 5명 평균 어울림 / E 전문가 5명 평균 어울림 /
  P 고객 본인 어울림(평가 블록) / I 사전 문진의 원하는 인상과 후보 강도의 거리
- 과제: 고객의 쌍 비교 중 검증용 16쌍의 선택 예측 (05-4 일정, 3번째 쌍마다 검증용).
  가상 세계에서만 가능한 잡음 없는 지표(참 효용 순서 일치율 66쌍, NDCG@3, 참 최선 후보 Top-1·Top-3)도 함께
- 학습 가중치: 다른 고객의 쌍 비교로 로지스틱 회귀(성분 차이 → 선택), 얼굴 단위 5겹 교차검증
- 고객별 가중치: 고객 본인 학습용 32쌍으로 가중치를 다시 맞춤. 사전분포 평균 = 학습 가중치, 정밀도 λ = 3
- 시나리오: 고객 효용 중 개인 취향 몫 π = 0.25 / 0.5 / 0.75, 반복 100회

가설 (실행 전에 고정)
- H1-1 학습 가중치가 고정 가중치보다 검증 쌍 정확도가 높다 (반복 간 차이의 95% 범위가 0 제외, 세 시나리오 모두)
- H1-2 고정 가중치 BFS가 고객 본인 점수 P 하나보다 검증 쌍 정확도가 높다 (차이 95% 범위가 0 제외, 세 시나리오 모두)
- H1-3 고객 30명 연구 한 번으로 가중치를 안정적으로 추정한다: 학습 가중치 몫(|w| 합 대비)의 반복 간 95% 범위 폭이
  모든 성분에서 0.15 이하 (π = 0.5)
- H1-4 신규 고객(P 없음) 단계에서 학습 가중치가 고정 가중치와 일반 평가자 평균 S 하나보다 모두 높다
  (차이 95% 범위가 0 제외, 세 시나리오 모두)
- H1-5 고객별 가중치(다차원 벡터)가 단일 학습 가중치보다 검증 쌍 정확도가 높다
  (차이 95% 범위가 0 제외, π = 0.5·0.75)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

COMP = pf.COMPONENTS
FIXED = {"G": 0.20, "S": 0.15, "E": 0.25, "P": 0.25, "I": 0.15}
SCEN = (0.25, 0.5, 0.75)
N_REP, N_FOLD, LAMBDA = 100, 5, 3.0
HYP = {
    "H1-1": "학습 가중치 > 고정 가중치 (검증 쌍 정확도, 세 시나리오)",
    "H1-2": "고정 가중치 BFS > 고객 본인 점수 P 하나 (세 시나리오)",
    "H1-3": "가중치 몫의 반복 간 95% 범위 폭 ≤ 0.15 (π = 0.5, 모든 성분)",
    "H1-4": "신규 고객: 학습 가중치 > 고정 가중치, > S 하나 (세 시나리오)",
    "H1-5": "고객별 가중치 > 단일 학습 가중치 (π = 0.5·0.75)",
}


def evaluate(score: np.ndarray, d: pf.Draw, fid: str, li, ri, y) -> dict:
    m = pf.ranking_metrics(score, d.u[fid], li, ri, y)
    m.pop("ndcg5")
    return m


def one_rep(faces: pf.Faces, w: pf.World, rng: np.random.Generator, folds: dict[str, int]) -> tuple[list, dict]:
    d = pf.draw(faces, w, rng)
    C = {fid: pf.components(d, fid) for fid in faces.face_ids}
    data = pf.client_data(faces, d)

    def pooled(fids, cols):
        D = np.vstack([pf.diff(C[f][:, cols], *data[f][:2])[data[f][3] != "repeat"] for f in fids])
        y = np.concatenate([data[f][2][data[f][3] != "repeat"] for f in fids])
        return pf.logit_map(D, y, prior_prec=1e-3)[0]

    allc, noP = list(range(5)), [0, 1, 2, 4]
    rows = []
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        w_all, w_noP = pooled(tr, allc), pooled(tr, noP)
        for fid in (f for f in faces.face_ids if folds[f] == k):
            li, ri, y, sp = data[fid]
            te, trn = sp == "test", sp == "train"
            X = C[fid]
            fixed_noP = np.array([FIXED[c] for c in ("G", "S", "E", "I")]) / 0.75
            w_cl, _ = pf.logit_map(pf.diff(X, li[trn], ri[trn]), y[trn], LAMBDA, prior_mean=w_all)
            scores = {**{f"only_{c}": X[:, i] for i, c in enumerate(COMP)},
                      "fixed": X @ np.array([FIXED[c] for c in COMP]),
                      "learned": X @ w_all,
                      "fixed_noP": X[:, noP] @ fixed_noP,
                      "learned_noP": X[:, noP] @ w_noP,
                      "per_client": X @ w_cl,
                      "oracle": d.u[fid]}
            for m, s in scores.items():
                rows.append({"face": fid, "model": m, **evaluate(s, d, fid, li[te], ri[te], y[te])})
    # 전체 고객으로 맞춘 가중치 (가중치 해석용), 성분 상관, E를 뺐을 때 G 가중치
    w_full = pooled(faces.face_ids, allc)
    w_noE = pooled(faces.face_ids, [0, 1, 3, 4])
    R = np.mean([np.corrcoef(C[f].T) for f in faces.face_ids], 0)
    vif = np.diag(np.linalg.inv(R))
    extra = {**{f"w_{c}": float(v) for c, v in zip(COMP, w_full, strict=True)},
             **{f"share_{c}": float(abs(v) / np.abs(w_full).sum()) for c, v in zip(COMP, w_full, strict=True)},
             "w_G_noE": float(w_noE[0]), **{f"vif_{c}": float(v) for c, v in zip(COMP, vif, strict=True)},
             "r_GE": float(R[0, 2]), "r_GS": float(R[0, 1]), "r_SE": float(R[1, 2]), "r_PE": float(R[3, 2]),
             "goal_mean": float(np.mean(list(d.goal.values())))}
    return rows, extra


def simulate(reps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = [f.face_id for f in load_faces()]
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, N_FOLD, seed)
    out, ext = [], []
    for pi in SCEN:
        w = pf.World(personal=pi)
        for r in range(reps):
            rows, extra = one_rep(faces, w, np.random.default_rng([seed, int(pi * 100), r]), folds)
            df = pd.DataFrame(rows).groupby("model").mean(numeric_only=True).reset_index()
            df["scenario"], df["rep"] = pi, r
            out.append(df)
            ext.append({"scenario": pi, "rep": r, **extra})
    return pd.concat(out, ignore_index=True), pd.DataFrame(ext)


def summarize(reps: pd.DataFrame, ext: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for (sc, m), g in reps.groupby(["scenario", "model"]):
        row = {"scenario": sc, "model": m}
        for k in ("acc", "true_acc", "ndcg3", "top1", "top3"):
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = pf.ci(g[k])
        rows.append(row)
    summ = pd.DataFrame(rows)
    pairs = [("learned", "fixed"), ("fixed", "only_P"), ("learned_noP", "fixed_noP"),
             ("learned_noP", "only_S"), ("per_client", "learned"), ("learned", "only_P")]
    drows = []
    for sc, g in reps.groupby("scenario"):
        p = g.pivot(index="rep", columns="model", values="acc")
        t = g.pivot(index="rep", columns="model", values="true_acc")
        for a, b in pairs:
            m, lo, hi = pf.ci(p[a] - p[b])
            mt, lot, hit = pf.ci(t[a] - t[b])
            drows.append({"scenario": sc, "diff": f"{a} - {b}", "acc": m, "lo": lo, "hi": hi,
                          "true_acc": mt, "true_lo": lot, "true_hi": hit})
    diffs = pd.DataFrame(drows)
    wrows = []
    for sc, g in ext.groupby("scenario"):
        for col in [c for c in ext.columns if c not in ("scenario", "rep")]:
            m, lo, hi = pf.ci(g[col])
            wrows.append({"scenario": sc, "stat": col, "mean": m, "lo": lo, "hi": hi, "width": hi - lo})
    return summ, diffs, pd.DataFrame(wrows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    run_dir = start_run("06_1_bfs", models={},
                        data={"faces": "synthetic_v1 30명 (후보 설계 05-1, 얼굴 기하 03-1)", "clients": 30},
                        params={"world": pf.World().__dict__, "scenarios": SCEN, "reps": args.reps,
                                "fixed": FIXED, "lambda": LAMBDA, "folds": N_FOLD, "seed": args.seed,
                                "hypotheses": HYP})
    t0 = time.time()
    reps, ext = simulate(args.reps, args.seed)
    reps.to_csv(run_dir / "reps.csv", index=False, encoding="utf-8-sig")
    ext.to_csv(run_dir / "weights.csv", index=False, encoding="utf-8-sig")
    summ, diffs, wsum = summarize(reps, ext)
    for name, df in (("summary", summ), ("diffs", diffs), ("weights_summary", wsum)):
        df.to_csv(run_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    minutes = (time.time() - t0) / 60
    dd = diffs.set_index(["scenario", "diff"])
    ws = wsum.set_index(["scenario", "stat"])
    gt0 = lambda a, b, scs=SCEN: all(dd.loc[(s, f"{a} - {b}")].lo > 0 for s in scs)
    verdict = {
        "H1-1": gt0("learned", "fixed"),
        "H1-2": gt0("fixed", "only_P"),
        "H1-3": all(ws.loc[(0.5, f"share_{c}")].width <= 0.15 for c in COMP),
        "H1-4": gt0("learned_noP", "fixed_noP") and gt0("learned_noP", "only_S"),
        "H1-5": gt0("per_client", "learned", (0.5, 0.75)),
    }
    verdict = {k: bool(v) for k, v in verdict.items()}
    finish_run(run_dir, {"minutes": round(minutes, 2), "summary": summ.round(4).to_dict(orient="records"),
                         "diffs": diffs.round(4).to_dict(orient="records"),
                         "weights": wsum.round(4).to_dict(orient="records"), "verdict": verdict})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["scenario", "model", "acc", "acc_lo", "acc_hi", "true_acc", "ndcg3", "top1", "top3"]
    print(summ[cols].round(3).to_string(index=False))
    print(diffs.round(3).to_string(index=False))
    print(wsum.round(3).to_string(index=False))
    print(json.dumps(verdict, ensure_ascii=False))
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n{minutes:.1f}분, 결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
