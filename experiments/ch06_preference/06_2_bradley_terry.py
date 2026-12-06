"""06-2 Bradley-Terry 선호 학습: 공통 모형, 고객별 모형, 둘을 섞은 모형의 학습 곡선 (가상 시나리오).

    uv sync --extra features
    uv run python experiments/ch06_preference/06_2_bradley_terry.py [--reps 100]

고객이 쌍 비교에 n번 답했을 때(05-4 일정의 학습용 쌍을 앞에서부터 n개) 검증용 16쌍과 참 효용 순서를 얼마나
맞히는지 본다. 모든 모형은 P(왼쪽 선택) = σ(점수_왼쪽 - 점수_오른쪽)인 Bradley-Terry 꼴이고, 로지스틱 MAP로 맞춘다.
- common      공통 모형: 다른 고객(얼굴 단위 5겹)의 쌍 비교 전부로 맞춘 특성 BT.
              특성 = 디자인 18개 + 성분 G·S·E·I (고객 본인 평가 P는 쓰지 않는다 → 신규 고객에게 바로 쓸 수 있다)
- item        고객별 후보 BT: 후보 12개의 효용을 고객의 n쌍만으로 추정 (사전분포 N(0, 1/λ), λ = 0.25)
- item_mle    같은 모형, 거의 평평한 사전분포(λ = 0.01) — 적은 데이터에서 과적합되는 모습을 보이기 위해
- feat        고객별 특성 BT: 디자인 18개 가중치를 고객의 n쌍만으로 (λ = 1)
- hyb_item    공통 + 개인 보정: 공통 점수를 고정 오프셋으로 두고 후보별 보정을 n쌍으로 (λ = 0.5)
- hyb_feat    공통 + 개인 보정(특성): 디자인 가중치의 사전분포 평균을 공통 가중치로 두고 n쌍으로 (λ = 1)
- 비교 기준: 06-1의 평가 블록 기반 모형 rating12 (고객 본인 어울림 12개 + 성분, 학습 가중치)
- n = 0, 2, 4, 6, 8, 12, 16, 24, 32 / 시나리오 π = 0.25·0.5·0.75 / 반복 100회
λ는 실행 전에 고정했다(자료로 고르지 않음). 06-3에서 자료로 정하는 방법과 비교한다.

가설 (실행 전에 고정)
- H2-1 개인화 효과: n = 12에서 hyb_item이 common보다 검증 쌍 정확도가 높다 (차이 95% 범위가 0 제외, π = 0.5·0.75)
- H2-2 소수 선택: 참 효용 순서 일치율이 common보다 0.02 이상 높아지는(차이 95% 범위 하한 > 0.02) 최소 n이
  π = 0.5에서 12 이하
- H2-3 공유의 효과: n = 12에서 hyb_item이 공통 정보 없는 item보다 높다 (차이 95% 범위가 0 제외, 세 시나리오)
- H2-4 같은 응답 수: n = 12에서 hyb_item이 rating12(어울림 평가 12개)보다 높다 (차이 95% 범위가 0 제외, π = 0.5)
- H2-5 특성 vs 후보: n = 4에서 hyb_feat > hyb_item, n = 32에서 hyb_item ≥ hyb_feat (참 효용 순서 일치율 평균, π = 0.5)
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

SCEN = (0.25, 0.5, 0.75)
NS = (0, 2, 4, 6, 8, 12, 16, 24, 32)
N_REP, N_FOLD = 100, 5
LAM = {"item": 0.25, "item_mle": 0.01, "feat": 1.0, "hyb_item": 0.5, "hyb_feat": 1.0, "common": 1.0}
NOP = ("G", "S", "E", "I")
HYP = {
    "H2-1": "n = 12 hyb_item > common (검증 쌍 정확도, π = 0.5·0.75)",
    "H2-2": "참 순서 일치율 +0.02 이상(하한) 되는 최소 n ≤ 12 (π = 0.5)",
    "H2-3": "n = 12 hyb_item > item (세 시나리오)",
    "H2-4": "n = 12 hyb_item > rating12 (π = 0.5)",
    "H2-5": "n = 4 hyb_feat > hyb_item, n = 32 hyb_item ≥ hyb_feat (참 순서 일치율, π = 0.5)",
}


def features(faces: pf.Faces, d: pf.Draw, fid: str) -> np.ndarray:
    """공통 모형 입력: 디자인 18 + 성분 G·S·E·I (고객 안 표준화)."""
    return np.column_stack([faces.X.loc[faces.cids[fid]].to_numpy(), pf.components(d, fid, NOP)])


def one_rep(faces: pf.Faces, w: pf.World, rng: np.random.Generator, folds: dict[str, int]) -> list[dict]:
    d = pf.draw(faces, w, rng)
    data = pf.client_data(faces, d)
    F = {f: features(faces, d, f) for f in faces.face_ids}
    C = {f: pf.components(d, f) for f in faces.face_ids}
    nd = faces.X.shape[1]
    eye = np.eye(12)
    rows = []
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        keep = {f: data[f][3] != "repeat" for f in tr}
        D = np.vstack([pf.diff(F[f], *data[f][:2])[keep[f]] for f in tr])
        y = np.concatenate([data[f][2][keep[f]] for f in tr])
        w_com = pf.logit_map(D, y, LAM["common"])[0]
        Dc = np.vstack([pf.diff(C[f], *data[f][:2])[keep[f]] for f in tr])
        w_rat = pf.logit_map(Dc, y, 1e-3)[0]  # 06-1 학습 가중치와 같은 모형
        for fid in (f for f in faces.face_ids if folds[f] == k):
            li, ri, yy, sp = data[fid]
            te = sp == "test"
            tri = np.flatnonzero(sp == "train")
            u = d.u[fid]
            Xd = faces.X.loc[faces.cids[fid]].to_numpy()
            common = F[fid] @ w_com
            fixed = {"common": common, "rating12": C[fid] @ w_rat}
            for n in NS:
                idx = tri[:n]
                l, r, yn = li[idx], ri[idx], yy[idx]
                sc = dict(fixed)
                if n == 0:  # 고객 정보만 쓰는 모형(item·feat)은 n = 0에서 정의되지 않으므로 뺀다
                    sc.update({"hyb_item": common, "hyb_feat": common})
                else:
                    De, Dx = pf.diff(eye, l, r), pf.diff(Xd, l, r)
                    off = common[l] - common[r]
                    sc["item"] = pf.logit_map(De, yn, LAM["item"])[0]
                    sc["item_mle"] = pf.logit_map(De, yn, LAM["item_mle"])[0]
                    sc["feat"] = Xd @ pf.logit_map(Dx, yn, LAM["feat"])[0]
                    sc["hyb_item"] = common + pf.logit_map(De, yn, LAM["hyb_item"], offset=off)[0]
                    # 공통 가중치 중 디자인 부분을 사전분포 평균으로, 성분 부분은 오프셋으로 고정
                    off_c = F[fid][:, nd:] @ w_com[nd:]
                    wf = pf.logit_map(Dx, yn, LAM["hyb_feat"], prior_mean=w_com[:nd],
                                      offset=off_c[l] - off_c[r])[0]
                    sc["hyb_feat"] = Xd @ wf + off_c
                sc["oracle"] = u
                for m, s in sc.items():
                    rows.append({"face": fid, "n": n, "model": m, **pf.ranking_metrics(s, u, li[te], ri[te], yy[te])})
    return rows


def simulate(reps: int, seed: int) -> pd.DataFrame:
    ids = [f.face_id for f in load_faces()]
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, N_FOLD, seed)
    out = []
    for pi in SCEN:
        w = pf.World(personal=pi)
        for r in range(reps):
            rows = one_rep(faces, w, np.random.default_rng([seed, int(pi * 100), r]), folds)
            df = pd.DataFrame(rows).groupby(["n", "model"]).mean(numeric_only=True).reset_index()
            df["scenario"], df["rep"] = pi, r
            out.append(df)
    return pd.concat(out, ignore_index=True)


METRICS = ("acc", "true_acc", "ndcg3", "ndcg5", "top1", "top3")


def summarize(reps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (sc, n, m), g in reps.groupby(["scenario", "n", "model"]):
        row = {"scenario": sc, "n": n, "model": m}
        for k in METRICS:
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = pf.ci(g[k])
        rows.append(row)
    pairs = [("hyb_item", "common"), ("hyb_feat", "common"), ("hyb_item", "item"), ("hyb_item", "rating12"),
             ("hyb_feat", "hyb_item"), ("item", "common"), ("item_mle", "item")]
    drows = []
    for (sc, n), g in reps.groupby(["scenario", "n"]):
        for metric in ("acc", "true_acc", "top3"):
            p = g.pivot(index="rep", columns="model", values=metric)
            for a, b in ((a, b) for a, b in pairs if a in p and b in p):
                m, lo, hi = pf.ci(p[a] - p[b])
                drows.append({"scenario": sc, "n": n, "metric": metric, "diff": f"{a} - {b}",
                              "mean": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    run_dir = start_run("06_2_bradley_terry", models={},
                        data={"faces": "synthetic_v1 30명 (후보 설계 05-1, 얼굴 기하 03-1)", "clients": 30},
                        params={"world": pf.World().__dict__, "scenarios": SCEN, "ns": NS, "reps": args.reps,
                                "lambda": LAM, "folds": N_FOLD, "seed": args.seed, "hypotheses": HYP})
    t0 = time.time()
    reps = simulate(args.reps, args.seed)
    reps.to_csv(run_dir / "reps.csv", index=False, encoding="utf-8-sig")
    summ, diffs = summarize(reps)
    summ.to_csv(run_dir / "summary.csv", index=False, encoding="utf-8-sig")
    diffs.to_csv(run_dir / "diffs.csv", index=False, encoding="utf-8-sig")
    minutes = (time.time() - t0) / 60
    dd = diffs.set_index(["scenario", "n", "metric", "diff"])
    ss = summ.set_index(["scenario", "n", "model"])
    need = [n for n in NS if dd.loc[(0.5, n, "true_acc", "hyb_item - common")].lo > 0.02]
    n_need = min(need) if need else None
    verdict = {
        "H2-1": all(dd.loc[(s, 12, "acc", "hyb_item - common")].lo > 0 for s in (0.5, 0.75)),
        "H2-2": n_need is not None and n_need <= 12,
        "H2-3": all(dd.loc[(s, 12, "acc", "hyb_item - item")].lo > 0 for s in SCEN),
        "H2-4": bool(dd.loc[(0.5, 12, "acc", "hyb_item - rating12")].lo > 0),
        "H2-5": bool(ss.loc[(0.5, 4, "hyb_feat")].true_acc > ss.loc[(0.5, 4, "hyb_item")].true_acc
                     and ss.loc[(0.5, 32, "hyb_item")].true_acc >= ss.loc[(0.5, 32, "hyb_feat")].true_acc),
    }
    verdict = {k: bool(v) for k, v in verdict.items()}
    n_need_all = {}
    for s in SCEN:
        nn = [n for n in NS if dd.loc[(s, n, "true_acc", "hyb_item - common")].lo > 0.02]
        n_need_all[str(s)] = min(nn) if nn else None
    finish_run(run_dir, {"minutes": round(minutes, 2), "n_needed_true_acc_0.02": n_need_all,
                         "summary": summ.round(4).to_dict(orient="records"),
                         "diffs": diffs.round(4).to_dict(orient="records"), "verdict": verdict})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = ["scenario", "n", "model", "acc", "true_acc", "ndcg3", "top1", "top3"]
    print(summ[summ.model != "oracle"][cols].round(3).to_string(index=False))
    sel = diffs[diffs["diff"].isin(["hyb_item - common", "hyb_item - item", "hyb_item - rating12",
                                     "hyb_feat - hyb_item"])]
    print(sel[sel.metric != "top3"].round(3).to_string(index=False))
    print("최소 n:", n_need_all)
    print(json.dumps(verdict, ensure_ascii=False))
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n{minutes:.1f}분, 결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
