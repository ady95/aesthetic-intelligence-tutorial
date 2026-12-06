"""07-4 규칙을 사전지식으로 쓸 때의 이득과 손실: 규칙이 얼마나 맞아야 도움이 되는가 (가상 시나리오).

    uv sync --extra features
    uv run python experiments/ch07_ontology/07_4_rule_prior.py [--reps 200]

06장 가상 취향 세계의 형태 규칙 점수 G(얼굴 기하 → 이상적 형태, 계수에 오차 rule_error)를 온톨로지 규칙의 대역으로 쓴다.
rule_error = 0, 0.5, 1, 2, 4 와 shuffled(고객 안에서 G를 무작위로 섞음 = 타당도 0).
규칙 타당도는 고객 안에서 G와 집단 취향 참값 S, 고객 효용 u의 Spearman으로 함께 기록한다.

모형 (새 고객 n쌍, 06-2·06-3와 같은 5겹 교차, 공통 모형은 학습 고객 K명으로 맞춤)
- data_only : 공통 점수 = [후보 특성 | 일반 평가자 S·전문가 E·목표 적합도 I] 로지스틱 (λ = 1), 개인 보정 λ = 0.5
- data_rule : 위 특성에 G를 더함 (G의 가중치를 데이터가 정함)
- rule_only : 공통 점수 = G (규칙 점수만), 개인 보정 λ = 0.5
지표: 검증 16쌍 기준 참 효용 순서 일치율(true_acc), NDCG@3. n = 0, 4, 12 / K = 6(초기), 24(4/5 전체).

가설 (실행 전에 고정)
- H4-6 정확한 규칙의 가치: rule_error = 0, K = 6, n = 0에서 data_rule − data_only의 true_acc 평균 차이의 95% 신뢰구간이 0보다 크다
- H4-7 틀린 규칙의 손실 제한: shuffled, K = 24, n = 0에서 data_rule − data_only가 -0.01보다 크다 (평균)
- H4-8 규칙만 쓰기의 위험: rule_error ≥ 1, K = 24, n = 0에서 rule_only의 true_acc가 data_only보다 낮다 (평균, 해당 수준 모두)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

ERRORS = (0.0, 0.5, 1.0, 2.0, 4.0, "shuffled")
KS = (6, 24)
NS = (0, 4, 12)
N_REP, N_FOLD = 200, 5
LAM_COMMON, LAM_FIXED = 1.0, 0.5
EYE = np.eye(12)
HYP = {
    "H4-6": "rule_error=0, K=6, n=0: data_rule − data_only true_acc 평균 차이 95% CI > 0",
    "H4-7": "shuffled, K=24, n=0: data_rule − data_only > -0.01 (평균)",
    "H4-8": "rule_error ≥ 1, K=24, n=0: rule_only true_acc < data_only (평균, 모든 수준)",
}


def one_rep(faces: pf.Faces, err, r: int, folds: dict[str, int]) -> tuple[list[dict], dict]:
    rng = np.random.default_rng([SEED, 74, r, 99 if err == "shuffled" else int(err * 10)])
    w = pf.World(rule_error=4.0 if err == "shuffled" else float(err))
    d = pf.draw(faces, w, rng)
    if err == "shuffled":
        for f in faces.face_ids:
            d.G[f] = rng.permutation(d.G[f])
    data = pf.client_data(faces, d)
    feats = {"data_only": ("S", "E", "I"), "data_rule": ("G", "S", "E", "I")}
    F = {m: {f: np.column_stack([faces.X.loc[faces.cids[f]].to_numpy(), pf.components(d, f, c)])
             for f in faces.face_ids} for m, c in feats.items()}
    valid = {"rho_G_S": float(np.mean([stats.spearmanr(d.G[f], d.S[f]).statistic for f in faces.face_ids])),
             "rho_G_u": float(np.mean([stats.spearmanr(d.G[f], d.u[f]).statistic for f in faces.face_ids]))}
    rows = []
    sub_rng = np.random.default_rng([SEED, 74, r, 7])
    for k in range(N_FOLD):
        tr_all = [f for f in faces.face_ids if folds[f] != k]
        for K in KS:
            tr = list(sub_rng.choice(tr_all, K, replace=False)) if K < len(tr_all) else tr_all
            common = {}
            for m in feats:
                keep = {f: data[f][3] != "repeat" for f in tr}
                D = np.vstack([pf.diff(F[m][f], *data[f][:2])[keep[f]] for f in tr])
                y = np.concatenate([data[f][2][keep[f]] for f in tr])
                common[m] = pf.logit_map(D, y, LAM_COMMON)[0]
            for fid in (f for f in faces.face_ids if folds[f] == k):
                li, ri, yy, sp = data[fid]
                te, tri = sp == "test", np.flatnonzero(sp == "train")
                u = d.u[fid]
                cs = {"data_only": F["data_only"][fid] @ common["data_only"],
                      "data_rule": F["data_rule"][fid] @ common["data_rule"],
                      "rule_only": pf.zscore_within(d.G[fid])}
                for n in NS:
                    idx = tri[:n]
                    for m, c in cs.items():
                        if n == 0:
                            b = np.zeros(12)
                        else:
                            l, rr = li[idx], ri[idx]
                            b = pf.logit_map(pf.diff(EYE, l, rr), yy[idx], LAM_FIXED, offset=c[l] - c[rr])[0]
                        s = c + b
                        rows.append({"err": str(err), "rep": r, "K": K, "n": n, "model": m, "face": fid,
                                     "true_acc": pf.true_acc(s, u), "ndcg3": pf.ndcg(s, u, 3),
                                     "acc": pf.pair_acc(s, li[te], ri[te], yy[te])})
    return rows, valid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    a = ap.parse_args()
    run_dir = start_run("07_4_rule_prior", models={},
                        data={"faces": "synthetic_v1 30", "world": "06 preference.World (personal 0.5)"},
                        params={"reps": a.reps, "errors": [str(e) for e in ERRORS], "K": KS, "n": NS,
                                "lam_common": LAM_COMMON, "lam_fixed": LAM_FIXED, "hypotheses": HYP})
    t0 = time.time()
    ids = [f.face_id for f in load_faces()]
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, N_FOLD, SEED)
    out, vals = [], []
    for err in ERRORS:
        for r in range(a.reps):
            rows, v = one_rep(faces, err, r, folds)
            df = pd.DataFrame(rows)
            out.append(df.groupby(["err", "rep", "K", "n", "model"])[["true_acc", "ndcg3", "acc"]].mean().reset_index())
            vals.append({"err": str(err), "rep": r, **v})
        print(f"{err} 완료 {time.time() - t0:.0f}s", flush=True)
    res = pd.concat(out, ignore_index=True)
    val = pd.DataFrame(vals)
    res.to_csv(run_dir / "rep_metrics.csv", index=False, encoding="utf-8-sig")
    val.to_csv(run_dir / "validity.csv", index=False, encoding="utf-8-sig")

    wide = res.pivot_table(index=["err", "rep", "K", "n"], columns="model", values="true_acc").reset_index()
    wide["rule_gain"] = wide.data_rule - wide.data_only
    wide["rule_only_gap"] = wide.rule_only - wide.data_only
    tab = []
    for (err, K, n), g in wide.groupby(["err", "K", "n"]):
        row = {"err": err, "K": K, "n": n}
        for col in ("data_only", "data_rule", "rule_only", "rule_gain", "rule_only_gap"):
            v = g[col].to_numpy()
            row[col] = float(v.mean())
            if col in ("rule_gain", "rule_only_gap"):
                row[col + "_lo"], row[col + "_hi"] = float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))
                row[col + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
        tab.append(row)
    tab = pd.DataFrame(tab)
    vsum = val.groupby("err")[["rho_G_S", "rho_G_u"]].mean()
    tab = tab.merge(vsum, left_on="err", right_index=True)
    tab.to_csv(run_dir / "summary_table.csv", index=False, encoding="utf-8-sig")

    def cell(err, K, n):
        return tab[(tab.err == str(err)) & (tab.K == K) & (tab.n == n)].iloc[0]

    c6 = cell(0.0, 6, 0)
    h = {
        "H4-6": bool(c6.rule_gain - 1.96 * c6.rule_gain_se > 0),
        "H4-7": bool(cell("shuffled", 24, 0).rule_gain > -0.01),
        "H4-8": bool(all(cell(e, 24, 0).rule_only_gap < 0 for e in (1.0, 2.0, 4.0, "shuffled"))),
    }
    summary = {
        "validity": vsum.round(3).to_dict("index"),
        "table": tab.round(4).to_dict("records"),
        "hypotheses": {k: {"claim": HYP[k], "supported": v} for k, v in h.items()},
        "note": "rule_gain 95% 범위(_lo/_hi)는 반복 간 분포, 가설 H4-6은 평균의 95% 신뢰구간(±1.96 SE)으로 판정",
        "elapsed_min": round((time.time() - t0) / 60, 1),
    }
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary["validity"], ensure_ascii=False, indent=1))
    print(json.dumps(summary["hypotheses"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
