"""08-1 Hybrid 아키텍처의 계약과 불확실성·피드백 루프 검증.

    uv sync --extra features --extra ontology
    uv run python experiments/ch08_engine/08_1_architecture.py [--reps 100]

1부 (실제 입력, A단계): 합성 인물 30명 × 후보 12에 엔진 v0.1(aesthetic_intel.engine)을 돌린다.
  G 온톨로지 규칙(렌더 측정), I 목표 적합도(렌더 측정 강도, 목표 2 = 중간), S·E·P 미관측, 사전 가중치(BFS 01-5).
  엔진별 적용 범위, 게이트, 순위 완전성, 가법성, 재실행 동일성을 확인한다.
2부 (가상 취향 세계, π = 0.5, VLM 없음): 엔진 Full − V = [X, XG, E, P, I, G, S] + 고객 보정 b.
  학습 고객 24명으로 공통 가중치(5겹), 검증 고객의 검증 쌍 16개로 확률 예측을 평가한다. 반복 --reps.
  - 선택적 예측: 확신(|p − 0.5|)이 가장 낮은 20%를 뺀 정확도
  - 보정: 모든 반복을 모은 검증 쌍의 ECE (반복마다 480쌍은 잡음 때문에 ECE가 부풀어 모아서 본다)
  - 결측 반영: E·S가 아직 없는 얼굴(학습은 E·S가 있는 고객으로)에서 결측 분산을 더한 예측 vs 더하지 않은 예측
  - 피드백 루프: 고객 학습 쌍을 하나씩 받을 때마다 개인 보정을 다시 계산 (n = 0 … 16)

가설 (실행 전에 고정)
- H1-1 계약: 30명 모두 게이트 fail을 뺀 후보 전부에 1..k 순위가 붙고, 가법성 오차 < 1e-9, 두 번 실행한 결과가 같다
- H1-2 선택적 예측: n = 0과 n = 32 모두에서 확신 하위 20%를 빼면 관측 정확도가 평균 0.02 이상 오르고 95% CI 하한 > 0
- H1-3 보정: 모든 반복을 모은 ECE가 n = 0과 n = 32 모두 0.05 이하
- H1-4 결측 반영: E·S 결측 얼굴에서 결측 분산을 더한 ECE가 더하지 않은 ECE보다 낮다 (n = 0, n = 32 모두)
- H1-5 피드백 루프: 학습 쌍 16개 후 true_acc가 0개일 때보다 평균 0.03 이상 높고, 평균 불확실성이 쌍마다 줄어들며,
        갱신 1회(개인 보정 재계산 + 순위)의 중앙값이 10 ms 미만이다
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from aesthetic_intel import engine as en
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

BLOCKS = ("X", "XG", "E", "P", "I", "G", "S")
N_REP, N_FOLD, PI = 100, 5, 0.5
DROP = 0.2
HYP = {
    "H1-1": "30명: fail 제외 후보 전부 1..k 순위, 가법성 오차 < 1e-9, 재실행 동일",
    "H1-2": "n=0·32: 확신 하위 20% 제외 시 관측 정확도 +0.02 이상(평균), 95% CI 하한 > 0",
    "H1-3": "모은 ECE ≤ 0.05 (n=0·32)",
    "H1-4": "E·S 결측 얼굴: 결측 분산 반영 ECE < 미반영 ECE (n=0·32)",
    "H1-5": "16쌍 후 true_acc +0.03 이상(평균), 평균 불확실성 쌍마다 감소, 갱신 중앙값 < 10 ms",
}


# ---------------------------------------------------------------- 1부: 실제 입력
def real_part() -> tuple[dict, pd.DataFrame, pd.DataFrame, list[str]]:
    P, R, F = en.plan(), en.render_table(), en.face_table()
    rs = en.reasoner(F)
    G, fires = en.ontology_scores(rs, P, R, F)
    inten = en.measured_intensity(P, R, F)
    geom = pf.face_geometry(en.face_ids())
    model = en.Model.prior()

    def run_once() -> tuple[pd.DataFrame, list[str], dict]:
        out, avail, add = [], [], []
        for fid in en.face_ids():
            sub = P[P.face_id == fid]
            cids = sub.candidate_id.tolist()
            X = pf.design_features(sub).to_numpy()
            eng = {"G": G[cids].to_numpy(), "I": en.goal_fit(inten[cids].to_numpy(), 2), "S": None, "E": None,
                   "P": None}
            gates = {c: en.gate(en.design_dict(r), R.loc[c].to_dict() if c in R.index else None)
                     for c, (_, r) in zip(cids, sub.iterrows(), strict=True)}
            Fm, names, miss = en.features(model.blocks, X, geom.loc[fid].to_numpy(), eng)
            pred = model.predict(Fm, names, miss)
            add.append(en.additivity_error(pred))
            rk = en.rank(pred, cids, gates).assign(face=fid)
            out.append(rk)
            for k in ("G", "I"):
                avail.append({"face": fid, "engine": k, "n": int(np.isfinite(eng[k]).sum())})
        return pd.concat(out, ignore_index=True), add, {"avail": avail}

    r1, add1, info = run_once()
    r2, _, _ = run_once()
    h1 = hashlib.sha256(r1.to_csv(index=False).encode()).hexdigest()
    h2 = hashlib.sha256(r2.to_csv(index=False).encode()).hexdigest()
    complete = []
    for fid, g in r1.groupby("face"):
        el = g[g.eligible]
        ranks_ok = sorted(el["rank"].astype(int).tolist()) == list(range(1, len(el) + 1))
        fail_out = bool(g[g.gate == "fail"]["rank"].isna().all())
        complete.append(ranks_ok and fail_out and len(el) == int((g.gate != "fail").sum()))
    av = pd.DataFrame(info["avail"]).groupby("engine").n.sum().to_dict()
    # 예시 근거 (F01 1순위)
    sub = P[P.face_id == "F01"]
    cids = sub.candidate_id.tolist()
    Fm, names, miss = en.features(model.blocks, pf.design_features(sub).to_numpy(), geom.loc["F01"].to_numpy(),
                                  {"G": G[cids].to_numpy(), "I": en.goal_fit(inten[cids].to_numpy(), 2)})
    pred = model.predict(Fm, names, miss)
    j = int(np.argmax(pred.score))
    example = {"face": "F01", "candidate": cids[j], "lines": en.explain(pred, j, firings=fires[cids[j]], rs=rs)}
    gates = r1.gate.value_counts().to_dict()
    res = {"faces": int(r1.face.nunique()), "complete_all": bool(all(complete)), "additivity_max": float(max(add1)),
           "rerun_identical": h1 == h2, "hash": h1[:16],
           "available": {"G": av.get("G", 0), "I": av.get("I", 0), "S": 0, "E": 0, "P": 0, "of": len(P)},
           "gate": gates, "sd_mean": float(r1.sd.mean()), "example": example}
    return res, r1, pd.DataFrame(info["avail"]), cids


# ---------------------------------------------------------------- 2부: 가상 세계
def one_rep(faces: pf.Faces, folds: dict, r: int) -> tuple[dict, dict]:
    rng = np.random.default_rng([SEED, 81, r])
    d = pf.draw(faces, pf.World(personal=PI), rng)
    data = pf.client_data(faces, d)
    eng = {f: {"G": d.G[f], "S": d.Sg[f], "E": d.E[f], "P": d.P[f], "I": d.I[f]} for f in faces.face_ids}
    geom = {f: faces.geom.loc[f].to_numpy() for f in faces.face_ids}
    X = {f: faces.X.loc[faces.cids[f]].to_numpy() for f in faces.face_ids}
    Fm = {f: en.features(BLOCKS, X[f], geom[f], eng[f]) for f in faces.face_ids}
    names = Fm[faces.face_ids[0]][1]
    rec = {k: [] for k in ("p0", "p32", "y", "pm0", "pm32", "pn0", "pn32")}
    curve, sds, times = np.zeros(17), np.zeros(17), []
    nte = 0
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        mod = en.Model(BLOCKS, names=names).fit({f: Fm[f][0] for f in faces.face_ids}, data, tr)
        for fid in (f for f in faces.face_ids if folds[f] == k):
            nte += 1
            li, ri, yy, sp = data[fid]
            te, tri = sp == "test", np.flatnonzero(sp == "train")
            F, _, miss = Fm[fid]
            # 결측 얼굴: E·S 값이 없다 (0으로 채움). 반영 = missing 표시, 미반영 = 표시 없이 0
            Fmiss = F.copy()
            for b in ("E", "S"):
                Fmiss[:, names.index(b)] = 0.0
            mflag = {**miss, "E": True, "S": True}
            for n, tag in ((0, "0"), (32, "32")):
                pairs = (li[tri[:n]], ri[tri[:n]], yy[tri[:n]]) if n else None
                rec["p" + tag].append(mod.predict(F, names, miss, pairs).pair_prob(li[te], ri[te]))
                rec["pm" + tag].append(mod.predict(Fmiss, names, mflag, pairs).pair_prob(li[te], ri[te]))
                rec["pn" + tag].append(mod.predict(Fmiss, names, miss, pairs).pair_prob(li[te], ri[te]))
            rec["y"].append(yy[te])
            for n in range(17):
                t = time.perf_counter()
                pairs = (li[tri[:n]], ri[tri[:n]], yy[tri[:n]]) if n else None
                pred = mod.predict(F, names, miss, pairs)
                np.argsort(-pred.score, kind="stable")
                if n:
                    times.append(time.perf_counter() - t)
                curve[n] += pf.true_acc(pred.score, d.u[fid])
                sds[n] += float(pred.sd.mean())
    out = {k: np.concatenate(v) for k, v in rec.items()}
    y = out["y"]
    res = {"rep": r, "curve": (curve / nte).tolist(), "sd": (sds / nte).tolist(), "t_med": float(np.median(times))}
    for tag in ("0", "32"):
        p = out["p" + tag]
        conf = np.abs(p - 0.5)
        keep = conf > np.quantile(conf, DROP)
        res[f"acc_all_{tag}"] = float(np.mean((p > 0.5) == (y == 1)))
        res[f"acc_keep_{tag}"] = float(np.mean((p[keep] > 0.5) == (y[keep] == 1)))
    return res, out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    a = ap.parse_args()
    run_dir = start_run("08_1_architecture", models={"engine": en.VERSION},
                        data={"faces": "synthetic_v1 30", "render_batch": en.RENDER_BATCH.name,
                              "world": "06 preference.World (personal 0.5)"},
                        params={"reps": a.reps, "blocks": BLOCKS, "folds": N_FOLD, "drop": DROP,
                                "prior_weights": en.BFS_PRIOR, "hypotheses": HYP})
    t0 = time.time()
    real, ranks, avail, _ = real_part()
    ranks.to_csv(run_dir / "real_ranking.csv", index=False, encoding="utf-8-sig")
    avail.to_csv(run_dir / "real_availability.csv", index=False, encoding="utf-8-sig")

    ids = en.face_ids()
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, N_FOLD, SEED)
    reps, pooled = [], {k: [] for k in ("p0", "p32", "y", "pm0", "pm32", "pn0", "pn32")}
    for r in range(a.reps):
        res, out = one_rep(faces, folds, r)
        reps.append(res)
        for k, lst in pooled.items():
            lst.append(out[k])
        if (r + 1) % 20 == 0:
            print(f"{r + 1}/{a.reps} {time.time() - t0:.0f}s", flush=True)
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    y = P["y"]
    def slope(p: np.ndarray) -> float:
        """보정 기울기 (사후 진단): y ~ σ(a + b·logit p)의 b. 1보다 크면 예측이 실제보다 소심하다."""
        p = np.clip(p, 1e-6, 1 - 1e-6)
        D = np.column_stack([np.ones(len(p)), np.log(p / (1 - p))])
        return float(pf.logit_map(D, y, 1e-6)[0][1])

    cal = {tag: {"ece": pf.ece(P["p" + tag], y), "brier": pf.brier(P["p" + tag], y),
                 "slope": slope(P["p" + tag]), "slope_missing_aware": slope(P["pm" + tag]),
                 "slope_missing_naive": slope(P["pn" + tag]),
                 "ece_missing_aware": pf.ece(P["pm" + tag], y), "ece_missing_naive": pf.ece(P["pn" + tag], y),
                 "brier_missing_aware": pf.brier(P["pm" + tag], y), "brier_missing_naive": pf.brier(P["pn" + tag], y)}
           for tag in ("0", "32")}
    df = pd.DataFrame([{k: v for k, v in x.items() if k not in ("curve", "sd")} for x in reps])
    df.to_csv(run_dir / "rep_metrics.csv", index=False, encoding="utf-8-sig")
    curve = np.array([x["curve"] for x in reps])
    sd = np.array([x["sd"] for x in reps])
    pd.DataFrame({"n": range(17), "true_acc": curve.mean(0), "true_acc_se": curve.std(0, ddof=1) / np.sqrt(len(curve)),
                  "sd_mean": sd.mean(0)}).to_csv(run_dir / "feedback_curve.csv", index=False, encoding="utf-8-sig")
    sel = {}
    for tag in ("0", "32"):
        g = (df[f"acc_keep_{tag}"] - df[f"acc_all_{tag}"]).to_numpy()
        se = g.std(ddof=1) / np.sqrt(len(g))
        sel[tag] = {"acc_all": float(df[f"acc_all_{tag}"].mean()), "acc_keep": float(df[f"acc_keep_{tag}"].mean()),
                    "gain": float(g.mean()), "ci": [float(g.mean() - 1.96 * se), float(g.mean() + 1.96 * se)]}
    gain16 = curve[:, 16] - curve[:, 0]
    fb = {"true_acc_0": float(curve[:, 0].mean()), "true_acc_8": float(curve[:, 8].mean()),
          "true_acc_16": float(curve[:, 16].mean()), "gain16": float(gain16.mean()),
          "gain16_ci": [float(gain16.mean() - 1.96 * gain16.std(ddof=1) / np.sqrt(len(gain16))),
                        float(gain16.mean() + 1.96 * gain16.std(ddof=1) / np.sqrt(len(gain16)))],
          "sd_curve": [round(float(x), 4) for x in sd.mean(0)],
          "sd_monotone": bool(np.all(np.diff(sd.mean(0)) < 0)),
          "update_ms_median": float(np.median(df.t_med) * 1000)}
    h = {
        "H1-1": bool(real["complete_all"] and real["additivity_max"] < 1e-9 and real["rerun_identical"]),
        "H1-2": all(sel[t]["gain"] >= 0.02 and sel[t]["ci"][0] > 0 for t in ("0", "32")),
        "H1-3": all(cal[t]["ece"] <= 0.05 for t in ("0", "32")),
        "H1-4": all(cal[t]["ece_missing_aware"] < cal[t]["ece_missing_naive"] for t in ("0", "32")),
        "H1-5": bool(fb["gain16"] >= 0.03 and fb["sd_monotone"] and fb["update_ms_median"] < 10),
    }
    summary = {"real": real, "selective": sel, "calibration": cal, "feedback": fb,
               "pooled_pairs": len(y),
               "hypotheses": {k: {"claim": HYP[k], "supported": v} for k, v in h.items()},
               "elapsed_min": round((time.time() - t0) / 60, 1)}
    finish_run(run_dir, summary=summary)
    print(json.dumps({k: summary[k] for k in ("real", "selective", "calibration", "feedback", "hypotheses")},
                     ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
