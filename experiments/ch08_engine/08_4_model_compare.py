"""08-4 M0~M7 비교와 구성 요소 제거 실험 (가상 취향 세계 + 실제 VLM 응답).

    uv sync --extra features
    uv run python experiments/ch08_engine/08_4_model_compare.py [--reps 100] [--workers 8]

사람 평가가 없으므로 06장 가상 취향 세계에서 비교한다. 실제 값: 후보 설계(05-1), 얼굴 기하(03-1), VLM 응답(08-2).
VLM이 사람 취향을 얼마나 반영하는지는 알 수 없으므로 시나리오로 둔다.
- 집단 취향 S = z(√(1-ν)·S_디자인 + √ν·A),  A = 두 VLM의 반복 1·2 어울림 평균(얼굴 안 z) — "VLM의 관점"
- 모형이 쓰는 VLM 값 V = gpt-6.1-terra 반복 0 한 번 (M1s는 gpt-6.1-sol 반복 0). A와 겹치지 않는 호출이므로
  V와 A의 차이는 실제 반복 잡음·모델 차이다
- ν(VLM 관점 몫) = 0, 0.3, 0.6, 1.0 × π(개인 취향 몫) = 0.25, 0.5, 0.75 → 12개 세계, 반복 --reps
- 형태 규칙 G는 디자인 이상점만 흉내 낸다(VLM 몫을 모른다), rule_error 0.5 (06장 기본)

모형 (공통 가중치는 학습 고객 24명의 쌍 비교로 맞춤, 얼굴 단위 5겹, 개인 보정 λ = 0.5, n = 고객 본인 학습 쌍 수)
- M0 집단 평균(일반 평가자 5명)  M1 VLM 단독(terra 1회)  M1s VLM 단독(sol 1회)  M2 형태 규칙 G
- M3 형태 특성 + 통계 모형 [X 디자인 | XG 디자인 × 얼굴 기하]   M4 M3 + V   M5 M4 + 전문가 E
- M6 M5 + 고객 취향(본인 평가 P, 목표 적합도 I, 쌍 비교 보정 b)   M7 M6 + 형태 규칙 G (온톨로지 대역)
- Full M7 + 집단 S,  제거 실험: Full에서 V / CV(X·XG) / E / S / P / I / G / b 하나씩 뺌
지표: 참 효용 순서 일치율(true_acc, 66쌍), NDCG@3, Top-1, 관측 검증 쌍 정확도(16쌍)

가설 (실행 전에 고정)
- H4-1 핵심 비교: 모든 세계에서 M6(n = 32) − M1의 true_acc 평균 차이 95% 신뢰구간이 0보다 크다
- H4-2 결합 효과: ν = 0.3·0.6의 모든 π에서 M4 − max(M1, M3)의 95% 신뢰구간이 0보다 크다
- H4-3 쓸모없는 VLM의 비용: ν = 0의 모든 π에서 M4 − M3 > -0.005 (평균)
- H4-4 온톨로지의 몫: 모든 세계에서 M7 − M6(n = 32) < 0.01 (평균)
- H4-5 개인 데이터의 몫: π ≥ 0.5의 모든 세계에서 제거 시 하락(n = 32)이 가장 큰 두 구성 요소가 P와 b다
- H4-6 판정 가능성: 고객 30명의 관측 검증 쌍(16쌍)으로 고객 단위 짝 t검정(단측 5%)을 하면
        ν ≤ 0.6, π = 0.5에서 M6 > M1을 80% 이상의 반복에서 검출하고, 모든 세계에서 M7 > M6은 20% 미만에서만 검출한다
- H4-7 VLM의 천장: ν = 1, π = 0.5에서 M1(terra 1회)의 true_acc가 M0(일반 평가자 5명 평균)보다 높다
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import engine as en
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

NUS = (0.0, 0.3, 0.6, 1.0)
PIS = (0.25, 0.5, 0.75)
NS = (0, 8, 32)
N_REP, N_FOLD = 100, 5
V_MODEL, VS_MODEL = "gpt-6.1-terra", "gpt-6.1-sol"
FULL = ("X", "XG", "V", "E", "P", "I", "G", "S")
FIXED = {"M0": "S", "M1": "V", "M1s": "Vs", "M2": "G"}
FIT = {
    "M3": (("X", "XG"), False), "M4": (("X", "XG", "V"), False), "M5": (("X", "XG", "V", "E"), False),
    "M6": (("X", "XG", "V", "E", "P", "I"), True), "M7": (("X", "XG", "V", "E", "P", "I", "G"), True),
    "Full": (FULL, True),
    "-V": (tuple(b for b in FULL if b != "V"), True), "-CV": (tuple(b for b in FULL if b not in ("X", "XG")), True),
    "-E": (tuple(b for b in FULL if b != "E"), True), "-P": (tuple(b for b in FULL if b != "P"), True),
    "-I": (tuple(b for b in FULL if b != "I"), True), "-G": (tuple(b for b in FULL if b != "G"), True),
}
ABLATIONS = {"V": "-V", "CV": "-CV", "E": "-E", "S": "M7", "P": "-P", "I": "-I", "G": "-G", "b": "-b"}
HYP = {
    "H4-1": "모든 세계: M6(n=32) − M1 true_acc 95% CI > 0",
    "H4-2": "ν=0.3·0.6, 모든 π: M4 − max(M1, M3) 95% CI > 0",
    "H4-3": "ν=0, 모든 π: M4 − M3 > -0.005 (평균)",
    "H4-4": "모든 세계: M7 − M6(n=32) < 0.01 (평균)",
    "H4-5": "π≥0.5: 제거 시 하락(n=32) 상위 2개 = {P, b}",
    "H4-6": "검출률: ν≤0.6·π=0.5에서 M6>M1 ≥ 0.8, 모든 세계에서 M7>M6 < 0.2 (고객 30명 짝 t검정 단측 5%)",
    "H4-7": "ν=1, π=0.5: M1 true_acc > M0",
}
COMPARE = {"M6>M1": ("M6", 32, "M1", 0), "M7>M6": ("M7", 32, "M6", 32), "Full>-V": ("Full", 32, "-V", 32),
           "M4>M3": ("M4", 0, "M3", 0)}

_G: dict = {}


def _init(V: dict, Vs: dict, A: dict) -> None:
    ids = en.face_ids()
    _G.update(faces=pf.Faces.load(ids), folds=pafd.face_folds(ids, N_FOLD, SEED), V=V, Vs=Vs, A=A)


def one_rep(args: tuple[float, float, int]) -> tuple[list[dict], list[dict], list[dict]]:
    nu, pi, r = args
    faces, folds = _G["faces"], _G["folds"]
    rng = np.random.default_rng([SEED, 84, r, int(nu * 100), int(pi * 100)])
    d = pf.draw(faces, pf.World(personal=pi), rng, S_anchor=_G["A"], anchor_share=nu)
    data = pf.client_data(faces, d)
    eng = {f: {"G": d.G[f], "S": d.Sg[f], "E": d.E[f], "P": d.P[f], "I": d.I[f], "V": _G["V"][f], "Vs": _G["Vs"][f]}
           for f in faces.face_ids}
    X = {f: faces.X.loc[faces.cids[f]].to_numpy() for f in faces.face_ids}
    geom = {f: faces.geom.loc[f].to_numpy() for f in faces.face_ids}
    Fm = {m: {f: en.features(blocks, X[f], geom[f], eng[f]) for f in faces.face_ids} for m, (blocks, _) in FIT.items()}
    rows, wrows = [], []
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        te = [f for f in faces.face_ids if folds[f] == k]
        models = {}
        for m, (blocks, personal) in FIT.items():
            models[m] = en.Model(blocks, personal=personal, names=Fm[m][tr[0]][1]).fit(
                {f: Fm[m][f][0] for f in faces.face_ids}, data, tr)
        full_w = dict(zip(models["Full"].names, models["Full"].w, strict=True))
        wrows.append({"nu": nu, "pi": pi, "rep": r, "fold": k, **{b: full_w[b] for b in FULL if b in full_w}})
        for fid in te:
            li, ri, yy, sp = data[fid]
            tes, tri = sp == "test", np.flatnonzero(sp == "train")
            u = d.u[fid]

            def add(name, score, n, fid=fid, u=u, li=li, ri=ri, yy=yy, tes=tes):
                rows.append({"nu": nu, "pi": pi, "rep": r, "model": name, "n": n, "face": fid,
                             "true_acc": pf.true_acc(score, u), "ndcg3": pf.ndcg(score, u, 3),
                             "top1": pf.top_hit(score, u, 1), "acc": pf.pair_acc(score, li[tes], ri[tes], yy[tes])})

            for name, b in FIXED.items():
                v = np.asarray(eng[fid][b], float)
                add(name, np.where(np.isnan(v), np.nanmean(v), v), 0)
            for m, mod in models.items():
                F, names, miss = Fm[m][fid]
                for n in (NS if mod.personal else (0,)):
                    idx = tri[:n]
                    pred = mod.predict(F, names, miss, (li[idx], ri[idx], yy[idx]) if n else None)
                    add(m, pred.score, n)
                    if m == "Full":
                        pb = en.Model(mod.blocks, mod.w, mod.cov, mod.names, personal=False).predict(F, names, miss)
                        add("-b", pb.score, n)
    det = []
    df = pd.DataFrame(rows)
    for c, (a, na, b, nb) in COMPARE.items():
        x = df[(df.model == a) & (df.n == na)].set_index("face").acc
        y = df[(df.model == b) & (df.n == nb)].set_index("face").acc
        dd = (x - y.reindex(x.index)).to_numpy()
        t = stats.ttest_1samp(dd, 0.0, alternative="greater") if dd.std() > 0 else None
        det.append({"nu": nu, "pi": pi, "rep": r, "comparison": c, "diff": float(dd.mean()),
                    "p": float(t.pvalue) if t is not None else 1.0})
    agg = df.groupby(["nu", "pi", "rep", "model", "n"])[["true_acc", "ndcg3", "top1", "acc"]].mean().reset_index()
    return agg.to_dict("records"), det, wrows


def vlm_inputs(v: pd.DataFrame, faces: pf.Faces) -> tuple[dict, dict, dict]:
    V, Vs, A = {}, {}, {}
    for f in faces.face_ids:
        c = faces.cids[f]
        V[f] = en.vlm_signal(v, V_MODEL, (0,), c)
        Vs[f] = en.vlm_signal(v, VS_MODEL, (0,), c)
        parts = []
        for m in (V_MODEL, VS_MODEL):
            a = en.vlm_signal(v, m, (1, 2), c)
            a = np.where(np.isnan(a), np.nanmean(a), a)
            parts.append(pf.zscore_within(a))
        A[f] = pf.zscore_within(np.mean(parts, 0))
    return V, Vs, A


def summarize(res: pd.DataFrame, det: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tab = []
    for (nu, pi, m, n), g in res.groupby(["nu", "pi", "model", "n"]):
        row = {"nu": nu, "pi": pi, "model": m, "n": n}
        for col in ("true_acc", "ndcg3", "top1", "acc"):
            v = g[col].to_numpy()
            row[col] = float(v.mean())
            row[col + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
        tab.append(row)
    tab = pd.DataFrame(tab)
    wide = res.pivot_table(index=["nu", "pi", "rep"], columns=["model", "n"], values="true_acc")

    def diff(nu, pi, a, na, b, nb):
        v = (wide.loc[(nu, pi)][(a, na)] - wide.loc[(nu, pi)][(b, nb)]).to_numpy()
        return float(v.mean()), float(v.mean() - 1.96 * v.std(ddof=1) / np.sqrt(len(v))), \
            float(v.mean() + 1.96 * v.std(ddof=1) / np.sqrt(len(v)))

    diffs = {}
    for nu in NUS:
        for pi in PIS:
            w = wide.loc[(nu, pi)]
            m4m = np.maximum(w[("M1", 0)], w[("M3", 0)])
            v = (w[("M4", 0)] - m4m).to_numpy()
            se = v.std(ddof=1) / np.sqrt(len(v))
            drops = {k: diff(nu, pi, "Full", 32, m, 32)[0] for k, m in ABLATIONS.items()}
            diffs[(nu, pi)] = {
                "M6-M1": diff(nu, pi, "M6", 32, "M1", 0), "M4-max(M1,M3)": (float(v.mean()), float(v.mean() - 1.96 * se),
                                                                         float(v.mean() + 1.96 * se)),
                "M4-M3": diff(nu, pi, "M4", 0, "M3", 0), "M7-M6": diff(nu, pi, "M7", 32, "M6", 32),
                "M1-M0": diff(nu, pi, "M1", 0, "M0", 0), "M1s-M1": diff(nu, pi, "M1s", 0, "M1", 0),
                "Full-(-V)": diff(nu, pi, "Full", 32, "-V", 32), "drops": drops}
    power = det.assign(hit=det.p < 0.05).groupby(["nu", "pi", "comparison"]).hit.mean().unstack()
    return tab, {"diffs": diffs, "power": power}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vlm", type=str, default=None, help="08-2 결과 폴더 (기본: 최신)")
    a = ap.parse_args()
    vdir = en.latest("*_08_2_engines_*") if a.vlm is None else en.RESULTS_DIR / a.vlm
    v = en.vlm_ratings(vdir)
    ids = en.face_ids()
    faces = pf.Faces.load(ids)
    V, Vs, A = vlm_inputs(v, faces)
    def rho(X: dict) -> float:  # 한 얼굴의 12후보에 모두 같은 점수를 준 경우는 상관을 정의할 수 없어 뺀다
        return float(np.nanmean([stats.spearmanr(X[f], A[f]).statistic if np.nanstd(X[f]) > 0 else np.nan
                                 for f in ids]))

    rho_VA, rho_VsA = rho(V), rho(Vs)
    ties = {name: {"distinct_mean": float(np.mean([len(np.unique(X[f])) for f in ids])),
                   "constant_faces": int(sum(np.nanstd(X[f]) == 0 for f in ids))} for name, X in (("V", V), ("Vs", Vs))}
    run_dir = start_run("08_4_model_compare", models={"vlm_signal": V_MODEL, "vlm_alt": VS_MODEL},
                        data={"faces": "synthetic_v1 30", "vlm_run": vdir.name, "world": "06 preference.World + VLM anchor"},
                        params={"reps": a.reps, "nu": NUS, "pi": PIS, "n": NS, "folds": N_FOLD, "lam_b": 0.5,
                                "lam_common": 1.0, "hypotheses": HYP})
    t0 = time.time()
    jobs = [(nu, pi, r) for nu in NUS for pi in PIS for r in range(a.reps)]
    out, dets, ws = [], [], []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(V, Vs, A)) as ex:
        for i, (rows, det, w) in enumerate(ex.map(one_rep, jobs, chunksize=4), 1):
            out += rows
            dets += det
            ws += w
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    res, det, wdf = pd.DataFrame(out), pd.DataFrame(dets), pd.DataFrame(ws)
    res.to_csv(run_dir / "rep_metrics.csv", index=False, encoding="utf-8-sig")
    det.to_csv(run_dir / "detect.csv", index=False, encoding="utf-8-sig")
    wdf.to_csv(run_dir / "full_weights.csv", index=False, encoding="utf-8-sig")
    tab, s = summarize(res, det)
    tab.to_csv(run_dir / "summary_table.csv", index=False, encoding="utf-8-sig")
    s["power"].to_csv(run_dir / "power.csv", encoding="utf-8-sig")
    diffs, power = s["diffs"], s["power"]

    h = {
        "H4-1": all(diffs[(nu, pi)]["M6-M1"][1] > 0 for nu in NUS for pi in PIS),
        "H4-2": all(diffs[(nu, pi)]["M4-max(M1,M3)"][1] > 0 for nu in (0.3, 0.6) for pi in PIS),
        "H4-3": all(diffs[(0.0, pi)]["M4-M3"][0] > -0.005 for pi in PIS),
        "H4-4": all(diffs[(nu, pi)]["M7-M6"][0] < 0.01 for nu in NUS for pi in PIS),
        "H4-5": all(set(sorted(diffs[(nu, pi)]["drops"], key=lambda k: -diffs[(nu, pi)]["drops"][k])[:2]) == {"P", "b"}
                    for nu in NUS for pi in (0.5, 0.75)),
        "H4-6": bool(all(power.loc[(nu, 0.5), "M6>M1"] >= 0.8 for nu in (0.0, 0.3, 0.6))
                     and (power["M7>M6"] < 0.2).all()),
        "H4-7": diffs[(1.0, 0.5)]["M1-M0"][0] > 0,
    }
    summary = {
        "vlm": {"run": vdir.name, "n_ratings": len(v), "rho_V_A": rho_VA, "rho_Vs_A": rho_VsA, "ties": ties},
        "diffs": {f"nu={nu},pi={pi}": {k: ([round(x, 4) for x in val] if isinstance(val, tuple) else
                                           {kk: round(vv, 4) for kk, vv in val.items()})
                                       for k, val in dd.items()} for (nu, pi), dd in diffs.items()},
        "power": {f"nu={nu},pi={pi}": row.round(3).to_dict() for (nu, pi), row in power.iterrows()},
        "full_weights": wdf.groupby(["nu", "pi"])[[b for b in FULL if b in wdf]].mean().round(3)
        .reset_index().to_dict("records"),
        "hypotheses": {k: {"claim": HYP[k], "supported": bool(v)} for k, v in h.items()},
        "elapsed_min": round((time.time() - t0) / 60, 1),
    }
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary["hypotheses"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
