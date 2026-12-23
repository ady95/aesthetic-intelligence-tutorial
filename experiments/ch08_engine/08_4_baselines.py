"""08-4 보완(사후 분석): 고객 데이터만 쓰는 기준선, 정보량을 맞춘 VLM 기준선, 검출률의 구간.

    uv run python experiments/ch08_engine/08_4_baselines.py [--reps 100] [--workers 8]

08-4의 M6 − M1에는 고객 데이터(본인 평가 P, 목표 I, 쌍 비교 보정 b)와 나머지 엔진이 함께 들어 있다. 몫을 나누려고
08-4와 같은 세계·같은 난수에서 아래 모형을 더 맞춘다. 결과를 본 뒤에 추가한 분석이라 가설 판정은 하지 않는다.
- Cb   : 고객 쌍 비교만 (공통 점수 없음)
- CP   : P + b        CPI : P + I + b        VCPI : V + P + I + b (VLM에 같은 고객 정보를 준 것)
- M6   : 08-4의 M6 (저장된 08-4 결과와 같은지 확인한다)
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
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

_spec = importlib.util.spec_from_file_location("m084", Path(__file__).with_name("08_4_model_compare.py"))
m084 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m084)

FIT = {"CP": ("P",), "CPI": ("P", "I"), "VCPI": ("V", "P", "I"), "M6": m084.FIT["M6"][0]}
NS = (0, 8, 32)


def _init(V: dict, Vs: dict, A: dict) -> None:  # 자식 프로세스가 찾을 수 있게 이 파일에 둔다
    m084._init(V, Vs, A)


def one_rep(args: tuple[float, float, int]) -> list[dict]:
    nu, pi, r = args
    g = m084._G
    faces, folds = g["faces"], g["folds"]
    rng = np.random.default_rng([SEED, 84, r, int(nu * 100), int(pi * 100)])  # 08-4와 같은 난수
    d = pf.draw(faces, pf.World(personal=pi), rng, S_anchor=g["A"], anchor_share=nu)
    data = pf.client_data(faces, d)
    ids = faces.face_ids
    eng = {f: {"E": d.E[f], "P": d.P[f], "I": d.I[f], "V": g["V"][f]} for f in ids}
    Fm = {m: {f: en.features(bl, faces.X.loc[faces.cids[f]].to_numpy(), faces.geom.loc[f].to_numpy(), eng[f])
              for f in ids} for m, bl in FIT.items()}
    rows = []
    for k in range(m084.N_FOLD):
        tr = [f for f in ids if folds[f] != k]
        mods = {m: en.Model(bl, names=Fm[m][ids[0]][1]).fit({f: Fm[m][f][0] for f in ids}, data, tr)
                for m, bl in FIT.items()}
        for f in (f for f in ids if folds[f] == k):
            li, ri, y, sp = data[f]
            te, tri = sp == "test", np.flatnonzero(sp == "train")
            for n in NS:
                ix = tri[:n]
                sc = {m: mod.predict(*Fm[m][f], (li[ix], ri[ix], y[ix]) if n else None).score
                      for m, mod in mods.items()}
                sc["Cb"] = (pf.logit_map(pf.diff(np.eye(12), li[ix], ri[ix]), y[ix], 0.5)[0] if n else np.zeros(12))
                for m, s in sc.items():
                    rows.append({"nu": nu, "pi": pi, "rep": r, "model": m, "n": n, "face": f,
                                 "true_acc": pf.true_acc(s, d.u[f]), "ndcg3": pf.ndcg(s, d.u[f], 3),
                                 "acc": pf.pair_acc(s, li[te], ri[te], y[te])})
    df = pd.DataFrame(rows)
    out = df.groupby(["nu", "pi", "rep", "model", "n"])[["true_acc", "ndcg3", "acc"]].mean().reset_index()
    a = df[(df.model == "M6") & (df.n == 32)].set_index("face").acc
    b = df[(df.model == "CPI") & (df.n == 32)].set_index("face").acc
    dd = (a - b).to_numpy()
    out["p_M6_CPI"] = float(stats.ttest_1samp(dd, 0, alternative="greater").pvalue) if dd.std() > 0 else 1.0
    return out.to_dict("records")


def mean_ci(v: np.ndarray) -> list[float]:
    se = v.std(ddof=1) / np.sqrt(len(v))
    return [round(float(x), 4) for x in (v.mean(), v.mean() - 1.96 * se, v.mean() + 1.96 * se)]


def wilson(k: int, n: int) -> list[float]:
    ci = stats.binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return [round(k / n, 4), round(float(ci.low), 4), round(float(ci.high), 4)]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    vdir, base = en.latest("*_08_2_engines_*"), en.latest("*_08_4_model_compare_*")
    faces = pf.Faces.load(en.face_ids())
    V, Vs, A = m084.vlm_inputs(en.vlm_ratings(vdir), faces)
    run_dir = start_run("08_4_baselines", models={"vlm_signal": m084.V_MODEL},
                        data={"vlm_run": vdir.name, "base_run": base.name},
                        params={"reps": a.reps, "nu": m084.NUS, "pi": m084.PIS, "n": NS, "models": FIT,
                                "status": "사후 분석 (가설 없음)"})
    t0 = time.time()
    jobs = [(nu, pi, r) for nu in m084.NUS for pi in m084.PIS for r in range(a.reps)]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(V, Vs, A)) as ex:
        res = pd.DataFrame([x for rows in ex.map(one_rep, jobs, chunksize=8) for x in rows])
    res.to_csv(run_dir / "rep_metrics.csv", index=False, encoding="utf-8-sig")
    old = pd.read_csv(base / "rep_metrics.csv")
    key = ["nu", "pi", "rep", "model", "n"]
    chk = res[res.model == "M6"].merge(old[old.model == "M6"], on=key, suffixes=("", "_old"))
    w = res.pivot_table(index=["nu", "pi", "rep"], columns=["model", "n"], values="true_acc")
    m1 = old[(old.model == "M1")].set_index(["nu", "pi", "rep"]).true_acc.reindex(w.index)
    diffs = {}
    for (nu, pi), g in w.groupby(level=[0, 1]):
        diffs[f"nu={nu},pi={pi}"] = {
            "CPI-M1": mean_ci((g[("CPI", 32)] - m1.loc[g.index]).to_numpy()),
            "M6-CPI": mean_ci((g[("M6", 32)] - g[("CPI", 32)]).to_numpy()),
            "M6-CPI_n0": mean_ci((g[("M6", 0)] - g[("CPI", 0)]).to_numpy()),
            "M6-VCPI": mean_ci((g[("M6", 32)] - g[("VCPI", 32)]).to_numpy()),
            "VCPI-CPI": mean_ci((g[("VCPI", 32)] - g[("CPI", 32)]).to_numpy())}
    p6 = res[(res.model == "M6") & (res.n == 32)]
    det = pd.read_csv(base / "detect.csv")
    det = det[det.comparison == "M7>M6"]
    summary = {
        "m6_check": {"rows": len(chk), "max_abs_diff": float((chk.true_acc - chk.true_acc_old).abs().max())},
        "table": res.groupby(["nu", "pi", "model", "n"])[["true_acc", "ndcg3", "acc"]].mean().round(4)
        .reset_index().to_dict("records"),
        "diffs": diffs,
        "detect_M6_CPI": {f"nu={k[0]},pi={k[1]}": wilson((g < 0.05).sum(), len(g))
                          for k, g in p6.groupby(["nu", "pi"]).p_M6_CPI},
        "detect_M7_M6": {f"nu={k[0]},pi={k[1]}": wilson((g < 0.05).sum(), len(g)) for k, g in det.groupby(["nu", "pi"]).p},
        "detect_M7_M6_all": wilson((det.p < 0.05).sum(), len(det)),
        "minutes": round((time.time() - t0) / 60, 2)}
    finish_run(run_dir, summary=summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "table"}, ensure_ascii=False, indent=1))
    t = res[res.pi == 0.5].groupby(["model", "n", "nu"]).true_acc.mean().unstack("nu")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
