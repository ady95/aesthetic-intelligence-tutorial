"""09-4 개인 취향의 분야 간 전이: 눈썹에서 배운 취향이 입술 추천을 돕는가, 언제 해가 되는가.

사람의 분야 간 선호 자료가 아직 없으므로, 답을 아는 가상 세계에서 전이 방법을 검증한다 (06장과 같은 원칙).
세계의 재료 중 후보의 스타일 축 값은 실제 렌더 측정값이고, 사람의 취향과 응답만 가상이다.

스타일 축 (분야마다 전체 후보 기준 z)
- 강도(공통 축, 세 분야): 눈썹 = 측정 강도(08장 정의) / 입술 = 원본 대비 ΔE00 / 헤어 컬러 = 원본 머리색 대비 ΔE76
- 색온도(입술·헤어만): 입술·머리카락 영역 평균 색상각
- 분야 고유 특성: 눈썹 설계 파라미터 4 / 입술 기법 4종 / 헤어 명도

고객 c의 분야 d 효용: u = √(1-π)·S_d + √π·Pers_d,  Pers_d = z(√φ·z(X_공통·w_d) + √(1-φ-ι)·z(X_고유·v_d) + √ι·z(잡음))
  w_d = √τ·c + √(1-τ)·e_d    (c: 고객 공통 취향, e_d: 분야 고유 취향, τ: 공유 비율)
응답: P(왼쪽) = σ(κ(u_l - u_r)), κ = 2 (06장과 같다)

입술 추천 방법 (집단 점수 S는 안다고 둔다 = 집단 모형이 충분히 학습된 상태)
- pop        : S만
- target     : 입술 쌍 n개로 개인 가중치 MAP, 사전 평균 0
- naive      : 사전 평균 = 눈썹에서 추정한 강도 가중치 (그대로 옮김)
- eb         : 사전 평균 = b̂ × 눈썹 강도 가중치. b̂는 두 분야를 모두 응답한 이전 고객 풀에서 회귀로 추정 (경험적 베이즈)
- eb_hair    : 출처를 헤어 컬러로 바꾼 eb (강도·색온도 두 축이 옮겨 간다)

    uv run python experiments/ch09_transfer/09_4_transfer.py [--worlds 20]

가설 (실행 전에 고정, 가상 세계 기준)
- H9-4a τ = 0.5, 입술 응답 0쌍: eb의 참 순서 일치율이 pop보다 0.02 이상 높다 (95% CI 하한 > 0)
- H9-4b τ = 0.5, 입술 응답 8쌍: eb가 target보다 높다 (95% CI 하한 > 0)
- H9-4c τ = 0 (공유 없음), 입술 응답 8쌍: naive는 target보다 낮고(CI 상한 < 0), eb의 손실은 0.005 이내다
실제 자료 (탐색): 얼굴마다 VLM 어울림의 강도 기울기가 분야 사이에 일관된가 (08-2·09-1·09-2 평가)
사후 탐색 (가설 판정 뒤 추가): oracle_shared — 입술의 공통 축 몫을 정확히 알 때의 상한 (전이로 얻을 수 있는 최대치)
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import domain_eval as de
from aesthetic_intel import domains as dm
from aesthetic_intel import engine as en
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

PI, PHI, IOTA, KAPPA, LAM = 0.5, 0.5, 0.3, 2.0, 1.0
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_TARGET = [0, 4, 8, 16, 32]
N_SOURCE = 32  # 06장 학습 쌍 수와 같다
N_POOL = 200
POWER_N = [30, 50, 100, 200, 400]
N_POWER_SIM = 100
METHODS = ["pop", "target", "naive", "eb", "eb_hair"]
HYPOTHESES = {
    "H9-4a": "τ=0.5, 입술 0쌍: eb − pop ≥ 0.02 그리고 95% CI 하한 > 0 (참 순서 일치율)",
    "H9-4b": "τ=0.5, 입술 8쌍: eb − target의 95% CI 하한 > 0",
    "H9-4c": "τ=0, 입술 8쌍: naive − target의 95% CI 상한 < 0 그리고 eb − target ≥ −0.005",
}


# ---------------------------------------------------------------- 실제 재료
def _lab(L, C, h):
    r = np.radians(h)
    return np.stack([L, C * np.cos(r), C * np.sin(r)], axis=-1)


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=1)


def materials() -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """분야 → 얼굴 → {"sh": 공통 축 (n, 2), "sp": 고유 특성 (n, k), "ids": 후보 id}. 강도·색온도는 분야 전체 z."""
    P, R, F = en.plan(), en.render_table(), en.face_table()
    inten = en.measured_intensity(P, R, F)
    lipM = pd.read_csv(en.latest("*_09_1_lip_*") / "measures.csv").set_index("id")
    hairM = pd.read_csv(en.latest("*_09_2_hair_*") / "measures.csv").set_index("id")
    lipM = lipM[~lipM.index.str.endswith("r")]
    hairM = hairM[~hairM.index.str.endswith("r") & ~hairM.index.str.contains("_HS")]
    faces = sorted(set(P.face_id) & {i.split("_")[0] for i in lipM.index} & {i.split("_")[0] for i in hairM.index})
    out: dict = {"brow": {}, "lip": {}, "hair": {}}
    # 눈썹
    bi = z(inten.reindex(P.candidate_id).dropna())
    Pb = P.set_index("candidate_id")
    for f in faces:
        ids = [c for c in Pb.index[Pb.face_id == f] if c in bi.index]
        sp = Pb.loc[ids, ["thickness", "length", "archHeight", "angle"]].astype(float).fillna(
            {"thickness": 0.5, "length": 0.5, "archHeight": 0.5, "angle": 0.0})
        sp = ((sp - [0.5, 0.5, 0.5, 0.0]) / [0.3, 0.3, 0.3, 8.0]).to_numpy()
        out["brow"][f] = {"ids": ids, "sh": np.c_[bi[ids].to_numpy(), np.zeros(len(ids))], "sp": sp}
    # 입술
    li, lh = z(lipM.lip_dE), z(lipM.lip_h)
    lp = de.batch_specs(de.latest_batch("lip"))
    for f in faces:
        ids = [i for i in lipM.index if i.startswith(f + "_")]
        tech = lp.reindex(ids).technique
        sp = np.stack([(tech == t).to_numpy(float) for t in dm.LIP_TECHNIQUES], axis=1)
        out["lip"][f] = {"ids": ids, "sh": np.c_[li[ids], lh[ids]], "sp": sp}
    # 헤어 컬러
    lab = _lab(hairM.hair_L.to_numpy(), hairM.hair_C.to_numpy(), hairM.hair_h.to_numpy())
    hl = pd.DataFrame(lab, index=hairM.index)
    dE = pd.Series({i: float(np.linalg.norm(hl.loc[i] - hl.loc[i.split("_")[0] + "_before"])) for i in hairM.index})
    hi, hh, hL = z(dE), z(hairM.hair_h), z(hairM.hair_L)
    for f in faces:
        ids = [i for i in hairM.index if i.startswith(f + "_")]
        out["hair"][f] = {"ids": ids, "sh": np.c_[hi[ids], hh[ids]], "sp": hL[ids].to_numpy()[:, None]}
    return out


# ---------------------------------------------------------------- 가상 세계
def utilities(mat: dict, f: str, rng: np.random.Generator, tau: float, pop: dict) -> tuple[dict, np.ndarray]:
    """고객 한 명(얼굴 f)의 세 분야 효용과 공통 취향 c. pop: 분야별 집단 가중치 (세계마다 고정)."""
    c = rng.normal(size=2)
    u = {}
    for d in ["brow", "lip", "hair"]:
        m = mat[d][f]
        w = np.sqrt(tau) * c + np.sqrt(1 - tau) * rng.normal(size=2)
        v = rng.normal(size=m["sp"].shape[1])
        n = len(m["ids"])
        shared = pf._z(m["sh"] @ w)
        pers = pf._z(np.sqrt(PHI) * shared + np.sqrt(1 - PHI - IOTA) * pf._z(m["sp"] @ v)
                     + np.sqrt(IOTA) * pf._z(rng.normal(size=n)))
        S = pf._z(m["sh"] @ pop[d][0] + m["sp"] @ pop[d][1] + 0.5 * rng.normal(size=n))
        pers = pf._orth(pers, S)
        u[d] = {"u": np.sqrt(1 - PI) * S + np.sqrt(PI) * pers, "S": S, "shared": shared}
    return u, c


def pairs(n: int, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    i, j = np.triu_indices(n, 1)
    sel = rng.permutation(len(i))[:k]
    flip = rng.random(len(sel)) < 0.5
    return np.where(flip, j[sel], i[sel]), np.where(flip, i[sel], j[sel])


def respond(u: np.ndarray, li, ri, rng) -> np.ndarray:
    return (rng.random(len(li)) < 1 / (1 + np.exp(-KAPPA * (u[li] - u[ri])))).astype(float)


def fit(m: dict, S: np.ndarray, li, ri, y, mean=None) -> np.ndarray:
    """개인 가중치 [공통 2, 고유 k]. 오프셋 = κ√(1-π)·ΔS. 사전 N(mean, 1/λ). 반환: 후보 점수."""
    X = np.c_[m["sh"], m["sp"]]
    p = X.shape[1]
    if len(li) == 0:
        w = np.zeros(p) if mean is None else np.asarray(mean, float)
    else:
        w, _ = pf.logit_map(X[li] - X[ri], y, LAM, mean, KAPPA * np.sqrt(1 - PI) * (S[li] - S[ri]))
    return w


def score(m: dict, S: np.ndarray, w: np.ndarray) -> np.ndarray:
    return KAPPA * np.sqrt(1 - PI) * S + np.c_[m["sh"], m["sp"]] @ w


def world_pop(mat: dict, rng) -> dict:
    return {d: (rng.normal(size=2), rng.normal(size=mat[d][next(iter(mat[d]))]["sp"].shape[1])) for d in mat}


def source_w(mat, d, f, u, rng, n=N_SOURCE) -> np.ndarray:
    m = mat[d][f]
    li, ri = pairs(len(m["ids"]), n, rng)
    return fit(m, u[d]["S"], li, ri, respond(u[d]["u"], li, ri, rng))


def slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.cov(x, y)[0, 1] / np.var(x, ddof=1))


def pool_slope(mat, faces, tau, pop, rng) -> dict[str, np.ndarray]:
    """이전 고객 풀(두 분야 각 32쌍)에서 출처 → 입술 공통 축 가중치의 회귀 기울기."""
    rows = []
    for _ in range(N_POOL):
        f = faces[rng.integers(len(faces))]
        u, _ = utilities(mat, f, rng, tau, pop)
        rows.append((source_w(mat, "brow", f, u, rng)[:2], source_w(mat, "hair", f, u, rng)[:2],
                     source_w(mat, "lip", f, u, rng)[:2]))
    b, h, t = (np.array([r[i] for r in rows]) for i in range(3))
    return {"brow": np.array([slope(b[:, 0], t[:, 0]), 0.0]),
            "hair": np.array([slope(h[:, 0], t[:, 0]), slope(h[:, 1], t[:, 1])])}


def run_world(mat, faces, tau, seed) -> list[dict]:
    rng = np.random.default_rng([SEED, 94, seed, int(tau * 100)])
    pop = world_pop(mat, rng)
    b = pool_slope(mat, faces, tau, pop, rng)
    rows = []
    for f in faces:
        u, _ = utilities(mat, f, rng, tau, pop)
        m, S, ut = mat["lip"][f], u["lip"]["S"], u["lip"]["u"]
        k = m["sp"].shape[1]
        wb = source_w(mat, "brow", f, u, rng)
        wh = source_w(mat, "hair", f, u, rng)
        means = {"target": None, "naive": np.r_[wb[0], 0.0, np.zeros(k)],
                 "eb": np.r_[b["brow"] * wb[:2], np.zeros(k)], "eb_hair": np.r_[b["hair"] * wh[:2], np.zeros(k)]}
        li_all, ri_all = pairs(len(m["ids"]), max(N_TARGET), rng)
        y_all = respond(ut, li_all, ri_all, rng)
        for nt in N_TARGET:
            li, ri, y = li_all[:nt], ri_all[:nt], y_all[:nt]
            for meth in METHODS:
                sc = KAPPA * np.sqrt(1 - PI) * S if meth == "pop" else score(m, S, fit(m, S, li, ri, y, means[meth]))
                rows.append({"tau": tau, "world": seed, "face": f, "n_target": nt, "method": meth,
                             "acc": pf.true_acc(sc, ut), "top1": pf.top_hit(sc, ut, 1), "top3": pf.top_hit(sc, ut, 3)})
        # 사후 탐색 상한: 입술 공통 축 몫(√φ·z(X_공통 w_입술))을 정확히 안다고 둘 때 (난수를 쓰지 않음)
        orc = KAPPA * np.sqrt(1 - PI) * S + KAPPA * np.sqrt(PI) * np.sqrt(PHI) * u["lip"]["shared"]
        rows.append({"tau": tau, "world": seed, "face": f, "n_target": 0, "method": "oracle_shared",
                     "acc": pf.true_acc(orc, ut), "top1": pf.top_hit(orc, ut, 1), "top3": pf.top_hit(orc, ut, 3)})
        rows.append({"tau": tau, "world": seed, "face": f, "n_target": -1, "method": "slope_brow",
                     "acc": float(b["brow"][0])})
        rows.append({"tau": tau, "world": seed, "face": f, "n_target": -1, "method": "slope_hair",
                     "acc": float(b["hair"][0])})
    return rows


def contrast(d: pd.DataFrame, tau: float, nt: int, a: str, b: str) -> dict:
    """방법 a − b의 참 순서 일치율 차: 세계 평균의 평균 ± 1.96 SE (세계 단위)."""
    x = d[(d.tau == tau) & (d.n_target == nt)].pivot_table(index=["world", "face"], columns="method", values="acc")
    w = (x[a] - x[b]).groupby(level="world").mean()
    se = float(w.std(ddof=1) / np.sqrt(len(w)))
    return {"diff": float(w.mean()), "ci": [float(w.mean() - 1.96 * se), float(w.mean() + 1.96 * se)], "worlds": len(w)}


def power(mat, faces, seed=0) -> list[dict]:
    """사람 연구 설계: 고객 N명이 두 분야를 각 32쌍 응답할 때, 눈썹·입술 강도 가중치 추정값의 Spearman이
    단측 p < 0.05로 0보다 큰 비율 (τ별)."""
    rows = []
    for tau in [0.0, 0.25, 0.5]:
        rng = np.random.default_rng([SEED, 95, seed, int(tau * 100)])
        hits = {n: 0 for n in POWER_N}
        rhos = {n: [] for n in POWER_N}
        for _ in range(N_POWER_SIM):
            pop = world_pop(mat, rng)
            wb, wl = [], []
            for _ in range(max(POWER_N)):
                f = faces[rng.integers(len(faces))]
                u, _ = utilities(mat, f, rng, tau, pop)
                wb.append(source_w(mat, "brow", f, u, rng)[0])
                wl.append(source_w(mat, "lip", f, u, rng)[0])
            for n in POWER_N:
                r = stats.spearmanr(wb[:n], wl[:n])
                rhos[n].append(r.statistic)
                hits[n] += (r.statistic > 0) and (r.pvalue / 2 < 0.05)
        for n in POWER_N:
            rows.append({"tau": tau, "N": n, "power": hits[n] / N_POWER_SIM, "rho_mean": float(np.mean(rhos[n]))})
    return rows


# ---------------------------------------------------------------- 실제 자료: VLM 강도 기울기의 분야 간 일관성
def vlm_slopes() -> dict:
    P, R, F = en.plan(), en.render_table(), en.face_table()
    inten = en.measured_intensity(P, R, F)
    lip_run, hair_run = en.latest("*_09_1_lip_*"), en.latest("*_09_2_hair_*")
    lipM = pd.read_csv(lip_run / "measures.csv").set_index("id")
    hairM = pd.read_csv(hair_run / "measures.csv").set_index("id")
    lab = pd.DataFrame(_lab(hairM.hair_L.to_numpy(), hairM.hair_C.to_numpy(), hairM.hair_h.to_numpy()), index=hairM.index)
    hdE = pd.Series({i: float(np.linalg.norm(lab.loc[i] - lab.loc[i.split("_")[0] + "_before"])) for i in hairM.index})
    src = {"brow": (en.vlm_ratings(), inten, r"_[AS]\d+$|_before$"),
           "lip": (de.ratings(lip_run, "lip"), lipM.lip_dE, r"_L\d+$|_before$"),
           "hair": (de.ratings(hair_run, "hair"), hdE, r"_HC\d+$|_before$")}
    warm = {"lip": lipM.lip_h, "hair": hairM.hair_h}

    def slopes(v, x, pat, model, reps):
        s = v[(v.model == model) & v.rep.isin(reps) & v.image.str.contains(pat)].groupby("image").fit.mean()
        out = {}
        for f, g in s.groupby(s.index.str.split("_").str[0]):
            xx = x.reindex(g.index)
            ok = xx.notna()
            if ok.sum() >= 5 and g[ok].nunique() > 1:
                out[f] = stats.spearmanr(g[ok], xx[ok]).statistic
        return pd.Series(out)

    res = {}
    for m in de.MODELS:
        sl = {d: slopes(v, x, pat, m, (0, 1, 2)) for d, (v, x, pat) in src.items()}
        rel = {}
        for d, (v, x, pat) in src.items():  # 반복 반분 신뢰도 (rep 0 vs rep 1·2)
            a, b = slopes(v, x, pat, m, (0,)), slopes(v, x, pat, m, (1, 2))
            j = pd.concat([a, b], axis=1).dropna()
            rel[d] = float(stats.spearmanr(j[0], j[1]).statistic)
        cross = {}
        for a, b in [("brow", "lip"), ("brow", "hair"), ("lip", "hair")]:
            j = pd.concat([sl[a], sl[b]], axis=1).dropna()
            r = stats.spearmanr(j[0], j[1])
            cross[f"{a}~{b}"] = {"rho": float(r.statistic), "p": float(r.pvalue), "faces": len(j)}
        ws = {d: slopes(src[d][0], warm[d], src[d][2], m, (0, 1, 2)) for d in warm}
        j = pd.concat([ws["lip"], ws["hair"]], axis=1).dropna()
        r = stats.spearmanr(j[0], j[1])
        cross["warm lip~hair"] = {"rho": float(r.statistic), "p": float(r.pvalue), "faces": len(j)}
        res[m] = {"mean_slope": {d: float(s.mean()) for d, s in sl.items()},
                  "positive_faces": {d: int((s > 0).sum()) for d, s in sl.items()},
                  "split_half": rel, "cross": cross}
    return res


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=20)
    a = ap.parse_args()
    mat = materials()
    faces = sorted(mat["lip"])
    run_dir = start_run("09_4_transfer", models={},
                        data={"faces": len(faces), "lip_run": en.latest("*_09_1_lip_*").name,
                              "hair_run": en.latest("*_09_2_hair_*").name, "brow_render": en.RENDER_BATCH.name},
                        params={"pi": PI, "phi": PHI, "iota": IOTA, "kappa": KAPPA, "lambda": LAM, "taus": TAUS,
                                "n_target": N_TARGET, "n_source": N_SOURCE, "n_pool": N_POOL, "worlds": a.worlds,
                                "hypotheses": HYPOTHESES})
    rows = []
    for tau in TAUS:
        for s in range(a.worlds):
            rows += run_world(mat, faces, tau, s)
        print("tau", tau, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(run_dir / "sim.csv", index=False, encoding="utf-8-sig")
    acc = d[d.n_target >= 0].groupby(["tau", "n_target", "method"])[["acc", "top1", "top3"]].mean().round(4)
    acc.to_csv(run_dir / "accuracy.csv", encoding="utf-8-sig")
    con = {}
    for tau in TAUS:
        for nt in N_TARGET:
            for a_, b_ in [("eb", "pop"), ("eb", "target"), ("naive", "target"), ("eb_hair", "target"),
                           ("target", "pop")]:
                con[f"tau{tau}|n{nt}|{a_}-{b_}"] = contrast(d, tau, nt, a_, b_)
    pd.DataFrame([{"key": k, **v} for k, v in con.items()]).to_csv(run_dir / "contrasts.csv", index=False,
                                                                  encoding="utf-8-sig")
    slopes = d[d.n_target < 0].groupby(["tau", "method"]).acc.mean().unstack().round(3)
    pw = power(mat, faces)
    pd.DataFrame(pw).to_csv(run_dir / "power.csv", index=False, encoding="utf-8-sig")
    vs = vlm_slopes()
    h = {
        "H9-4a": con["tau0.5|n0|eb-pop"]["diff"] >= 0.02 and con["tau0.5|n0|eb-pop"]["ci"][0] > 0,
        "H9-4b": con["tau0.5|n8|eb-target"]["ci"][0] > 0,
        "H9-4c": con["tau0.0|n8|naive-target"]["ci"][1] < 0 and con["tau0.0|n8|eb-target"]["diff"] >= -0.005,
    }
    summary = {"faces": len(faces), "candidates": {d_: float(np.mean([len(v["ids"]) for v in mat[d_].values()]))
                                                   for d_ in mat},
               "accuracy": {f"tau{t}|n{n}": acc.loc[(t, n)].acc.to_dict() for t in TAUS for n in N_TARGET},
               "contrasts": con, "pool_slope": {str(t): slopes.loc[t].to_dict() for t in TAUS}, "power": pw,
               "vlm_slopes": vs,
               "hypotheses": {k: {"claim": HYPOTHESES[k], "supported": bool(v)} for k, v in h.items()}}
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary["hypotheses"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
