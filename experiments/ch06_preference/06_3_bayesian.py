"""06-3 Bayesian Preference Learning: 계층 모형으로 공유 취향과 개인 취향을 나누고, 예측 확률의 보정을 본다 (가상 시나리오).

    uv sync --extra features --extra bayes
    uv run python experiments/ch06_preference/06_3_bayesian.py [--reps 100] [--skip-mcmc]

06-2의 혼합 모형(공통 점수 + 후보별 개인 보정 b)을 계층 모형으로 다시 쓴다.
    P(왼쪽 선택) = σ(공통_l - 공통_r + b_l - b_r),   b_c ~ N(0, τ² I)   (고객마다)
- τ (개인 취향의 크기)를 사람이 정하지 않고, 학습용 고객들의 쌍 비교 전부로 주변 우도를 최대화해 정한다
  (경험적 베이즈, 라플라스 근사로 주변 우도 계산, τ 격자 0.1~5 로그 간격 40개)
- 새 고객은 n쌍으로 b의 사후분포(라플라스 근사: 평균 m, 공분산 H⁻¹)를 얻고, 검증 쌍의 선택 확률을
  사후분포로 적분해 낸다: p = σ(μ / sqrt(1 + π s² / 8))  (MacKay 근사, μ·s²는 점수 차이의 사후 평균·분산)
- 공통 점수를 어떻게 얻느냐에 따라 두 갈래로 나눈다
  sep_*  : 06-2처럼 공통 모형을 개인 보정 없이 따로 맞춘 뒤 오프셋으로 고정
  hier_* : 공통 가중치와 학습용 고객 전원의 b를 한 모형에서 함께 맞춘다(결합 MAP). τ도 이 모형의 주변 우도로 정한다
  (설계 변경 기록: 반복 1회 시험 실행에서 sep 방식에 사후 적분을 더하면 확률이 0.5 쪽으로 과하게 줄었다.
   따로 맞춘 공통 모형의 계수는 개인 차이를 잡음으로 흡수해 이미 작아져(감쇠) 있으므로 불확실성이 두 번 들어간다.
   그래서 결합 모형 hier_*를 추가했고, 가설은 전체 실행 전에 hier_bayes 기준으로 고정했다)
- 비교: sep_common(따로 맞춘 공통 점수만), map_fixed(06-2 hyb_item, λ = 0.5 고정, 점추정 확률),
  mle(λ = 0.01, 점추정), sep_bayes(따로 맞춘 공통 + 경험적 베이즈 τ + 사후 적분),
  hier_common(결합 모형 공통 점수 + 사전분포 적분), hier_map(결합 + 점추정 확률), hier_bayes(결합 + 사후 적분)
- 지표: 검증 16쌍의 Brier 점수·기대 보정 오차(ECE, 10구간)·로그 손실·정확도, 순위 지표(06-2와 같음),
  가상 세계에서만 가능한 "참 선택 확률과의 절대 오차" |p - σ(κ (u_l - u_r))|
- 근사 확인: π = 0.5 반복 1회에서 고객 30명의 첫 12쌍으로 PyMC(NUTS) 계층 모형(τ ~ HalfNormal(2))을 돌려
  τ 사후분포와 검증 쌍 예측 확률을 라플라스 근사(같은 자료의 경험적 베이즈)와 비교한다
- n = 0, 2, 4, 8, 12, 16, 32 / π = 0.25·0.5·0.75 / 반복 100회

가설 (실행 전에 고정)
- H3-1 보정: n = 4·12에서 hier_bayes의 Brier 점수가 mle보다 낮다 (차이 95% 범위가 0 제외, 세 시나리오)
- H3-2 근사: 라플라스 경험적 베이즈 τ(결합 모형 공통 점수를 오프셋으로 고정)가 MCMC τ의 95% 신용구간 안에 있고, 검증 쌍 예측 확률의 평균 절대 차이 < 0.02
- H3-3 분리: 결합 모형 경험적 베이즈 τ의 반복 간 95% 범위가 이웃한 시나리오끼리 겹치지 않는다 (π가 클수록 τ가 크다)
- H3-4 순위 손실 없음: n = 12에서 hier_bayes의 참 순서 일치율이 map_fixed보다 0.005 이상 낮지 않다 (평균 차이, 세 시나리오)
- H3-5 참 확률: n = 12에서 hier_bayes의 참 선택 확률 절대 오차가 map_fixed보다 작다 (차이 95% 범위가 0 제외, 세 시나리오)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

SCEN = (0.25, 0.5, 0.75)
NS = (0, 2, 4, 8, 12, 16, 32)
N_REP, N_FOLD = 100, 5
TAUS = np.exp(np.linspace(np.log(0.1), np.log(5.0), 40))
LAM_FIXED, LAM_MLE, LAM_COMMON = 0.5, 0.01, 1.0
NOP = ("G", "S", "E", "I")
EYE = np.eye(12)
HYP = {
    "H3-1": "n = 4·12 hier_bayes Brier < mle (세 시나리오)",
    "H3-2": "라플라스 EB τ ∈ MCMC τ 95% 신용구간, 예측 확률 평균 절대 차이 < 0.02",
    "H3-3": "EB τ의 반복 간 95% 범위가 이웃 시나리오끼리 겹치지 않음",
    "H3-4": "n = 12 hier_bayes 참 순서 일치율 ≥ map_fixed - 0.005 (세 시나리오)",
    "H3-5": "n = 12 hier_bayes 참 확률 절대 오차 < map_fixed (세 시나리오)",
}


def sig(z):
    return 1 / (1 + np.exp(-z))


def evidence(De: np.ndarray, y: np.ndarray, off: np.ndarray, tau: float) -> float:
    """라플라스 근사 주변 로그 우도 log p(y | τ)."""
    prec = 1 / tau**2
    m, H = pf.logit_map(De, y, prec, offset=off)
    z = off + De @ m
    ll = np.sum(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z))
    return float(ll - 0.5 * prec * m @ m - 0.5 * np.linalg.slogdet(H)[1] + 0.5 * 12 * np.log(prec))


def eb_tau(blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """고객별 (De, y, off) 묶음 → 주변 우도 합을 최대화하는 τ (격자)."""
    ev = [sum(evidence(De, y, off, t) for De, y, off in blocks) for t in TAUS]
    return float(TAUS[int(np.argmax(ev))])


def joint_design(tr, F, data):
    """학습용 고객 전원의 쌍 → [공통 특성 차이 | 고객 블록의 후보 차이] 설계 행렬."""
    p, C = F[tr[0]].shape[1], len(tr)
    rows, ys = [], []
    for ci, f in enumerate(tr):
        li, ri, yy, sp = data[f]
        keep = sp != "repeat"
        l, r = li[keep], ri[keep]
        D = np.zeros((len(l), p + 12 * C))
        D[:, :p] = pf.diff(F[f], l, r)
        D[np.arange(len(l)), p + 12 * ci + l] += 1
        D[np.arange(len(l)), p + 12 * ci + r] -= 1
        rows.append(D)
        ys.append(yy[keep])
    return np.vstack(rows), np.concatenate(ys), p


def joint_evidence(D, y, p, tau, init=None):
    prec = np.r_[np.full(p, LAM_COMMON), np.full(D.shape[1] - p, 1 / tau**2)]
    th, H = pf.logit_map(D, y, prec, tol=1e-7, init=init)
    z = D @ th
    ll = np.sum(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z))
    ev = ll - 0.5 * np.sum(prec * th**2) - 0.5 * np.linalg.slogdet(H)[1] + 0.5 * np.sum(np.log(prec))
    return float(ev), th


def hier_fit(tr, F, data) -> tuple[float, np.ndarray]:
    """공통 가중치 + 고객별 b를 함께 맞추고 τ는 라플라스 주변 우도로 정한다 → (τ, 공통 가중치)."""
    D, y, p = joint_design(tr, F, data)
    cache = {}

    def neg(lt):
        ev, th = joint_evidence(D, y, p, float(np.exp(lt)), cache.get("th"))
        cache["th"] = th
        return -ev

    res = minimize_scalar(neg, bounds=(np.log(TAUS[0]), np.log(TAUS[-1])), method="bounded",
                          options={"xatol": 0.02})
    tau = float(np.exp(res.x))
    _, th = joint_evidence(D, y, p, tau, cache.get("th"))
    return tau, th[:p]


def predict(common: np.ndarray, m: np.ndarray, Sigma: np.ndarray | None, l, r) -> np.ndarray:
    mu = common[l] - common[r] + m[l] - m[r]
    if Sigma is None:
        return sig(mu)
    s2 = Sigma[l, l] + Sigma[r, r] - 2 * Sigma[l, r]
    return sig(mu / np.sqrt(1 + np.pi * s2 / 8))


def common_scores(faces, d, data, F, tr):
    keep = {f: data[f][3] != "repeat" for f in tr}
    D = np.vstack([pf.diff(F[f], *data[f][:2])[keep[f]] for f in tr])
    y = np.concatenate([data[f][2][keep[f]] for f in tr])
    return pf.logit_map(D, y, LAM_COMMON)[0]


def one_rep(faces: pf.Faces, w: pf.World, rng: np.random.Generator, folds: dict[str, int]) -> tuple[list, dict]:
    d = pf.draw(faces, w, rng)
    data = pf.client_data(faces, d)
    F = {f: np.column_stack([faces.X.loc[faces.cids[f]].to_numpy(), pf.components(d, f, NOP)])
         for f in faces.face_ids}
    rows, taus = [], {"sep": [], "hier": []}
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        w_sep = common_scores(faces, d, data, F, tr)
        blocks = []
        for f in tr:
            li, ri, yy, sp = data[f]
            keep = sp != "repeat"
            c = F[f] @ w_sep
            blocks.append((pf.diff(EYE, li[keep], ri[keep]), yy[keep], (c[li] - c[ri])[keep]))
        tau_s = eb_tau(blocks)
        tau_h, w_hier = hier_fit(tr, F, data)
        taus["sep"].append(tau_s)
        taus["hier"].append(tau_h)
        for fid in (f for f in faces.face_ids if folds[f] == k):
            li, ri, yy, sp = data[fid]
            te = sp == "test"
            tri = np.flatnonzero(sp == "train")
            u = d.u[fid]
            c_sep, c_hier = F[fid] @ w_sep, F[fid] @ w_hier
            lt, rt, yt = li[te], ri[te], yy[te]
            p_true = sig(w.kappa * (u[lt] - u[rt]))
            for n in NS:
                idx = tri[:n]
                l, r, yn = li[idx], ri[idx], yy[idx]
                z = np.zeros(12)
                # 모형 → (공통 점수, 개인 보정 평균, 개인 보정 공분산 또는 None=점추정 확률)
                fits = {"sep_common": (c_sep, z, None), "hier_common": (c_hier, z, np.eye(12) * tau_h**2)}
                if n == 0:
                    fits.update({"map_fixed": (c_sep, z, None), "mle": (c_sep, z, None),
                                 "sep_bayes": (c_sep, z, np.eye(12) * tau_s**2),
                                 "hier_map": (c_hier, z, None), "hier_bayes": (c_hier, z, np.eye(12) * tau_h**2)})
                else:
                    De = pf.diff(EYE, l, r)
                    off_s, off_h = c_sep[l] - c_sep[r], c_hier[l] - c_hier[r]
                    fits["map_fixed"] = (c_sep, pf.logit_map(De, yn, LAM_FIXED, offset=off_s)[0], None)
                    fits["mle"] = (c_sep, pf.logit_map(De, yn, LAM_MLE, offset=off_s)[0], None)
                    m, H = pf.logit_map(De, yn, 1 / tau_s**2, offset=off_s)
                    fits["sep_bayes"] = (c_sep, m, np.linalg.inv(H))
                    m, H = pf.logit_map(De, yn, 1 / tau_h**2, offset=off_h)
                    fits["hier_map"] = (c_hier, m, None)
                    fits["hier_bayes"] = (c_hier, m, np.linalg.inv(H))
                for name, (c, m, S) in fits.items():
                    p = np.clip(predict(c, m, S, lt, rt), 1e-6, 1 - 1e-6)
                    rows.append({"face": fid, "n": n, "model": name,
                                 **pf.ranking_metrics(c + m, u, lt, rt, yt),
                                 "brier": pf.brier(p, yt), "ece": pf.ece(p, yt),
                                 "logloss": float(-np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p))),
                                 "abs_true": float(np.mean(np.abs(p - p_true))),
                                 "p": p, "y": yt})
    return rows, {"tau_sep": float(np.mean(taus["sep"])), "tau_hier": float(np.mean(taus["hier"]))}


def pooled_ece(g: pd.DataFrame) -> float:
    """반복 한 번 안에서 고객 30명의 검증 쌍(480개)을 모아 계산한 ECE."""
    return pf.ece(np.concatenate(g.p.to_list()), np.concatenate(g.y.to_list()))


def simulate(reps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = [f.face_id for f in load_faces()]
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, N_FOLD, seed)
    out, taus = [], []
    for pi in SCEN:
        w = pf.World(personal=pi)
        for r in range(reps):
            rows, tau = one_rep(faces, w, np.random.default_rng([seed, int(pi * 100), r]), folds)
            df = pd.DataFrame(rows)
            ece = df.groupby(["n", "model"]).apply(pooled_ece, include_groups=False).rename("ece_pooled")
            agg = df.drop(columns=["p", "y", "face"]).groupby(["n", "model"]).mean().join(ece).reset_index()
            agg["scenario"], agg["rep"] = pi, r
            out.append(agg)
            taus.append({"scenario": pi, "rep": r, **tau})
    return pd.concat(out, ignore_index=True), pd.DataFrame(taus)


def mcmc_check(seed: int) -> dict:
    """π = 0.5, 반복 1회: 고객 30명 × 첫 12쌍으로 PyMC NUTS vs 라플라스 경험적 베이즈.
    공통 점수는 고객이 속하지 않은 겹의 결합 모형으로 계산해 두 방법에 똑같이 오프셋으로 준다."""
    import pymc as pm

    ids = [f.face_id for f in load_faces()]
    faces = pf.Faces.load(ids)
    folds = pafd.face_folds(ids, N_FOLD, seed)
    w = pf.World(personal=0.5)
    d = pf.draw(faces, w, np.random.default_rng([seed, 50, 999]))
    data = pf.client_data(faces, d)
    F = {f: np.column_stack([faces.X.loc[faces.cids[f]].to_numpy(), pf.components(d, f, NOP)])
         for f in faces.face_ids}
    common = {}
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        w_com = hier_fit(tr, F, data)[1]  # 결합 모형의 공통 가중치를 오프셋으로 고정
        for f in (f for f in faces.face_ids if folds[f] == k):
            common[f] = F[f] @ w_com
    cl, L, R, Y, OFF, blocks = [], [], [], [], [], []
    for ci, f in enumerate(faces.face_ids):
        li, ri, yy, sp = data[f]
        idx = np.flatnonzero(sp == "train")[:12]
        c = common[f]
        cl += [ci] * len(idx)
        L += list(li[idx])
        R += list(ri[idx])
        Y += list(yy[idx])
        OFF += list(c[li[idx]] - c[ri[idx]])
        blocks.append((pf.diff(EYE, li[idx], ri[idx]), yy[idx], c[li[idx]] - c[ri[idx]]))
    cl, L, R, Y, OFF = map(np.asarray, (cl, L, R, Y, OFF))
    tau_eb = eb_tau(blocks)
    t0 = time.time()
    with pm.Model():
        tau = pm.HalfNormal("tau", 2.0)
        z = pm.Normal("z", 0, 1, shape=(len(ids), 12))  # 비중심 모수화
        b = pm.Deterministic("b", z * tau)
        pm.Bernoulli("y", logit_p=OFF + b[cl, L] - b[cl, R], observed=Y)
        tr = pm.sample(1000, tune=1000, chains=4, random_seed=seed, progressbar=False, compute_convergence_checks=True)
    sec = time.time() - t0
    post_tau = tr.posterior["tau"].to_numpy().ravel()
    bs = tr.posterior["b"].to_numpy().reshape(-1, len(ids), 12)
    diffs = []
    for ci, f in enumerate(faces.face_ids):
        li, ri, yy, sp = data[f]
        te = sp == "test"
        lt, rt = li[te], ri[te]
        c = common[f]
        p_mc = sig(c[lt] - c[rt] + bs[:, ci, lt] - bs[:, ci, rt]).mean(0)
        De, yn, off = blocks[ci]
        m, H = pf.logit_map(De, yn, 1 / tau_eb**2, offset=off)
        p_la = predict(c, m, np.linalg.inv(H), lt, rt)
        diffs.append(np.abs(p_mc - p_la))
    import arviz as az

    rhat = float(az.rhat(tr, var_names=["tau"])["tau"])
    return {"tau_eb": tau_eb, "tau_mcmc_mean": float(post_tau.mean()),
            "tau_mcmc_lo": float(np.quantile(post_tau, 0.025)), "tau_mcmc_hi": float(np.quantile(post_tau, 0.975)),
            "p_absdiff_mean": float(np.concatenate(diffs).mean()), "p_absdiff_max": float(np.concatenate(diffs).max()),
            "rhat_tau": rhat, "divergences": int(tr.sample_stats["diverging"].to_numpy().sum()),
            "seconds": round(sec, 1), "n_obs": len(Y), "pymc": pm.__version__}


METRICS = ("acc", "true_acc", "ndcg3", "top3", "brier", "ece", "ece_pooled", "logloss", "abs_true")


def summarize(reps: pd.DataFrame, taus: pd.DataFrame):
    rows = []
    for (sc, n, m), g in reps.groupby(["scenario", "n", "model"]):
        row = {"scenario": sc, "n": n, "model": m}
        for k in METRICS:
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = pf.ci(g[k])
        rows.append(row)
    pairs = [("hier_bayes", "mle"), ("hier_bayes", "map_fixed"), ("hier_bayes", "hier_map"),
             ("hier_bayes", "sep_bayes"), ("hier_bayes", "sep_common"), ("sep_bayes", "map_fixed")]
    drows = []
    for (sc, n), g in reps.groupby(["scenario", "n"]):
        for metric in ("brier", "ece_pooled", "logloss", "abs_true", "true_acc", "acc"):
            p = g.pivot(index="rep", columns="model", values=metric)
            for a, b in pairs:
                m, lo, hi = pf.ci(p[a] - p[b])
                drows.append({"scenario": sc, "n": n, "metric": metric, "diff": f"{a} - {b}",
                              "mean": m, "lo": lo, "hi": hi})
    trows = [{"scenario": sc, "kind": k, **dict(zip(("mean", "lo", "hi"), pf.ci(g[k]), strict=True))}
             for sc, g in taus.groupby("scenario") for k in ("tau_sep", "tau_hier")]
    return pd.DataFrame(rows), pd.DataFrame(drows), pd.DataFrame(trows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--skip-mcmc", action="store_true")
    args = ap.parse_args()
    run_dir = start_run("06_3_bayesian", models={},
                        data={"faces": "synthetic_v1 30명 (후보 설계 05-1, 얼굴 기하 03-1)", "clients": 30},
                        params={"world": pf.World().__dict__, "scenarios": SCEN, "ns": NS, "reps": args.reps,
                                "tau_grid": [0.1, 5.0, len(TAUS)], "lam_fixed": LAM_FIXED, "lam_mle": LAM_MLE,
                                "folds": N_FOLD, "seed": args.seed, "hypotheses": HYP})
    t0 = time.time()
    reps, taus = simulate(args.reps, args.seed)
    reps.to_csv(run_dir / "reps.csv", index=False, encoding="utf-8-sig")
    taus.to_csv(run_dir / "taus.csv", index=False, encoding="utf-8-sig")
    summ, diffs, tsum = summarize(reps, taus)
    for name, df in (("summary", summ), ("diffs", diffs), ("tau_summary", tsum)):
        df.to_csv(run_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    minutes = (time.time() - t0) / 60
    mc = None if args.skip_mcmc else mcmc_check(args.seed)
    dd = diffs.set_index(["scenario", "n", "metric", "diff"])
    ts = tsum[tsum.kind == "tau_hier"].set_index("scenario")
    verdict = {
        "H3-1": all(dd.loc[(s, n, "brier", "hier_bayes - mle")].hi < 0 for s in SCEN for n in (4, 12)),
        "H3-2": None if mc is None else (mc["tau_mcmc_lo"] <= mc["tau_eb"] <= mc["tau_mcmc_hi"]
                                         and mc["p_absdiff_mean"] < 0.02),
        "H3-3": bool(ts.loc[0.25].hi < ts.loc[0.5].lo and ts.loc[0.5].hi < ts.loc[0.75].lo),
        "H3-4": all(dd.loc[(s, 12, "true_acc", "hier_bayes - map_fixed")]["mean"] >= -0.005 for s in SCEN),
        "H3-5": all(dd.loc[(s, 12, "abs_true", "hier_bayes - map_fixed")].hi < 0 for s in SCEN),
    }
    verdict = {k: (None if v is None else bool(v)) for k, v in verdict.items()}
    finish_run(run_dir, {"minutes_sim": round(minutes, 2), "mcmc": mc, "tau": tsum.round(4).to_dict(orient="records"),
                         "summary": summ.round(4).to_dict(orient="records"),
                         "diffs": diffs.round(4).to_dict(orient="records"), "verdict": verdict})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = ["scenario", "n", "model", "acc", "true_acc", "brier", "ece_pooled", "logloss", "abs_true"]
    print(summ[cols].round(3).to_string(index=False))
    print(diffs[diffs.metric.isin(["brier", "abs_true", "true_acc"])].round(4).to_string(index=False))
    print(tsum.round(3).to_string(index=False))
    print("MCMC:", json.dumps(mc, ensure_ascii=False))
    for h, v in verdict.items():
        print(h, "보류" if v is None else "지지" if v else "기각", "—", HYP[h])
    print(f"\n{minutes:.1f}분, 결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
