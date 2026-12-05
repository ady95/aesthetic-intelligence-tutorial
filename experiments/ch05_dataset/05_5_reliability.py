"""05-5 평가 데이터의 통계적 신뢰성 분석: 분석 절차를 만들고, 참값을 아는 가상 데이터로 검증한다.

    uv sync --extra stats --extra features
    uv run python experiments/ch05_dataset/05_5_reliability.py

사람 데이터는 아직 없다. 이 실험은 사람 데이터가 들어왔을 때 쓸 신뢰도 지표와 신뢰구간 방법이
PAFD 배정(전문가 5명 전수 + 재평가 3블록, 일반 30명 순환 배정 + 재평가 1블록)에서 참값을 되찾는지 확인한다.
- 가상 시나리오: ICC 참값 0.2/0.4/0.6 (05-1과 같은 분산 구성) × 전문가·일반인 판단의 얼굴 안 상관 ρ 1.0/0.5
  평가는 잠재 점수를 1~7로 반올림한 정수. 디자인 12종의 효과는 이 연구의 고정 대상이므로 조건마다 한 번 뽑아 고정
- 참값: 같은 생성 모형으로 얼굴 3,000명을 만들어 추정량을 적용한 값 (반올림 손실을 포함한 '모집단 값')
- 드라이런: 05-3(전문가 봇)·05-4(일반 봇·가상 고객) 내보내기 표에 같은 절차를 적용

가설 (실행 전에 고정)
- H5-1 정확성: 6조건 모두 일반 ICC(1), 전문가 ICC(A,1), 일반 α(구간), 얼굴 안 ICC(C,1)(두 역할)의
  반복 평균이 참값 ±0.02 안
- H5-2 일반 ICC(1)의 구간: 얼굴 단위 부트스트랩 95% 구간 포함률이 6조건 모두 0.92~0.98.
  후보 단위(얼굴 무시) 부트스트랩의 포함률은 모든 조건에서 얼굴 단위보다 낮다
- H5-3 전문가 ICC(A,1)의 구간: 얼굴 × 평가자 이중 부트스트랩 포함률이 6조건 모두 ≥ 0.92 (얼굴 단위만은 보고)
- H5-4 역할 비교: 희석 보정 상관의 반복 평균이 참값 ±0.05 안 (6조건), ρ = 0.5에서 95% 구간이 1을 제외하는
  비율(검정력) ≥ 0.8 (ICC 3조건 모두)
- H5-5 재평가: 재평가 ICC(A,1)의 반복 평균이 참값 ±0.03 안 (일반·전문가, 6조건)

사후 분석 (첫 실행에서 H5-2·H5-3가 기각된 뒤 추가, 판정에 쓰지 않음): 같은 부트스트랩 반복의 99% 백분위 구간이
95% 포함률에 가까운지 본다. 난수 소비 순서는 바꾸지 않아 사전 분석 결과는 첫 실행과 같다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from aesthetic_intel import pafd
from aesthetic_intel import rater_reliability as rr
from aesthetic_intel.records import RESULTS_DIR, finish_run, start_run
from aesthetic_intel.reliability import SEED

N_FACE, N_SLOT, N_EXP, N_GEN = 30, 12, 5, 30
EXP_RETEST, GEN_RETEST = 3, 1
ICC_SCEN = {"low": 0.2, "mid": 0.4, "high": 0.6}
RHOS = (1.0, 0.5)
SPLIT = {"face": 0.5, "design": 0.2, "inter": 0.3}
RATER_VAR, NOISE_VAR, PERSIST = 0.1, 1.0, 0.5  # 05-1·05-4와 같다
N_REP, N_BOOT, N_POP_FACES = 200, 400, 3000


# ---------------------------------------------------------------- 생성 모형
class World:
    """한 조건(ICC, ρ)의 고정 부분: 디자인 효과. 얼굴·평가자·잡음은 draw()마다 새로 뽑는다."""

    def __init__(self, icc: float, rho: float, seed: int):
        self.icc, self.rho = icc, rho
        self.c = icc / (1 - icc) * (RATER_VAR + NOISE_VAR)
        rng = np.random.default_rng(seed)
        sd = np.sqrt(self.c * SPLIT["design"])
        de = rng.normal(0, sd, N_SLOT)
        self.design = {"expert": de, "general": rho * de + np.sqrt(1 - rho**2) * rng.normal(0, sd, N_SLOT)}

    def truths(self, n_faces: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        face = rng.normal(0, np.sqrt(self.c * SPLIT["face"]), (n_faces, 1))
        ie = rng.normal(0, np.sqrt(self.c * SPLIT["inter"]), (n_faces, N_SLOT))
        ig = self.rho * ie + np.sqrt(1 - self.rho**2) * rng.normal(0, np.sqrt(self.c * SPLIT["inter"]),
                                                                    (n_faces, N_SLOT))
        return {"expert": face + self.design["expert"] + ie, "general": face + self.design["general"] + ig}


def rate(t: np.ndarray, sev: np.ndarray, persist: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """t: 대상 잠재값, sev: 평가자 엄격도, persist: 평가자 고유 취향 (브로드캐스트) → 1~7 정수."""
    mom = rng.normal(0, np.sqrt(NOISE_VAR * (1 - PERSIST)), np.broadcast(t, sev, persist).shape)
    return np.clip(np.round(4 + t + sev + persist + mom), 1, 7)


def draw_study(w: World, rng: np.random.Generator) -> dict:
    """PAFD A단계 배정 한 번. 반환: 역할별 얼굴 블록 (F, 12, 5), 평가자 번호, 재평가 쌍."""
    t = w.truths(N_FACE, rng)
    pers = lambda shape: rng.normal(0, np.sqrt(NOISE_VAR * PERSIST), shape)
    # 전문가: 5명이 모든 얼굴
    sev_e = rng.normal(0, np.sqrt(RATER_VAR), N_EXP)
    pe = pers((N_FACE, N_SLOT, N_EXP))
    exp = rate(t["expert"][..., None], sev_e, pe, rng)
    # 일반: 순환 배정 (평가자 r은 얼굴 (r + d) mod 30, d ∈ OFFSETS)
    sev_g = rng.normal(0, np.sqrt(RATER_VAR), N_GEN)
    gid = np.array([[(f - d) % N_GEN for d in pafd.OFFSETS] for f in range(N_FACE)])  # 얼굴 f의 평가자들
    pg = pers((N_FACE, N_SLOT, len(pafd.OFFSETS)))
    gen = rate(t["general"][..., None], sev_g[gid][:, None, :], pg, rng)
    # 재평가: 같은 평가자·같은 후보, 고유 취향은 그대로, 순간 잡음만 새로
    re_e = []
    for j in range(N_EXP):
        for f in rng.choice(N_FACE, EXP_RETEST, replace=False):
            again = rate(t["expert"][f], sev_e[j], pe[f, :, j], rng)
            re_e.append(np.column_stack([exp[f, :, j], again]))
    re_g = []
    for r in range(N_GEN):
        f, slot = next((f, list(gid[f]).index(r)) for f in rng.permutation(N_FACE) if r in gid[f])
        again = rate(t["general"][f], sev_g[r], pg[f, :, slot], rng)
        re_g.append(np.column_stack([gen[f, :, slot], again]))
    return {"exp": exp, "gen": gen, "gid": gid, "re_exp": np.stack(re_e), "re_gen": np.stack(re_g)}


def population(w: World, seed: int) -> dict:
    """참값: 같은 모형에서 얼굴 3,000명(평가자는 얼굴마다 새로 5명)에 추정량을 적용한 값."""
    rng = np.random.default_rng(seed)
    t = w.truths(N_POP_FACES, rng)
    out = {}
    for role in ("expert", "general"):
        sev = rng.normal(0, np.sqrt(RATER_VAR), (N_POP_FACES, 1, 5))
        pers = rng.normal(0, np.sqrt(NOISE_VAR * PERSIST), (N_POP_FACES, N_SLOT, 5))
        y = rate(t[role][..., None], sev, pers, rng)
        again = rate(t[role][..., None], sev, pers, rng)
        flat = y.reshape(-1, 5)
        out[role] = {"icc": rr.icc1(flat), "alpha": rr.kripp_alpha(flat[:20000], "interval"),
                     "within_c1": rr.within_face_consistency(list(y))[0],
                     "retest": float(np.corrcoef(y.ravel(), again.ravel())[0, 1])}
    # 역할 비교 참값: 후보마다 기대 점수 E[y | 후보, 역할]을 정규분포로 정확히 계산해 얼굴 안 상관을 구한다
    # (평가자 엄격도·고유 취향·순간 잡음의 합은 분산 RATER_VAR + NOISE_VAR인 정규분포)
    sd = np.sqrt(RATER_VAR + NOISE_VAR)
    m = {}
    for role in ("expert", "general"):
        mu = 4 + t[role]
        cdf = lambda x: norm.cdf((x - mu) / sd)  # noqa: B023
        ev = 1 * cdf(1.5) + 7 * (1 - cdf(6.5)) + sum(v * (cdf(v + 0.5) - cdf(v - 0.5)) for v in range(2, 7))
        m[role] = (ev - ev.mean(axis=1, keepdims=True)).ravel()
    out["r_true"] = float(np.corrcoef(m["expert"], m["general"])[0, 1])
    return out


# ---------------------------------------------------------------- 충분통계량 부트스트랩
def unit_stats(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """단위(얼굴 또는 후보)마다 (행 수, 열 합, 그람 행렬). blocks: (U, rows, k)."""
    n = np.full(len(blocks), blocks.shape[1], float)
    return n, blocks.sum(axis=1), np.einsum("uij,uil->ujl", blocks, blocks)


def icc_from_stats(n, colsum, gram) -> tuple[np.ndarray, np.ndarray]:
    """가중 합친 충분통계량에서 ICC(1), ICC(A,1). 앞 차원은 부트스트랩 반복."""
    k = colsum.shape[-1]
    big_n = n * k
    tot = colsum.sum(-1)
    g2 = tot**2 / big_n
    sst = np.einsum("...jj->...", gram) - g2
    ssr = gram.sum((-1, -2)) / k - g2
    ssc = (colsum**2).sum(-1) / n - g2
    sse = sst - ssr - ssc
    msb, msw = ssr / (n - 1), (sst - ssr) / (n * (k - 1))
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc1 = (msb - msw) / (msb + (k - 1) * msw)
    icca = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    return icc1, icca


def boot_icc(blocks: np.ndarray, rng: np.random.Generator, n_boot: int, raters: bool = False):
    """blocks: (U, rows, k). 단위를 복원 추출 (raters=True면 열도 복원 추출). ICC(1), ICC(A,1) 반복값."""
    n, cs, gm = unit_stats(blocks)
    u, k = len(blocks), blocks.shape[2]
    wts = rng.multinomial(u, np.full(u, 1 / u), n_boot).astype(float)
    nn = wts @ n
    cs_b = wts @ cs
    gm_b = np.einsum("bu,ujl->bjl", wts, gm)
    if raters:
        idx = rng.integers(0, k, (n_boot, k))
        cs_b = np.take_along_axis(cs_b, idx, 1)
        gm_b = gm_b[np.arange(n_boot)[:, None, None], idx[:, :, None], idx[:, None, :]]
    return icc_from_stats(nn, cs_b, gm_b)


def boot_role(exp: np.ndarray, gen: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """희석 보정 상관의 얼굴 단위 부트스트랩 (얼굴마다 제곱합·곱합이 더해지는 성질을 쓴다)."""
    def per_face(b):
        k = b.shape[2]
        rm = b.mean(axis=2)
        g = b.mean(axis=(1, 2))
        ssc = k * ((rm - g[:, None]) ** 2).sum(1)
        sse = ((b - rm[..., None] - b.mean(axis=1, keepdims=True) + g[:, None, None]) ** 2).sum((1, 2))
        return ssc, sse, rm - rm.mean(axis=1, keepdims=True)

    sce, see, ce = per_face(exp)
    scg, seg, cg = per_face(gen)
    xy, xx, yy = (ce * cg).sum(1), (ce**2).sum(1), (cg**2).sum(1)
    wts = rng.multinomial(N_FACE, np.full(N_FACE, 1 / N_FACE), n_boot).astype(float)
    nf = wts.sum(1)
    dfc, dfe_e, dfe_g = nf * (N_SLOT - 1), nf * (N_SLOT - 1) * (exp.shape[2] - 1), nf * (N_SLOT - 1) * (
        gen.shape[2] - 1)
    rel_e = 1 - (wts @ see / dfe_e) / (wts @ sce / dfc)
    rel_g = 1 - (wts @ seg / dfe_g) / (wts @ scg / dfc)
    r = (wts @ xy) / np.sqrt((wts @ xx) * (wts @ yy))
    with np.errstate(invalid="ignore"):
        return r / np.sqrt(rel_e * rel_g)


def ci(v: np.ndarray, level: float = 95) -> tuple[float, float]:
    a = (100 - level) / 2
    lo, hi = np.nanpercentile(v, [a, 100 - a])
    return float(lo), float(hi)


# ---------------------------------------------------------------- 한 번의 연구 분석
def analyze_sim(s: dict, rng: np.random.Generator) -> dict:
    exp, gen = s["exp"], s["gen"]
    e2, g2 = exp.reshape(-1, N_EXP), gen.reshape(-1, gen.shape[2])
    # 일반 평가는 평가자 30명 × 후보 360 희소 행렬로 α를 계산한다
    sparse = np.full((N_FACE * N_SLOT, N_GEN), np.nan)
    for f in range(N_FACE):
        for j, r in enumerate(s["gid"][f]):
            sparse[f * N_SLOT:(f + 1) * N_SLOT, r] = gen[f, :, j]
    role = rr.role_agreement({f: exp[f] for f in range(N_FACE)}, {f: gen[f] for f in range(N_FACE)})
    out = {"gen_icc": rr.icc1(g2), "exp_icc": rr.icc_a1(e2),
           "gen_alpha": rr.kripp_alpha(sparse, "interval"), "gen_alpha_ord": rr.kripp_alpha(sparse, "ordinal"),
           "exp_alpha": rr.kripp_alpha(e2, "interval"),
           "gen_within": rr.within_face_consistency(list(gen))[0],
           "exp_within": rr.within_face_consistency(list(exp))[0],
           "gen_w": float(np.mean([rr.kendall_w(b) for b in gen])),
           "exp_w": float(np.mean([rr.kendall_w(b) for b in exp])),
           "r_obs": role["r_obs"], "r_true": role["r_true"], "rel_e": role["rel_x"], "rel_g": role["rel_y"],
           "gen_retest": rr.icc_a1(s["re_gen"].reshape(-1, 2)), "exp_retest": rr.icc_a1(s["re_exp"].reshape(-1, 2))}
    g_face, _ = boot_icc(gen, rng, N_BOOT)
    g_cand, _ = boot_icc(gen.reshape(-1, 1, gen.shape[2]), rng, N_BOOT)
    _, e_face = boot_icc(exp, rng, N_BOOT)
    _, e_two = boot_icc(exp, rng, N_BOOT, raters=True)
    _, rg = boot_icc(s["re_gen"], rng, N_BOOT)
    _, re = boot_icc(s["re_exp"], rng, N_BOOT)
    rb = boot_role(exp, gen, rng, N_BOOT)
    out.update({"ci_gen_face": ci(g_face), "ci_gen_cand": ci(g_cand), "ci_exp_face": ci(e_face),
                "ci_exp_two": ci(e_two), "ci_r_true": ci(rb), "ci_gen_retest": ci(rg), "ci_exp_retest": ci(re)})
    # 사후 분석: 같은 반복의 99% 구간
    out.update({"ci99_gen_face": ci(g_face, 99), "ci99_exp_face": ci(e_face, 99), "ci99_r_true": ci(rb, 99),
                "ci99_gen_retest": ci(rg, 99), "ci99_exp_retest": ci(re, 99)})
    return out


def simulate(n_rep: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    reps, pops = [], []
    for i, (scen, icc) in enumerate(ICC_SCEN.items()):
        for j, rho in enumerate(RHOS):
            w = World(icc, rho, seed + 10 * i + j)
            pop = population(w, seed + 1000 + 10 * i + j)
            pops.append({"scenario": scen, "icc": icc, "rho": rho,
                         **{f"{r}_{k}": v for r in ("expert", "general") for k, v in pop[r].items()},
                         "r_true": pop["r_true"]})
            rng = np.random.default_rng(seed + 100 * (i + 1) + j)
            for rep in range(n_rep):
                reps.append({"scenario": scen, "icc": icc, "rho": rho, "rep": rep,
                             **analyze_sim(draw_study(w, rng), rng)})
            print(f"  {scen} ρ={rho} 완료", flush=True)
    return pd.DataFrame(reps), pd.DataFrame(pops)


def summarize(reps: pd.DataFrame, pops: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = {"gen_icc": "general_icc", "exp_icc": "expert_icc", "gen_alpha": "general_alpha",
             "gen_within": "general_within_c1", "exp_within": "expert_within_c1", "r_true": "r_true",
             "gen_retest": "general_retest", "exp_retest": "expert_retest"}
    cis = {"gen_icc": ["ci_gen_face", "ci_gen_cand", "ci99_gen_face"],
           "exp_icc": ["ci_exp_face", "ci_exp_two", "ci99_exp_face"],
           "r_true": ["ci_r_true", "ci99_r_true"], "gen_retest": ["ci_gen_retest", "ci99_gen_retest"],
           "exp_retest": ["ci_exp_retest", "ci99_exp_retest"]}
    for (scen, rho), g in reps.groupby(["scenario", "rho"], sort=False):
        p = pops[(pops.scenario == scen) & (pops.rho == rho)].iloc[0]
        for est, tgt in pairs.items():
            truth = p[tgt]
            v = g[est].to_numpy(float)
            row = {"scenario": scen, "icc": p.icc, "rho": rho, "stat": est, "truth": truth,
                   "mean": np.nanmean(v), "bias": np.nanmean(v) - truth, "sd": np.nanstd(v),
                   "nan": int(np.isnan(v).sum())}
            for c in cis.get(est, []):
                lo = g[c].map(lambda x: x[0]).to_numpy()
                hi = g[c].map(lambda x: x[1]).to_numpy()
                row[f"cover_{c}"] = float(np.mean((lo <= truth) & (truth <= hi)))
                row[f"width_{c}"] = float(np.nanmedian(hi - lo))
                if c == "ci_r_true":
                    row["power_excl1"] = float(np.mean(hi < 1))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 드라이런 (05-3·05-4 봇 데이터)
def blocks_by_face(r: pd.DataFrame) -> dict[str, np.ndarray]:
    """같은 얼굴을 본 평가자들의 12 × k 행렬 (본 평가). 후보 순서는 후보 ID 순."""
    out = {}
    for f, g in r.groupby("face_id"):
        w = g.pivot_table(index="candidate_id", columns="rater_id", values="fit")
        out[f] = w.sort_index().to_numpy(float)
    return out


def face_boot(blocks: dict[str, np.ndarray], stat, rng: np.random.Generator, n_boot: int = N_BOOT):
    keys = list(blocks)
    vals = []
    for _ in range(n_boot):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        vals.append(stat({f"{k}#{i}": blocks[k] for i, k in enumerate(pick)}))
    return ci(np.array(vals))


def dry_run(d53: Path, d54: Path, threshold: float) -> dict:
    """05-3 전문가 봇 + 05-4 일반 봇·가상 고객에 같은 절차를 적용한다 (같은 후보 계획·같은 이미지)."""
    rng = np.random.default_rng(SEED)
    r53 = pd.read_csv(d53 / "ratings.csv")
    r54 = pd.read_csv(d54 / "ratings.csv")
    c54 = pd.read_csv(d54 / "choices.csv")
    roles = pd.read_csv(d54 / "raters.csv").set_index("rater_id").role
    for r in (r53, r54):
        r["face_id"] = r.candidate_id.str.split("_").str[0]
    exp1 = r53[r53.session == 1]
    gen = r54[r54.rater_id.map(roles) == "general"]
    gen1 = gen[gen.session == 1]
    cli = r54[r54.rater_id.map(roles) == "client"]
    bw = c54[(c54.kind == "best_worst") & (c54.session == 1) & c54.rater_id.map(roles).eq("general")].copy()
    bw["best"], bw["worst"] = bw.best.map(json.loads), bw.worst.map(json.loads)
    sc = rr.screen(gen1[["rater_id", "assignment_id", "candidate_id", "fit"]], bw, threshold)
    flagged = sorted(sc[sc.flag].rater_id)
    eb = blocks_by_face(exp1)
    out = {"flagged": flagged}
    for label, g in (("all", gen1), ("screened", gen1[~gen1.rater_id.isin(flagged)])):
        gb = blocks_by_face(g)
        long = g[["candidate_id", "fit"]]
        out[label] = {
            "general_icc1": rr.icc1_long(long),
            "general_icc1_ci": face_boot(gb, lambda b: rr.icc1_long(pd.DataFrame(
                [(f"{k}_{i}", v) for k, m in b.items() for i, row in enumerate(m) for v in row[~np.isnan(row)]],
                columns=["candidate_id", "fit"])), rng, 200),
            "general_within_c1": rr.within_face_consistency([m for m in gb.values() if not np.isnan(m).any()])[0],
            "general_w": float(np.mean([rr.kendall_w(m) for m in gb.values()])),
            "role": rr.role_agreement(eb, {k: m for k, m in gb.items() if not np.isnan(m).any()}),
        }
    e2 = np.concatenate(list(eb.values()))
    out["expert_icc_a1"] = rr.icc_a1(e2)
    out["expert_icc_a1_ci"] = face_boot(eb, lambda b: rr.icc_a1(np.concatenate(list(b.values()))), rng, 400)
    out["expert_alpha"] = rr.kripp_alpha(e2, "interval")
    out["expert_within_c1"] = rr.within_face_consistency(list(eb.values()))[0]
    out["expert_w"] = float(np.mean([rr.kendall_w(m) for m in eb.values()]))

    def retest(r: pd.DataFrame) -> dict:
        w = r.pivot_table(index=["rater_id", "candidate_id"], columns="session", values="fit").dropna()
        return {"pairs": len(w), "icc_a1": rr.icc_a1(w[[1, 2]].to_numpy(float))}

    out["expert_retest"] = retest(r53)
    out["general_retest"] = retest(gen[~gen.rater_id.isin(flagged)])
    # 고객 본인과 일반 평가자 평균의 얼굴 안 순위 일치 (RQ4 분석 형태)
    gmean = gen1[~gen1.rater_id.isin(flagged)].groupby("candidate_id").fit.mean()
    rho = []
    for rid, g in cli.groupby("rater_id"):
        x = g.set_index("candidate_id").fit
        rho.append(spearmanr(x, gmean.reindex(x.index)).statistic)
    rho = np.array(rho)
    boots = [np.nanmean(rho[rng.integers(0, len(rho), len(rho))]) for _ in range(2000)]
    out["client_vs_general"] = {"clients": len(rho), "spearman_mean": float(np.nanmean(rho)),
                                "ci": ci(np.array(boots)), "min": float(np.nanmin(rho)),
                                "max": float(np.nanmax(rho))}
    return out


HYP = {"H5-1": "6조건 모두 일반 ICC(1)·전문가 ICC(A,1)·일반 α·얼굴 안 ICC(C,1) 평균이 참값 ±0.02",
       "H5-2": "일반 ICC(1) 얼굴 단위 부트스트랩 포함률 0.92~0.98, 후보 단위는 모든 조건에서 그보다 낮음",
       "H5-3": "전문가 ICC(A,1) 얼굴×평가자 부트스트랩 포함률 ≥ 0.92 (6조건)",
       "H5-4": "희석 보정 상관 평균이 참값 ±0.05 (6조건), ρ = 0.5에서 1 제외 비율 ≥ 0.8 (3조건)",
       "H5-5": "재평가 ICC(A,1) 평균이 참값 ±0.03 (일반·전문가, 6조건)"}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--seed", type=int, default=SEED, help="사후 확인용: 다른 시드로 같은 시뮬레이션")
    ap.add_argument("--run53", type=Path, default=None)
    ap.add_argument("--run54", type=Path, default=None)
    args = ap.parse_args()
    d53 = args.run53 or max(RESULTS_DIR.glob("*_05_3_rating_system_*"))
    d54 = args.run54 or max(RESULTS_DIR.glob("*_05_4_collection_*"))
    run_dir = start_run("05_5_reliability", models={},
                        data={"run53": d53.name, "run54": d54.name},
                        params={"icc": ICC_SCEN, "rho": RHOS, "reps": args.reps, "boot": N_BOOT,
                                "pop_faces": N_POP_FACES, "sim_seed": args.seed, "rater_var": RATER_VAR, "noise_var": NOISE_VAR,
                                "persist": PERSIST, "split": SPLIT, "hypotheses": HYP, "seed": SEED})
    t0 = time.time()
    reps, pops = simulate(args.reps, args.seed)
    reps.to_json(run_dir / "sim_reps.jsonl", orient="records", lines=True)
    pops.to_csv(run_dir / "population.csv", index=False, encoding="utf-8-sig")
    summ = summarize(reps, pops)
    summ.to_csv(run_dir / "sim_summary.csv", index=False, encoding="utf-8-sig")
    minutes = (time.time() - t0) / 60
    threshold = rr.null_threshold(5, SEED)
    dry = dry_run(d53, d54, threshold)

    s = summ.set_index(["scenario", "rho", "stat"])
    keys = [(sc, rho) for sc in ICC_SCEN for rho in RHOS]
    verdict = {
        "H5-1": all(abs(s.loc[(a, b, st)].bias) <= 0.02 for a, b in keys
                    for st in ("gen_icc", "exp_icc", "gen_alpha", "gen_within", "exp_within")),
        "H5-2": all(0.92 <= s.loc[(a, b, "gen_icc")].cover_ci_gen_face <= 0.98
                    and s.loc[(a, b, "gen_icc")].cover_ci_gen_cand < s.loc[(a, b, "gen_icc")].cover_ci_gen_face
                    for a, b in keys),
        "H5-3": all(s.loc[(a, b, "exp_icc")].cover_ci_exp_two >= 0.92 for a, b in keys),
        "H5-4": all(abs(s.loc[(a, b, "r_true")].bias) <= 0.05 for a, b in keys)
        and all(s.loc[(a, 0.5, "r_true")].power_excl1 >= 0.8 for a in ICC_SCEN),
        "H5-5": all(abs(s.loc[(a, b, st)].bias) <= 0.03 for a, b in keys for st in ("gen_retest", "exp_retest")),
    }
    verdict = {k: bool(v) for k, v in verdict.items()}
    finish_run(run_dir, {"minutes_sim": round(minutes, 2), "population": pops.round(4).to_dict(orient="records"),
                         "summary": summ.round(4).to_dict(orient="records"), "dry_run": dry, "threshold": threshold,
                         "verdict": verdict})
    pd.set_option("display.width", 250)
    print(pops.round(3).to_string(index=False))
    print(summ.round(3).to_string(index=False))
    print("드라이런:", json.dumps(dry, ensure_ascii=False, default=float, indent=1))
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n시뮬레이션 {minutes:.1f}분, 결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
