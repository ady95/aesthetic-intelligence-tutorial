"""03-3 미적 의미 공간 설계: 측정층 선택 → 구조층(주성분) → 안정성 점검.

    uv run python experiments/ch03_features/03_3_semantic_space.py [--source <03-2 결과 폴더>]

입력: 03-2 실행 결과의 features_variants.csv (원본·좌우 반전·50% 축소). 기본값은 가장 최근 실행.

1. 측정층 선택
   R1 신뢰성: 좌우 반전·50% 축소 ICC(A,1)의 95% CI 하한이 모두 0.75 이상 (Koo & Li 2016 "좋음")
   R2 중복: |Spearman ρ| ≥ 0.85인 쌍은 CI 하한이 더 높은 쪽만 남김
2. 구조층: 표준화 → 주성분 분석, 축 수는 병렬 분석(Horn 1965), varimax 회전
3. 안정성: 부트스트랩마다 같은 절차를 반복해 기준 성분과의 Tucker 합동계수를 구함
4. 전형성: 회전 성분 점수 공간에서 표본 중심까지의 거리 ("개성 있다" 축의 후보), 재측정 ICC

결과 (results/<날짜>_03_3_semantic_space_<시각>/): selection.csv, loadings.csv, stability.csv,
scores.csv, run.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, spearmanr

from aesthetic_intel.config import RESULTS_DIR
from aesthetic_intel.features.dictionary import describe
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED, agreement, bootstrap_ci
from aesthetic_intel.synthetic import load_faces

CANDIDATES = [
    # 형태
    "seg_thickness", "seg_area", "seg_length", "seg_length_eye_ratio", "seg_angle",
    "seg_arch_height", "seg_center_arch", "seg_curvature", "seg_center_curvature",
    "seg_height", "seg_taper", "seg_head_rule", "seg_tail_rule", "seg_peak_pos", "seg_peak_rel",
    # 색
    "seg_lightness", "seg_skin_contrast", "seg_skin_de", "seg_chroma", "seg_hue", "seg_fill",
    "brow_hair_de",
    # 대칭
    "seg_contour_asym",
]
# 사람 쪽 조건 변수 (스타일 공간에 넣지 않고 Fit 계산 때 따로 쓴다)
PERSON_CONTEXT = ["face_aspect", "jaw_cheek_ratio", "skin_lightness", "hair_lightness"]
ICC_FLOOR = 0.75
REDUNDANT_RHO = 0.85
N_PARALLEL = 1000
N_STAB = 1000


# ---------------------------------------------------------------- 1. 측정층 선택
def select_features(variants: pd.DataFrame) -> pd.DataFrame:
    by = {v: d.set_index("face_id") for v, d in variants.groupby("variant")}
    orig = by["original"]
    rows = []
    for col in CANDIDATES:
        describe(col)
        r = {"feature": col, "n": int(orig[col].notna().sum())}
        for test in ("flip_lr", "downscale_50"):
            other = by[test].loc[orig.index]
            a = agreement(col, test, orig[col], other[col])
            r[f"icc_{test}"] = a["icc_a1"]
            r[f"ci_low_{test}"] = a["icc_ci_low"]
        r["ci_low_min"] = min(r["ci_low_flip_lr"], r["ci_low_downscale_50"])
        r["reliable"] = r["ci_low_min"] >= ICC_FLOOR
        rows.append(r)
    sel = pd.DataFrame(rows)

    reliable = sel[sel["reliable"]].sort_values("ci_low_min", ascending=False)["feature"].tolist()
    kept, dropped_for = [], {}
    for col in reliable:  # 신뢰도 높은 순으로 보며 앞에서 남긴 특성과 겹치면 뺀다
        partner = next((k for k in kept if abs(_rho(orig[col], orig[k])) >= REDUNDANT_RHO), None)
        if partner:
            dropped_for[col] = partner
        else:
            kept.append(col)
    sel["redundant_with"] = sel["feature"].map(dropped_for)
    sel["selected"] = sel["feature"].isin(kept)
    return sel


def _rho(x: pd.Series, y: pd.Series) -> float:
    ok = x.notna() & y.notna()
    return float(spearmanr(x[ok], y[ok]).statistic)


# ---------------------------------------------------------------- 2. 구조층
def standardize(x: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    ref = x if ref is None else ref
    return (x - ref.mean(0)) / ref.std(0, ddof=1)


def pca(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """상관행렬 고유값(내림차순)과 성분 부하량(변수 × 성분)."""
    corr = np.corrcoef(z, rowvar=False)
    vals, vecs = np.linalg.eigh(corr)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    return vals, vecs * np.sqrt(np.clip(vals, 0, None))


def parallel_analysis(n: int, p: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    sims = [pca(rng.standard_normal((n, p)))[0] for _ in range(N_PARALLEL)]
    return np.percentile(sims, 95, axis=0)


def varimax(loadings: np.ndarray, iters: int = 500, tol: float = 1e-8) -> np.ndarray:
    p, k = loadings.shape
    rot = np.eye(k)
    last = 0.0
    for _ in range(iters):
        lam = loadings @ rot
        u, s, vt = np.linalg.svd(
            loadings.T @ (lam**3 - lam @ np.diag((lam**2).sum(0)) / p))
        rot = u @ vt
        if s.sum() - last < tol:
            break
        last = s.sum()
    return _orient(loadings @ rot)


def _orient(lam: np.ndarray) -> np.ndarray:
    """성분 부호를 '가장 큰 부하량이 양수'로 맞추고, 설명 분산 순으로 정렬."""
    signs = np.sign(lam[np.abs(lam).argmax(0), range(lam.shape[1])])
    lam = lam * signs
    return lam[:, np.argsort((lam**2).sum(0))[::-1]]


def congruence(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """열별 Tucker 합동계수 행렬 (a의 성분 × b의 성분)."""
    return (a.T @ b) / np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))


def fit_structure(x: np.ndarray, k: int) -> np.ndarray:
    _, load = pca(standardize(x))
    return varimax(load[:, :k])


def stability(x: np.ndarray, ref: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """부트스트랩 표본마다 성분을 다시 구해 기준 성분과 짝짓고 합동계수·부하량을 모은다."""
    rng = np.random.default_rng(SEED)
    phis, loads = [], []
    for _ in range(N_STAB):
        xb = x[rng.integers(0, len(x), len(x))]
        if np.any(xb.std(0, ddof=1) == 0):
            continue
        lb = fit_structure(xb, k)
        c = congruence(ref, lb)
        r, cidx = linear_sum_assignment(-np.abs(c))
        lb = lb[:, cidx] * np.sign(c[r, cidx])
        phis.append(np.abs(c[r, cidx]))
        loads.append(lb)
    return np.array(phis), np.array(loads)


def scores(z: np.ndarray, load: np.ndarray) -> np.ndarray:
    """주성분 점수 z @ Λ(ΛᵀΛ)⁻¹.

    처음에는 요인분석식 회귀 점수(z @ R⁻¹ @ Λ)를 썼으나, 상관행렬의 작은 고유값(0.005) 때문에
    R⁻¹이 측정 잡음을 키워 재측정 신뢰도가 떨어졌다. 주성분 분석에서는 R⁻¹ 없이 같은 점수를 얻는다.
    """
    return z @ load @ np.linalg.inv(load.T @ load)


# ---------------------------------------------------------------- 실행
def latest_source() -> Path:
    runs = sorted(RESULTS_DIR.glob("*_03_2_shape_color_*"))
    if not runs:
        raise FileNotFoundError("03-2 실행 결과가 없습니다. 03_2_shape_color.py를 먼저 실행하세요.")
    return runs[-1]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=None, help="03-2 결과 폴더")
    source = ap.parse_args().source or latest_source()
    src_run = json.loads((source / "run.json").read_text(encoding="utf-8"))
    variants = pd.read_csv(source / "features_variants.csv")
    variants = variants[variants["detected"]]

    sel = select_features(variants)
    chosen = sel.loc[sel["selected"], "feature"].tolist()

    by = {v: d.set_index("face_id") for v, d in variants.groupby("variant")}
    # 03-2 후속: 아치 정의별 두께와의 상관 (위 윤곽 기준 vs 중심선 기준)
    o = by["original"]
    arch_vs_thickness = {a: round(_rho(o[a], o["seg_thickness"]), 4)
                         for a in ("seg_arch_height", "seg_center_arch")}
    orig = by["original"][chosen].dropna()
    ids = orig.index.tolist()
    x = orig.to_numpy(float)
    n, p = x.shape

    run_dir = start_run(
        "03_3_semantic_space",
        models={"source_run": source.name, "source_git_commit": src_run["git_commit"]},
        data={"dataset": "synthetic_v1", "faces": n, "features": p},
        params={"icc_floor_ci_low": ICC_FLOOR, "redundant_rho": REDUNDANT_RHO,
                "parallel_reps": N_PARALLEL, "stability_boot": N_STAB, "seed": SEED,
                "rotation": "varimax", "scores": "regression"},
    )
    sel.to_csv(run_dir / "selection.csv", index=False, encoding="utf-8-sig")

    z = standardize(x)
    eig, _ = pca(z)
    thresh = parallel_analysis(n, p)
    k = int(np.argmax(eig <= thresh)) if np.any(eig <= thresh) else p
    k = max(k, 1)
    ref = fit_structure(x, k)
    var_share = (ref**2).sum(0) / p

    phis, boot_loads = stability(x, ref, k)
    comp = [f"C{i + 1}" for i in range(k)]
    loadings = pd.DataFrame(ref, index=chosen, columns=comp)
    lo = pd.DataFrame(np.percentile(boot_loads, 2.5, axis=0), index=chosen, columns=comp)
    hi = pd.DataFrame(np.percentile(boot_loads, 97.5, axis=0), index=chosen, columns=comp)
    long = (loadings.stack().rename("loading").to_frame()
            .join(lo.stack().rename("ci_low")).join(hi.stack().rename("ci_high")))
    long.index.names = ["feature", "component"]
    long.reset_index().to_csv(run_dir / "loadings.csv", index=False, encoding="utf-8-sig")

    stab = pd.DataFrame({
        "component": comp, "variance_share": var_share,
        "phi_median": np.median(phis, 0),
        "phi_p05": np.percentile(phis, 5, 0),
        "share_phi_ge_085": (phis >= 0.85).mean(0),
        "share_phi_ge_095": (phis >= 0.95).mean(0),
    })
    stab.to_csv(run_dir / "stability.csv", index=False, encoding="utf-8-sig")

    # 전형성: 성분 점수 공간에서 중심까지 거리. 재측정본은 원본의 평균·표준편차·부하량으로 투영
    sc = scores(z, ref)
    sc_sd = sc.std(0, ddof=1)
    typ = np.linalg.norm(sc / sc_sd, axis=1)
    out = pd.DataFrame(sc, index=ids, columns=comp)
    out["typicality_distance"] = typ
    typ_rel, score_rel = {}, []
    for test in ("flip_lr", "downscale_50"):
        xv = by[test].loc[ids, chosen].to_numpy(float)
        ok = ~np.isnan(xv).any(1)
        sv = scores(standardize(xv[ok], ref=x), ref)
        tv = np.linalg.norm(sv / sc_sd, axis=1)
        a = agreement("typicality_distance", test, typ[ok], tv)
        typ_rel[test] = {k_: round(v, 4) for k_, v in a.items() if isinstance(v, float)}
        typ_rel[test]["n"] = int(ok.sum())
        for i, c in enumerate(comp):
            score_rel.append(agreement(c, test, sc[ok, i], sv[:, i]))
    score_rel = pd.DataFrame(score_rel)
    out.to_csv(run_dir / "scores.csv", encoding="utf-8-sig")

    # 사람 쪽 조건 변수와 스타일 성분의 관계 (같은 사람의 자연 눈썹이므로 관계가 있을 수 있다)
    person = by["original"].loc[ids, PERSON_CONTEXT]
    ctx = []
    for c in comp:
        for pc in PERSON_CONTEXT:
            ok = person[pc].notna().to_numpy()
            s = out[c].to_numpy()[ok]
            q = person[pc].to_numpy(float)[ok]
            lo_, hi_ = bootstrap_ci(lambda u, v: spearmanr(u, v).statistic, s, q)
            ctx.append({"component": c, "person_feature": pc, "n": int(ok.sum()),
                        "rho": float(spearmanr(s, q).statistic), "ci_low": lo_, "ci_high": hi_})
    ctx = pd.DataFrame(ctx)
    ctx.to_csv(run_dir / "person_context.csv", index=False, encoding="utf-8-sig")

    # 생성 의도값(성별·나이)과의 관계 — 정답 라벨이 아니라 표본 구성 점검용
    intent = {f.face_id: f for f in load_faces()}
    gender = np.array([intent[i].gender for i in ids])
    age = np.array([intent[i].intended.get("age", np.nan) for i in ids], dtype=float)
    demo = []
    for i, c in enumerate(comp):
        s = sc[:, i]
        f_s, m_s = s[gender == "F"], s[gender == "M"]
        d_lo, d_hi = bootstrap_ci(lambda u, v: np.median(v) - np.median(u), f_s, m_s,
                                  paired=False)
        a_lo, a_hi = bootstrap_ci(lambda u, v: spearmanr(u, v).statistic, s, age)
        demo.append({"component": c, "n_f": len(f_s), "n_m": len(m_s),
                     "median_f": float(np.median(f_s)), "median_m": float(np.median(m_s)),
                     "diff_m_minus_f_ci": [d_lo, d_hi],
                     "gender_mannwhitney_p": float(mannwhitneyu(f_s, m_s).pvalue),
                     "age_rho": float(spearmanr(s, age).statistic), "age_rho_ci": [a_lo, a_hi]})
    demo = pd.DataFrame(demo)

    finish_run(run_dir, {
        "selected_features": chosen,
        "arch_vs_thickness_rho": arch_vs_thickness,
        "faces": n,
        "eigenvalues": np.round(eig, 4).tolist(),
        "parallel_95": np.round(thresh, 4).tolist(),
        "n_components": k,
        "variance_share_rotated": np.round(var_share, 4).tolist(),
        "variance_share_total": round(float(var_share.sum()), 4),
        "stability": stab.round(4).to_dict(orient="records"),
        "typicality_reliability": typ_rel,
        "score_reliability": score_rel.round(4).to_dict(orient="records"),
        "person_context": ctx.round(4).to_dict(orient="records"),
        "demographics_intent": json.loads(demo.to_json(orient="records", double_precision=4)),
    })

    pd.set_option("display.width", 200)
    print(sel.round(3).to_string(index=False))
    print("고유값:", np.round(eig, 3), "\n병렬 분석 95%:", np.round(thresh, 3), "→ 성분", k)
    print(long.round(3).to_string())
    print(stab.round(3).to_string(index=False))
    print("전형성 재측정:", typ_rel)
    print(score_rel[["feature", "test", "n", "icc_a1", "icc_ci_low", "icc_ci_high",
                     "noise_ratio"]].round(3).to_string(index=False))
    print(ctx.round(3).to_string(index=False))
    print(demo.round(3).to_string(index=False))
    print(f"\n결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
