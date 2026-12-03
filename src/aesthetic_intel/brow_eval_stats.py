"""눈썹 VLM 평가의 분석 함수 (04장 공통).

입력 df는 이미지 한 장 × 반복 한 번이 한 행인 표다.
필수 열: face, condition, variant("orig" | "mirror"), rep, 그리고 VARS의 각 항목.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import brow_eval as be
from .reliability import bootstrap_ci, icc_a1_matrix

VARS = [*be.ATTRIBUTES, "image_quality", "fit"]
# 파라미터 → 대응 속성 (방향 점검)
PARAM_ATTR = {"thickness": "thickness", "length": "length", "archHeight": "arch",
              "angle": "tail_angle", "density": "density"}
# 속성 → 03-4 측정 특성 (부호: 속성이 커질 때 측정값이 커지면 +1)
ATTR_MEASURE = {"thickness": ("seg_thickness", 1), "arch": ("seg_arch_height", 1),
                "tail_angle": ("seg_angle", 1), "length": ("seg_length", 1),
                "density": ("seg_fill", 1), "darkness": ("seg_lightness", -1)}


def repeat_consistency(df: pd.DataFrame) -> pd.DataFrame:
    orig = df[df.variant == "orig"]
    out = []
    for v in VARS:
        m = orig.pivot_table(index=["face", "condition"], columns="rep", values=v).dropna()
        x = m.to_numpy()
        icc = icc_a1_matrix(x)
        lo, hi = bootstrap_ci(icc_a1_matrix, x)
        modal = np.mean([np.bincount(r.astype(int)).max() / len(r) for r in x])
        out.append({"var": v, "n_images": len(x), "icc": icc, "ci_lo": lo, "ci_hi": hi,
                    "within_sd": float(np.sqrt(x.var(axis=1, ddof=1).mean())),
                    "between_sd": float(x.mean(axis=1).std(ddof=1)),
                    "all_same_pct": float(np.mean(x.min(axis=1) == x.max(axis=1)) * 100),
                    "modal_share": float(modal), "mean": float(x.mean())})
    return pd.DataFrame(out)


def direction(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """파라미터 높음 − 낮음의 속성 평가 차이 (얼굴별, 반복 평균)."""
    cell = df[df.variant == "orig"].groupby(["face", "condition"])[VARS].mean()
    rows, matrix = [], []
    for p, attr in PARAM_ATTR.items():
        hi = cell.xs(f"{p}_high", level="condition")
        lo = cell.xs(f"{p}_low", level="condition")
        d = hi - lo
        # 얼굴 안 반복 잡음 대비: 높음 5회와 낮음 5회의 순위합 검정
        sig = 0
        orig = df[df.variant == "orig"]
        for face in d.index:
            h = orig[(orig.face == face) & (orig.condition == f"{p}_high")][attr]
            lw = orig[(orig.face == face) & (orig.condition == f"{p}_low")][attr]
            varies = h.nunique() + lw.nunique() > 2 or h.iloc[0] != lw.iloc[0]
            if varies and stats.mannwhitneyu(h, lw, alternative="greater").pvalue < 0.05:
                sig += 1
        rows.append({"param": p, "attr": attr, "faces": len(d), "positive": int((d[attr] > 0).sum()),
                     "zero": int((d[attr] == 0).sum()), "sig_faces": sig,
                     "mean_diff": float(d[attr].mean()),
                     **{f"diff_{f}": float(d.loc[f, attr]) for f in d.index}})
        matrix.append({"param": p, **{v: float(d[v].mean()) for v in VARS}})
    return pd.DataFrame(rows), pd.DataFrame(matrix)


def perception(df: pd.DataFrame, measured: pd.DataFrame) -> pd.DataFrame:
    cell = df[df.variant == "orig"].groupby(["face", "condition"])[VARS].mean().reset_index()
    m = cell.merge(measured, on=["face", "condition"])
    out = []
    for attr, (col, sign) in ATTR_MEASURE.items():
        x, y = m[attr].to_numpy(), sign * m[col].to_numpy()
        rho = stats.spearmanr(x, y).statistic
        lo, hi = bootstrap_ci(lambda a, b: stats.spearmanr(a, b).statistic, x, y)
        # 얼굴 평균을 뺀 얼굴 안 상관
        xw = x - m.groupby("face")[attr].transform("mean").to_numpy()
        yw = y - (sign * m.groupby("face")[col].transform("mean")).to_numpy()
        rw = stats.spearmanr(xw, yw).statistic
        out.append({"attr": attr, "measure": col, "sign": sign, "n": len(m), "rho": rho,
                    "ci_lo": lo, "ci_hi": hi, "rho_within_face": rw,
                    "vlm_distinct": int(np.unique(np.round(x, 1)).size)})
    return pd.DataFrame(out)


def variance_split(df: pd.DataFrame) -> pd.DataFrame:
    """반복 포함 2원 분해: 얼굴, 조건(디자인), 얼굴×조건, 반복 잡음."""
    orig = df[df.variant == "orig"]
    out = []
    for v in VARS:
        y = orig[v].astype(float)
        g = y.mean()
        ss_t = ((y - g) ** 2).sum()
        if ss_t == 0:
            out.append({"var": v, "face": np.nan, "design": np.nan, "interaction": np.nan,
                        "repeat": np.nan})
            continue
        fm = orig.groupby("face")[v].transform("mean")
        cm = orig.groupby("condition")[v].transform("mean")
        cell = orig.groupby(["face", "condition"])[v].transform("mean")
        ss_f = ((fm - g) ** 2).sum()
        ss_c = ((cm - g) ** 2).sum()
        ss_cell = ((cell - g) ** 2).sum()
        ss_i = ss_cell - ss_f - ss_c
        ss_e = ((y - cell) ** 2).sum()
        out.append({"var": v, "face": ss_f / ss_t, "design": ss_c / ss_t,
                    "interaction": ss_i / ss_t, "repeat": ss_e / ss_t})
    return pd.DataFrame(out)


def fit_table(df: pd.DataFrame) -> pd.DataFrame:
    cell = df[df.variant == "orig"].groupby(["face", "condition"])["fit"].mean().unstack("face")
    return cell.assign(mean=cell.mean(axis=1)).sort_values("mean", ascending=False)


def halo(df: pd.DataFrame) -> dict:
    cell = df[df.variant == "orig"].groupby(["face", "condition"])[["fit", "image_quality"]].mean()
    x, y = cell.fit.to_numpy(), cell.image_quality.to_numpy()
    w = cell - cell.groupby(level="face").transform("mean")
    return {"rho_fit_quality": float(stats.spearmanr(x, y).statistic),
            "ci": bootstrap_ci(lambda a, b: stats.spearmanr(a, b).statistic, x, y),
            "rho_within_face": float(stats.spearmanr(w.fit, w.image_quality).statistic),
            "n_cells": len(cell)}
