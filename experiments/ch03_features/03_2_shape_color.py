"""03-2 분할 윤곽 기반 형태·비대칭·기준선·색채 특성과 신뢰성 점검.

    uv run python experiments/ch03_features/03_2_shape_color.py

03-1에서 랜드마크 기반 두께·비대칭이 실제 눈썹을 반영하지 못했으므로, 형태를 분할 마스크
윤곽에서 다시 재고 같은 재측정 점검(좌우 반전, 50% 축소)을 거친다.

산출물 (results/<날짜>_03_2_shape_color_<시각>/)
- features.csv / features_variants.csv
- reliability.csv          특성별 ICC(A,1)와 95% CI
- landmark_vs_seg.csv      같은 개념의 랜드마크 특성과 분할 특성의 순위상관
- redundancy.csv           인물 단위 특성 간 |Spearman ρ| ≥ 0.7 쌍
- hair_color_check.csv     머리카락 명도와 생성 의도(hairColor)의 방향 점검
- run.json
"""

from __future__ import annotations

import itertools
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
from aesthetic_intel.features.brow_seg import PARSER_ID, PARSER_REVISION, FaceParser
from aesthetic_intel.features.dictionary import describe
from aesthetic_intel.features.landmarks import MODEL_PATH, model_sha256
from aesthetic_intel.features.seg_shape import (
    ASYM_KEYS,
    COLOR_KEYS,
    EDGE_PCT,
    N_PROFILE,
    SHAPE_KEYS,
    shape_color_features,
)
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import N_BOOT, SEED, agreement, bootstrap_ci
from aesthetic_intel.synthetic import load_faces

SIDE_KEYS = [f"seg_{k}" for k in SHAPE_KEYS + COLOR_KEYS]
ASYM_COLS = [f"seg_{k}_asym" for k in ASYM_KEYS] + ["seg_thickness_asym", "seg_contour_asym"]
LM_ASYM_COLS = [f"brow_{k}_asym" for k in ("angle", "arch_height", "peak_pos", "arch_curvature",
                                           "height", "taper", "thickness")] + ["brow_shape_asym"]
FACE_COLS = (["seg_thickness", "seg_area", "seg_length"] + SIDE_KEYS
             + ["seg_lightness", "seg_skin_de", "hair_lightness", "brow_hair_de", "brow_hair_dl",
                "face_aspect", "jaw_cheek_ratio"])
# 같은 개념을 두 방식으로 잰 특성 (랜드마크, 분할)
PAIRS = [("brow_angle", "seg_angle"), ("brow_arch_height", "seg_arch_height"),
         ("brow_peak_pos", "seg_peak_pos"), ("brow_arch_curvature", "seg_curvature"),
         ("brow_height", "seg_height"), ("brow_taper", "seg_taper"),
         ("brow_length", "seg_length")]
# 머리카락 색 의도의 명도 순서 (어두움 → 밝음). 회색·흰색·섞인 색은 순서가 모호해 제외
HAIR_ORDER = {"black": 0, "dark_brown": 1, "brown": 2, "ash_brown": 2, "reddish_brown": 2,
              "light_brown": 3}


def run_variant(detector, parser, faces, variant: str) -> pd.DataFrame:
    rows = []
    for face in faces:
        rgb = load_rgb(face.path)
        if variant == "flip_lr":
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        elif variant == "downscale_50":
            img = Image.fromarray(rgb)
            rgb = np.asarray(img.resize((img.width // 2, img.height // 2), Image.LANCZOS))
        feats, lm, labels = extract(rgb, detector, parser)
        if lm is not None:
            feats.update(shape_color_features(rgb, lm, labels, feats))
        rows.append({"face_id": face.face_id, "variant": variant, **feats})
    return pd.DataFrame(rows)


def reliability(orig: pd.DataFrame, flip: pd.DataFrame, half: pd.DataFrame) -> pd.DataFrame:
    flip = flip.set_index("face_id").loc[orig["face_id"]].reset_index()
    half = half.set_index("face_id").loc[orig["face_id"]].reset_index()
    rows = []
    for col in SIDE_KEYS:  # 인물 평균 + 좌우 교차(반전 시 L↔R)
        rows.append(agreement(col, "downscale_50", orig[col], half[col]))
        rows.append(agreement(col, "flip_lr", orig[col], flip[col]))
        x = np.concatenate([orig[f"{col}_L"], orig[f"{col}_R"]])
        y = np.concatenate([flip[f"{col}_R"], flip[f"{col}_L"]])
        rows.append(agreement(f"{col} (side)", "flip_lr_swapped", x, y))
    for col in ASYM_COLS + LM_ASYM_COLS + ["brow_hair_de", "brow_hair_dl", "hair_lightness"]:
        rows.append(agreement(col, "downscale_50", orig[col], half[col]))
        rows.append(agreement(col, "flip_lr", orig[col], flip[col]))
    return pd.DataFrame(rows)


def spearman_ci(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rho = spearmanr(x, y)
    lo, hi = bootstrap_ci(lambda u, v: spearmanr(u, v).statistic, x, y)
    return {"n": int(ok.sum()), "rho": float(rho.statistic), "ci_low": lo, "ci_high": hi,
            "p": float(rho.pvalue)}


def landmark_vs_seg(df: pd.DataFrame) -> pd.DataFrame:
    """clear 눈썹만, 좌우 각각을 표본으로."""
    rows = []
    for lm_col, seg_col in PAIRS:
        x = np.concatenate([df[f"{lm_col}_L"], df[f"{lm_col}_R"]])
        y = np.concatenate([df[f"{seg_col}_L"], df[f"{seg_col}_R"]])
        clear = np.concatenate([df["seg_status_L"] == "clear", df["seg_status_R"] == "clear"])
        rows.append({"landmark": lm_col, "segmentation": seg_col,
                     **spearman_ci(x[clear], y[clear])})
    return pd.DataFrame(rows)


def redundancy(df: pd.DataFrame, cols: list[str], threshold: float = 0.7) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(cols, 2):
        x, y = df[a].astype(float), df[b].astype(float)
        ok = x.notna() & y.notna()
        if ok.sum() < 10:
            continue
        rho = spearmanr(x[ok], y[ok]).statistic
        if abs(rho) >= threshold:
            rows.append({"a": a, "b": b, "n": int(ok.sum()), "rho": float(rho)})
    return pd.DataFrame(rows, columns=["a", "b", "n", "rho"]).sort_values(
        "rho", key=np.abs, ascending=False)


def hair_color_check(df: pd.DataFrame, faces) -> tuple[pd.DataFrame, dict]:
    intent = {f.face_id: f.intended.get("hairColor") for f in faces}
    d = df[["face_id", "hair_lightness"]].copy()
    d["hairColor"] = d["face_id"].map(intent)
    d["order"] = d["hairColor"].map(HAIR_ORDER)
    ok = d.dropna(subset=["order", "hair_lightness"])
    by = d.groupby("hairColor")["hair_lightness"].agg(["count", "median"]).reset_index()
    return by, spearman_ci(ok["order"], ok["hair_lightness"])


def mean_ci(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """특성별 평균과 부트스트랩 95% CI (clear 눈썹의 인물 평균)."""
    rows = []
    for col in cols:
        s = df[col].astype(float).dropna().to_numpy()
        lo, hi = bootstrap_ci(np.mean, s)
        rows.append({"feature": col, "n": len(s), "mean": s.mean(), "ci_low": lo, "ci_high": hi,
                     "sd": s.std(ddof=1), "min": s.min(), "max": s.max()})
    return pd.DataFrame(rows)


def describe_stats(df: pd.DataFrame, cols: list[str]) -> dict:
    out = {}
    for col in cols:
        describe(col)
        s = df[col].astype(float)
        out[col] = {"n": int(s.notna().sum()), "mean": round(s.mean(), 4),
                    "sd": round(s.std(), 4), "min": round(s.min(), 4), "max": round(s.max(), 4)}
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    faces = load_faces()
    run_dir = start_run(
        "03_2_shape_color",
        models={"face_landmarker": MODEL_PATH.name,
                "face_landmarker_sha256": model_sha256()[:16],
                "mediapipe": version("mediapipe"),
                "face_parser": PARSER_ID,
                "face_parser_revision": PARSER_REVISION[:12]},
        data={"dataset": "synthetic_v1", "faces": len(faces)},
        params={"variants": ["original", "flip_lr", "downscale_50"],
                "profile_bins": N_PROFILE, "edge_percentiles": list(EDGE_PCT),
                "bootstrap": {"n": N_BOOT, "seed": SEED, "ci": "percentile 95%"}},
    )

    parser = FaceParser()
    with LandmarkDetector() as detector:
        variants = {v: run_variant(detector, parser, faces, v)
                    for v in ("original", "flip_lr", "downscale_50")}
    ok_ids = set.intersection(*(set(d.loc[d["detected"], "face_id"]) for d in variants.values()))
    orig, flip, half = (d[d["face_id"].isin(ok_ids)].reset_index(drop=True)
                        for d in variants.values())

    orig.to_csv(run_dir / "features.csv", index=False, encoding="utf-8-sig")
    pd.concat(variants.values()).to_csv(run_dir / "features_variants.csv", index=False,
                                        encoding="utf-8-sig")
    rel = reliability(orig, flip, half)
    rel.to_csv(run_dir / "reliability.csv", index=False, encoding="utf-8-sig")
    lvs = landmark_vs_seg(orig)
    lvs.to_csv(run_dir / "landmark_vs_seg.csv", index=False, encoding="utf-8-sig")
    red = redundancy(orig, FACE_COLS)
    red.to_csv(run_dir / "redundancy.csv", index=False, encoding="utf-8-sig")
    hair_by, hair_rho = hair_color_check(orig, faces)
    hair_by.to_csv(run_dir / "hair_color_check.csv", index=False, encoding="utf-8-sig")

    rules = mean_ci(orig, ["seg_head_rule", "seg_tail_rule", "seg_peak_rel",
                           "seg_length_eye_ratio", "seg_angle", "seg_arch_height", "seg_fill",
                           "brow_hair_de"])
    rules.to_csv(run_dir / "rule_stats.csv", index=False, encoding="utf-8-sig")
    both_clear = int((orig["seg_clear_sides"] == 2).sum())
    finish_run(run_dir, {
        "analyzed_faces": len(ok_ids),
        "faces_both_brows_clear": both_clear,
        "feature_stats": describe_stats(orig, FACE_COLS + ASYM_COLS),
        "reliability": rel.round(4).to_dict(orient="records"),
        "landmark_vs_seg": lvs.round(4).to_dict(orient="records"),
        "redundancy": red.round(3).to_dict(orient="records"),
        "hair_color_spearman": {k: round(v, 4) for k, v in hair_rho.items()},
        "rule_stats": rules.round(4).to_dict(orient="records"),
    })

    pd.set_option("display.width", 180)
    cols = ["feature", "test", "n", "icc_a1", "icc_ci_low", "icc_ci_high", "noise_ratio"]
    print(f"양쪽 눈썹 모두 clear: {both_clear}명")
    print(rel[rel["test"] != "downscale_50"][cols].round(3).to_string(index=False))
    print(lvs.round(3).to_string(index=False))
    print(red.round(3).to_string(index=False))
    print(hair_by.round(2).to_string(index=False), hair_rho)
    print(rules.round(3).to_string(index=False))
    print(f"\n결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
