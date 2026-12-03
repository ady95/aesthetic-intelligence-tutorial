"""03-1 합성 인물 특성 추출과 측정 신뢰성·타당도 점검.

    uv run python experiments/ch03_features/03_1_extract_features.py

산출물 (results/<날짜>_03_1_extract_features_<시각>/)
- features.csv        인물별 특성 (원본 이미지)
- reliability.csv     특성별 재측정 일치도 (좌우 반전, 50% 축소)
- intent_check.csv    생성 프롬프트 의도와 측정값의 방향 일치 점검 (정답 라벨 아님)
- overlays/           눈썹 영역 확대 오버레이(랜드마크 + 분할 마스크), contact_sheet.jpg
- run.json            실행 기록과 요약
"""

from __future__ import annotations

import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import mannwhitneyu, spearmanr

from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
from aesthetic_intel.features.brow_seg import (
    BROW_CLASSES,
    MIN_AREA_IOD2,
    PARSER_ID,
    PARSER_REVISION,
    FaceParser,
    brow_masks,
)
from aesthetic_intel.features.color import CHEEK, CHEEK_RADIUS_IOD
from aesthetic_intel.features.dictionary import describe
from aesthetic_intel.features.geometry import BROW, EYE, IRIS, SIDE_KEYS, face_frame
from aesthetic_intel.features.landmarks import MODEL_PATH, model_sha256
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.synthetic import load_faces

NON_FEATURE = {"face_id", "detected", "qc_side_ok", "variant", "seg_visible_sides",
               "seg_clear_sides"}
SEG_SIDE_KEYS = [
    "seg_area", "seg_length", "seg_thickness", "seg_thickness_head", "seg_thickness_tail",
    "seg_lightness", "seg_lightness_p25", "seg_skin_contrast", "seg_skin_de",
    "seg_hair_in_landmark", "seg_landmark_iou",
]
THICK = (lambda t: "thick" in t or "bushy" in t,
         lambda t: any(w in t for w in ("thin", "sparse", "over-plucked")))


def is_feature(col: str) -> bool:
    return col not in NON_FEATURE and not col.startswith(("seg_visible", "seg_status"))


# ---------------------------------------------------------------- 신뢰도 지표
def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1): 2-way, 절대 일치, 단일 측정 (McGraw & Wong, 1996)."""
    data = np.column_stack([x, y])
    n, k = data.shape
    grand = data.mean()
    ss_rows = k * ((data.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((data.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((data - grand) ** 2).sum() - ss_rows - ss_cols
    msr, msc = ss_rows / (n - 1), ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


N_BOOT = 2000
SEED = 0


def bootstrap_ci(stat, *samples, paired: bool = True) -> tuple[float, float]:
    """백분위 부트스트랩 95% 신뢰구간. paired=True면 같은 인덱스를 함께 재표집한다."""
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        if paired:
            idx = rng.integers(0, len(samples[0]), len(samples[0]))
            vals.append(stat(*(s[idx] for s in samples)))
        else:
            vals.append(stat(*(s[rng.integers(0, len(s), len(s))] for s in samples)))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def agreement(name: str, test: str, x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    sd = float(np.std(x, ddof=1))
    mad = float(np.mean(np.abs(x - y)))
    lo, hi = bootstrap_ci(icc_a1, x, y)
    return {
        "feature": name, "test": test, "n": len(x),
        "icc_a1": icc_a1(x, y),
        "icc_ci_low": lo,
        "icc_ci_high": hi,
        "mean_abs_diff": mad,
        "between_face_sd": sd,
        "noise_ratio": mad / sd if sd > 0 else float("nan"),
    }


def reliability(orig: pd.DataFrame, flip: pd.DataFrame, half: pd.DataFrame) -> pd.DataFrame:
    rows = []
    side_keys = [f"brow_{k}" for k in SIDE_KEYS] + SEG_SIDE_KEYS
    per_side = {f"{k}_{s}" for k in side_keys for s in "LR"}
    flip = flip.set_index("face_id").loc[orig["face_id"]].reset_index()
    half = half.set_index("face_id").loc[orig["face_id"]].reset_index()
    for col in orig.columns:
        if not is_feature(col) or col in per_side or col.startswith("pose_"):
            continue
        rows.append(agreement(col, "downscale_50", orig[col], half[col]))
        rows.append(agreement(col, "flip_lr", orig[col], flip[col]))
    # 좌우 반전 시 인물의 왼쪽 눈썹이 오른쪽이 된다 → L과 반전본의 R을 비교
    for key in side_keys:
        x = np.concatenate([orig[f"{key}_L"], orig[f"{key}_R"]])
        y = np.concatenate([flip[f"{key}_R"], flip[f"{key}_L"]])
        rows.append(agreement(f"{key} (side)", "flip_lr_swapped", x, y))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 의도-측정 점검
def intent_check(df: pd.DataFrame, faces) -> pd.DataFrame:
    """manifest 의도값(프롬프트 문구)으로 나눈 집단의 측정값 비교. 의도값은 정답 라벨이 아니다.

    두께 비교는 랜드마크·분할 모두 '가림 없는 눈썹이 1개 이상인 인물'로 대상을 맞춘다.
    """
    brows = {f.face_id: str(f.intended.get("brows", "")).lower() for f in faces}
    clear = df["seg_clear_sides"] > 0
    checks = [
        ("brow_thickness", "thick/bushy", "thin/sparse", *THICK, clear),
        ("seg_thickness", "thick/bushy", "thin/sparse", *THICK, clear),
        ("seg_area", "thick/bushy", "thin/sparse", *THICK, clear),
        ("brow_arch_height", "arch", "straight",
         lambda t: "arch" in t, lambda t: "straight" in t, clear),
    ]
    rows = []
    for col, name_a, name_b, is_a, is_b, keep in checks:
        valid = df[keep & np.isfinite(df[col].astype(float))]
        a = valid[[is_a(brows[i]) for i in valid["face_id"]]]
        b = valid[[is_b(brows[i]) for i in valid["face_id"]]]
        enough = len(a) > 1 and len(b) > 1
        p = mannwhitneyu(a[col], b[col]).pvalue if enough else float("nan")
        lo, hi = (bootstrap_ci(lambda u, v: np.median(u) - np.median(v),
                               a[col].to_numpy(float), b[col].to_numpy(float), paired=False)
                  if enough else (float("nan"), float("nan")))
        rows.append({
            "feature": col,
            "group_a": name_a, "n_a": len(a), "median_a": a[col].median(),
            "group_b": name_b, "n_b": len(b), "median_b": b[col].median(),
            "median_diff": a[col].median() - b[col].median(),
            "diff_ci_low": lo, "diff_ci_high": hi,
            "mannwhitney_p": p,
            "ids_a": " ".join(a["face_id"]), "ids_b": " ".join(b["face_id"]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 오버레이
def overlay(rgb: np.ndarray, lm, labels, face_id: str) -> Image.Image:
    tinted = rgb.copy()
    if labels is not None:
        masks = brow_masks(labels, lm)
        for side, color in (("L", (0, 255, 255)), ("R", (255, 0, 255))):
            m = masks[side]
            tinted[m] = (0.45 * tinted[m] + 0.55 * np.array(color)).astype(np.uint8)
    img = Image.fromarray(tinted)
    draw = ImageDraw.Draw(img)
    _, _, _, iod = face_frame(lm.xy)
    w = max(2, int(iod / 120))
    for side in ("L", "R"):
        up, lo = lm.xy[BROW[side]["upper"]], lm.xy[BROW[side]["lower"]]
        draw.line([tuple(p) for p in up], fill=(255, 40, 40), width=w)
        draw.line([tuple(p) for p in lo], fill=(40, 120, 255), width=w)
        for k in ("lateral", "medial", "upper_lid"):
            x, y = lm.xy[EYE[side][k]]
            draw.ellipse([x - w, y - w, x + w, y + w], fill=(0, 255, 120))
        cx, cy = lm.xy[CHEEK[side]]
        r = CHEEK_RADIUS_IOD * iod
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255), width=w)
    for i in IRIS.values():
        x, y = lm.xy[i]
        draw.ellipse([x - w, y - w, x + w, y + w], fill=(255, 0, 255))
    ys = lm.xy[[*BROW["L"]["upper"], *BROW["R"]["upper"], CHEEK["L"], CHEEK["R"]], 1]
    xs = lm.xy[[*BROW["L"]["upper"], *BROW["R"]["upper"]], 0]
    box = (xs.min() - 0.25 * iod, ys.min() - 0.35 * iod, xs.max() + 0.25 * iod, ys.max() + 0.2 * iod)
    crop = img.crop(tuple(int(v) for v in box)).resize((480, 300))
    ImageDraw.Draw(crop).text((6, 4), face_id, fill=(255, 255, 0))
    return crop


def contact_sheet(tiles: list[Image.Image], cols: int = 5) -> Image.Image:
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    return sheet


# ---------------------------------------------------------------- 실행
def run_variant(detector, parser, faces, variant: str) -> tuple[pd.DataFrame, dict]:
    rows, kept = [], {}
    for face in faces:
        rgb = load_rgb(face.path)
        if variant == "flip_lr":
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        elif variant == "downscale_50":
            img = Image.fromarray(rgb)
            rgb = np.asarray(img.resize((img.width // 2, img.height // 2), Image.LANCZOS))
        feats, lm, labels = extract(rgb, detector, parser)
        rows.append({"face_id": face.face_id, "variant": variant, **feats})
        if variant == "original":
            kept[face.face_id] = (rgb, lm, labels)
    return pd.DataFrame(rows), kept


def describe_stats(df: pd.DataFrame) -> dict:
    out = {}
    for col in df.columns:
        if not is_feature(col) or col.endswith(("_L", "_R")):
            continue
        describe(col)  # 사전에 없는 특성이면 KeyError
        s = df[col].astype(float)
        out[col] = {"n": int(s.notna().sum()), "mean": round(s.mean(), 4),
                    "sd": round(s.std(), 4), "min": round(s.min(), 4), "max": round(s.max(), 4)}
    return out


def validity_summary(df: pd.DataFrame) -> dict:
    """랜드마크 두께와 분할 두께의 관계 (보이는 눈썹만, 좌우 각각)."""
    lm_t = np.concatenate([df["brow_thickness_L"], df["brow_thickness_R"]]).astype(float)
    seg_t = np.concatenate([df["seg_thickness_L"], df["seg_thickness_R"]]).astype(float)
    iou = np.concatenate([df["seg_landmark_iou_L"], df["seg_landmark_iou_R"]]).astype(float)
    ok = np.isfinite(seg_t)
    rho = spearmanr(lm_t[ok], seg_t[ok])
    lo, hi = bootstrap_ci(lambda u, v: spearmanr(u, v).statistic, lm_t[ok], seg_t[ok])
    return {
        "visible_sides": int(ok.sum()),
        "landmark_vs_seg_thickness_spearman": round(float(rho.statistic), 3),
        "landmark_vs_seg_thickness_spearman_ci": [round(lo, 3), round(hi, 3)],
        "landmark_vs_seg_thickness_p": round(float(rho.pvalue), 4),
        "landmark_thickness_median": round(float(np.median(lm_t[ok])), 4),
        "seg_thickness_median": round(float(np.median(seg_t[ok])), 4),
        "landmark_thickness_sd": round(float(np.std(lm_t[ok], ddof=1)), 4),
        "seg_thickness_sd": round(float(np.std(seg_t[ok], ddof=1)), 4),
        "landmark_iou_median": round(float(np.median(iou[ok])), 3),
        "landmark_iou_min": round(float(np.min(iou[ok])), 3),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    faces = load_faces()
    run_dir = start_run(
        "03_1_extract_features",
        models={"face_landmarker": MODEL_PATH.name,
                "face_landmarker_sha256": model_sha256()[:16],
                "mediapipe": version("mediapipe"),
                "face_parser": PARSER_ID,
                "face_parser_revision": PARSER_REVISION[:12]},
        data={"dataset": "synthetic_v1", "faces": len(faces)},
        params={"variants": ["original", "flip_lr", "downscale_50"], "normalization": "IOD",
                "brow_classes": list(BROW_CLASSES), "min_visible_area_iod2": MIN_AREA_IOD2,
                "bootstrap": {"n": N_BOOT, "seed": SEED, "ci": "percentile 95%"}},
    )

    parser = FaceParser()
    with LandmarkDetector() as detector:
        orig, kept = run_variant(detector, parser, faces, "original")
        flip, _ = run_variant(detector, parser, faces, "flip_lr")
        half, _ = run_variant(detector, parser, faces, "downscale_50")

    variants = (("original", orig), ("flip_lr", flip), ("downscale_50", half))
    detected = {v: int(d["detected"].sum()) for v, d in variants}
    print("검출 성공:", detected)
    ok_ids = set.intersection(*(set(d.loc[d["detected"], "face_id"]) for _, d in variants))
    orig_ok, flip_ok, half_ok = (d[d["face_id"].isin(ok_ids)].reset_index(drop=True)
                                 for _, d in variants)

    orig.to_csv(run_dir / "features.csv", index=False, encoding="utf-8-sig")
    pd.concat([d for _, d in variants]).to_csv(
        run_dir / "features_variants.csv", index=False, encoding="utf-8-sig")
    rel = reliability(orig_ok, flip_ok, half_ok)
    rel.to_csv(run_dir / "reliability.csv", index=False, encoding="utf-8-sig")
    intent = intent_check(orig_ok, [f for f in faces if f.face_id in ok_ids])
    intent.to_csv(run_dir / "intent_check.csv", index=False, encoding="utf-8-sig")

    (run_dir / "overlays").mkdir()
    tiles = []
    for face_id, (rgb, lm, labels) in kept.items():
        if lm is None:
            continue
        tile = overlay(rgb, lm, labels, face_id)
        tile.save(run_dir / "overlays" / f"{face_id}.jpg", quality=90)
        tiles.append(tile)
    contact_sheet(tiles).save(run_dir / "overlays" / "contact_sheet.jpg", quality=85)

    validity = validity_summary(orig_ok)
    occluded = orig_ok.loc[
        orig_ok["seg_clear_sides"] < 2,
        ["face_id", "seg_status_L", "seg_status_R", "seg_hair_in_landmark_L",
         "seg_hair_in_landmark_R"],
    ].round(3)
    vis_flip = {v: {st: int(sum((d[f"seg_status_{s}"] == st).sum() for s in "LR"))
                    for st in ("clear", "partial", "occluded")} for v, d in variants}

    finish_run(run_dir, {
        "detected": detected,
        "analyzed_faces": len(ok_ids),
        "qc_side_ok": int(orig_ok["qc_side_ok"].sum()),
        "pose_abs_max": {k: round(float(orig_ok[f"pose_{k}"].abs().max()), 2)
                         for k in ("pitch", "yaw", "roll")},
        "visible_brow_sides": vis_flip,
        "occluded": occluded.to_dict(orient="records"),
        "validity": validity,
        "feature_stats": describe_stats(orig_ok),
        "reliability": rel.round(4).to_dict(orient="records"),
        "intent_check": intent.drop(columns=["ids_a", "ids_b"]).round(4).to_dict(orient="records"),
    })

    pd.set_option("display.width", 160)
    print("눈썹 상태(60개 쪽):", vis_flip)
    print("가려진 눈썹:\n" + occluded.to_string(index=False))
    print("랜드마크-분할 타당도:", validity)
    seg_rel = rel[rel["feature"].str.startswith("seg_")]
    print(seg_rel.sort_values(["test", "icc_a1"]).round(3).to_string(index=False))
    print(intent.drop(columns=["ids_a", "ids_b"]).round(3).to_string(index=False))
    print(f"\n결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
