"""03-4 디자인 파라미터 복원 분석: 파라미터 → 의도 윤곽 → 렌더 측정값.

    uv run python experiments/ch03_features/03_4_param_recovery.py [--batch <data/renders/03_4_...>]

정답을 아는 이미지(디자인 파라미터와 의도 윤곽 다각형)로 03-1~03-3의 측정을 검증한다.

1. 렌더 품질: 성공률, 플랫폼 품질 경고, 원본 보존율, 지연시간
2. 의도 윤곽(플랫폼이 그린 가이드 다각형)을 마스크로 그려 같은 특성 함수로 잰 '목표값'
3. 렌더 이미지에서 잰 '측정값'과 목표값의 일치 (ICC, Spearman)
4. 파라미터별 반응: 낮음→높음 변화량을 자연 눈썹 얼굴 간 SD로 나눈 표준화 효과, 방향 일치 얼굴 수
5. 분산 분해: 측정값의 분산 중 얼굴 차이 / 디자인 조건 차이 / 나머지 비율
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skimage.draw import polygon as draw_polygon

from aesthetic_intel.config import DATA_DIR, RESULTS_DIR
from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
from aesthetic_intel.features.brow_seg import FaceParser, _side_shape
from aesthetic_intel.features.geometry import face_frame, to_face
from aesthetic_intel.features.seg_shape import edge_profile, profile_shape, shape_color_features
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED, agreement, bootstrap_ci

SHAPE = ["seg_thickness", "seg_area", "seg_length", "seg_angle", "seg_arch_height",
         "seg_center_arch", "seg_curvature", "seg_center_curvature", "seg_height", "seg_taper"]
COLOR = ["seg_lightness", "seg_skin_contrast", "seg_fill", "seg_chroma"]
PRIMARY = {"thickness": ["seg_thickness", "seg_area"], "length": ["seg_length"],
           "archHeight": ["seg_arch_height", "seg_center_arch", "seg_curvature"],
           "angle": ["seg_angle"], "density": ["seg_fill", "seg_skin_contrast"]}


def target_features(poly: dict, lm, size: tuple[int, int]) -> dict:
    """플랫폼 의도 윤곽 다각형을 마스크로 그려 같은 형태 특성을 잰다 (좌우 평균)."""
    w, h = size
    iod = face_frame(lm.xy)[3]
    vals: dict[str, list] = {k: [] for k in SHAPE}
    for pts in poly.values():
        xy = np.array([[p["x"], p["y"]] for p in pts])
        side = "L" if to_face(lm.xy, xy)[:, 0].mean() > 0 else "R"
        mask = np.zeros((h, w), dtype=bool)
        rr, cc = draw_polygon(xy[:, 1], xy[:, 0], shape=mask.shape)
        mask[rr, cc] = True
        shape = profile_shape(*edge_profile(mask, lm, side))
        thick = _side_shape(mask, lm, side)
        row = {
            "seg_thickness": thick["seg_thickness"], "seg_area": mask.sum() / iod**2,
            "seg_length": thick["seg_length"], "seg_angle": shape["angle"],
            "seg_arch_height": shape["arch_height"], "seg_center_arch": shape["center_arch"],
            "seg_curvature": shape["curvature"], "seg_center_curvature": shape["center_curvature"],
            "seg_height": shape["height"], "seg_taper": shape["taper"],
        }
        for k, v in row.items():
            vals[k].append(v)
    return {f"target_{k}": float(np.mean(v)) for k, v in vals.items()}


def measure_batch(batch: Path) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    parser = FaceParser()
    with LandmarkDetector() as det:
        for r in manifest["rows"]:
            if not r.get("ok"):
                continue
            rgb = load_rgb(batch / f"{r['face']}_{r['condition']}.png")
            feats, lm, labels = extract(rgb, det, parser)
            if lm is None:
                rows.append({"face": r["face"], "condition": r["condition"], "detected": False})
                continue
            feats.update(shape_color_features(rgb, lm, labels, feats))
            size = (r["imageSize"]["width"], r["imageSize"]["height"])
            q = r["quality"]
            rows.append({
                "face": r["face"], "condition": r["condition"], "detected": True,
                "latency_s": r["latencyMs"] / 1000, "warn": q.get("warn"),
                "preservation_pct": q.get("preservationPct"), "edit_de": q.get("editDeltaE"),
                **{k: feats.get(k, np.nan) for k in SHAPE + COLOR},
                "seg_status_L": feats["seg_status_L"], "seg_status_R": feats["seg_status_R"],
                **target_features(r["polygons"], lm, size),
            })
        befores = {}
        for face in manifest["faces"]:
            p = batch / f"{face}_before.png"
            if p.exists():
                rgb = load_rgb(p)
                feats, lm, labels = extract(rgb, det, parser)
                feats.update(shape_color_features(rgb, lm, labels, feats))
                befores[face] = {k: feats.get(k, np.nan) for k in SHAPE + COLOR}
    return pd.DataFrame(rows), {"manifest": manifest, "before": befores}


def recovery(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in SHAPE:
        x, y = df[f"target_{k}"].to_numpy(float), df[k].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        a = agreement(k, "target_vs_measured", x, y)
        lo, hi = bootstrap_ci(lambda u, v: spearmanr(u, v).statistic, x[ok], y[ok])
        rows.append({**a, "spearman": float(spearmanr(x[ok], y[ok]).statistic),
                     "spearman_ci_low": lo, "spearman_ci_high": hi,
                     "mean_bias": float(np.mean(y[ok] - x[ok]))})
    return pd.DataFrame(rows)


def sweep_effects(df: pd.DataFrame, natural_sd: dict, col_prefix: str = "") -> pd.DataFrame:
    """파라미터별 낮음→높음 변화량. 효과 = 변화량 / 자연 눈썹 얼굴 간 SD."""
    rows = []
    for p, primary in PRIMARY.items():
        for k in SHAPE + COLOR:
            col = f"{col_prefix}{k}"
            if col not in df:
                continue
            d = df.pivot_table(index="face", columns="condition", values=col)
            if f"{p}_low" not in d or f"{p}_high" not in d:
                continue
            diff = (d[f"{p}_high"] - d[f"{p}_low"]).dropna()
            sd = natural_sd.get(k, np.nan)
            rows.append({"param": p, "feature": k, "source": col_prefix or "measured",
                         "n_faces": len(diff), "mean_diff": float(diff.mean()),
                         "std_effect": float(diff.mean() / sd) if sd else np.nan,
                         "same_sign_faces": int(max((diff > 0).sum(), (diff < 0).sum())),
                         "primary": k in primary})
    return pd.DataFrame(rows)


def attenuation(df: pd.DataFrame) -> pd.DataFrame:
    """주 특성의 (측정 변화량 / 목표 변화량), 얼굴별. 1이면 디자인 차이가 그대로 렌더된 것."""
    rows = []
    for p, feats in PRIMARY.items():
        for k in feats:
            if f"target_{k}" not in df:
                continue
            m = df.pivot_table(index="face", columns="condition", values=k)
            t = df.pivot_table(index="face", columns="condition", values=f"target_{k}")
            ratio = ((m[f"{p}_high"] - m[f"{p}_low"]) / (t[f"{p}_high"] - t[f"{p}_low"])).dropna()
            rows.append({"param": p, "feature": k, "n_faces": len(ratio),
                         "ratio_mean": float(ratio.mean()), "ratio_min": float(ratio.min()),
                         "ratio_max": float(ratio.max()),
                         "per_face": {f: round(v, 3) for f, v in ratio.items()}})
    return pd.DataFrame(rows)


def variance_split(df: pd.DataFrame) -> pd.DataFrame:
    """2원 가법 분해: 얼굴 평균의 분산, 조건 평균의 분산, 나머지."""
    rows = []
    for k in SHAPE + COLOR:
        d = df.pivot_table(index="face", columns="condition", values=k).dropna(axis=1)
        if d.empty:
            continue
        g = d.to_numpy().mean()
        ss_tot = ((d - g) ** 2).to_numpy().sum()
        ss_face = d.shape[1] * ((d.mean(axis=1) - g) ** 2).sum()
        ss_cond = d.shape[0] * ((d.mean(axis=0) - g) ** 2).sum()
        rows.append({"feature": k, "faces": d.shape[0], "conditions": d.shape[1],
                     "share_face": ss_face / ss_tot, "share_design": ss_cond / ss_tot,
                     "share_residual": 1 - (ss_face + ss_cond) / ss_tot})
    return pd.DataFrame(rows)


LABELS = {"before": "원본", "base": "기준 디자인",
          "thickness_low": "두께 낮음", "thickness_high": "두께 높음",
          "length_low": "길이 낮음", "length_high": "길이 높음",
          "archHeight_low": "아치 낮음", "archHeight_high": "아치 높음",
          "angle_low": "각도 -8°", "angle_high": "각도 +8°",
          "density_low": "밀도 낮음", "density_high": "밀도 높음"}


def condition_sheet(batch: Path, face: str, out: Path, font_path: str | None = None) -> None:
    """한 인물의 원본 + 11개 조건을 눈썹 부위만 잘라 3열 격자로 배치 (책 그림용)."""
    from PIL import Image, ImageDraw, ImageFont

    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    rows = {r["condition"]: r for r in manifest["rows"] if r.get("ok") and r["face"] == face}
    pts = np.array([[p["x"], p["y"]] for r in rows.values() for s in ("left", "right")
                    for p in r["polygons"][s]])
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    pad_x, pad_y = (x1 - x0) * 0.08, (y1 - y0) * 0.6
    box = (int(x0 - pad_x), int(y0 - pad_y), int(x1 + pad_x), int(y1 + pad_y * 1.6))
    names = ["before", *[c for c in LABELS if c in rows]]
    tw = 420
    th = int(tw * (box[3] - box[1]) / (box[2] - box[0]))
    cap = 30
    font = ImageFont.truetype(font_path, 18) if font_path else ImageFont.load_default()
    cols = 3
    nrows = (len(names) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, (th + cap) * nrows), "white")
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        img = Image.open(batch / f"{face}_{name}.png").convert("RGB").crop(box).resize((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + cap)
        sheet.paste(img, (x, y))
        draw.text((x + tw // 2, y + th + cap // 2), LABELS[name], fill=(30, 30, 30), font=font,
                  anchor="mm")
    sheet.save(out, quality=88)


def compare_figure(batch: Path, faces: list[str], conds: list[str], out: Path,
                   font_path: str | None = None, tile_w: int = 300) -> None:
    """인물(행) × 조건(열) 비교 그림. 각 인물은 자기 디자인 윤곽 범위로 자른다."""
    from PIL import Image, ImageDraw, ImageFont

    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    font = ImageFont.truetype(font_path, 17) if font_path else ImageFont.load_default()
    cap = 28
    tiles = []
    for face in faces:
        rows = [r for r in manifest["rows"] if r.get("ok") and r["face"] == face]
        pts = np.array([[p["x"], p["y"]] for r in rows for s in ("left", "right")
                        for p in r["polygons"][s]])
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        px, py = (x1 - x0) * 0.06, (y1 - y0) * 0.5
        box = (int(x0 - px), int(y0 - py), int(x1 + px), int(y1 + py * 1.4))
        th = int(tile_w * (box[3] - box[1]) / (box[2] - box[0]))
        tiles.append([(Image.open(batch / f"{face}_{c}.png").convert("RGB").crop(box)
                       .resize((tile_w, th)), f"{face} · {LABELS[c]}") for c in conds])
    heights = [row[0][0].height + cap for row in tiles]
    sheet = Image.new("RGB", (tile_w * len(conds), sum(heights)), "white")
    draw = ImageDraw.Draw(sheet)
    y = 0
    for row, h in zip(tiles, heights, strict=True):
        for j, (img, label) in enumerate(row):
            sheet.paste(img, (j * tile_w, y))
            draw.text((j * tile_w + tile_w // 2, y + img.height + cap // 2), label,
                      fill=(30, 30, 30), font=font, anchor="mm")
        y += h
    sheet.save(out, quality=88)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path, default=None)
    ap.add_argument("--natural", type=Path, default=None, help="03-2 결과 폴더 (자연 눈썹 SD)")
    ap.add_argument("--figure-face", default=None, help="조건 비교 그림을 만들 인물 ID")
    ap.add_argument("--font", default=None, help="그림 라벨용 TrueType 글꼴 경로")
    ap.add_argument("--compare-faces", nargs="*", default=None, help="인물 비교 그림 (행)")
    args = ap.parse_args()
    batch = args.batch or max((DATA_DIR / "renders").glob("03_4_*"))
    natural = args.natural or max(RESULTS_DIR.glob("*_03_2_shape_color_*"))
    nat = pd.read_csv(natural / "features.csv")
    natural_sd = {k: float(nat[k].std()) for k in SHAPE + COLOR if k in nat}

    df, info = measure_batch(batch)
    m = info["manifest"]
    run_dir = start_run(
        "03_4_param_recovery",
        models={"platform_commit": m["platform"]["commit"],
                "platform_dirty": m["platform"]["dirty"],
                "prompt_sha256": m["platform"]["prompt_sha256"],
                "image_model": m["image_model"], "render_batch": batch.name,
                "natural_sd_source": natural.name},
        data={"faces": m["faces"], "renders_ok": int(sum(r.get("ok", False) for r in m["rows"])),
              "attempts": len(m["rows"])},
        params={"base_design": m["base_design"], "levels": m["levels"], "seed": SEED},
    )
    df.to_csv(run_dir / "renders.csv", index=False, encoding="utf-8-sig")

    clear = df[(df["seg_status_L"] == "clear") & (df["seg_status_R"] == "clear")]
    rec = recovery(clear)
    rec.to_csv(run_dir / "recovery.csv", index=False, encoding="utf-8-sig")
    eff = pd.concat([sweep_effects(clear, natural_sd),
                     sweep_effects(clear, natural_sd, col_prefix="target_")])
    eff.to_csv(run_dir / "sweep_effects.csv", index=False, encoding="utf-8-sig")
    var = variance_split(clear)
    var.to_csv(run_dir / "variance_split.csv", index=False, encoding="utf-8-sig")
    att = attenuation(clear)
    att.to_csv(run_dir / "attenuation.csv", index=False, encoding="utf-8-sig")
    if args.figure_face:
        condition_sheet(batch, args.figure_face, run_dir / f"conditions_{args.figure_face}.jpg",
                        args.font)
    if args.compare_faces:
        compare_figure(batch, args.compare_faces,
                       ["before", "base", "thickness_low", "thickness_high", "angle_high"],
                       run_dir / "compare_faces.jpg", args.font, tile_w=260)

    before = pd.DataFrame(info["before"]).T
    base = clear[clear["condition"] == "base"].set_index("face")
    finish_run(run_dir, {
        "renders": {"ok": int(df["detected"].sum()), "both_clear": len(clear),
                    "warn": int(df["warn"].fillna(False).astype(bool).sum()),
                    "preservation_min": float(df["preservation_pct"].min()),
                    "latency_median_s": float(df["latency_s"].median())},
        "recovery": rec.round(4).to_dict(orient="records"),
        "sweep_effects": eff.round(4).to_dict(orient="records"),
        "variance_split": var.round(4).to_dict(orient="records"),
        "attenuation": json.loads(att.to_json(orient="records", double_precision=4)),
        "before_vs_base": {
            k: {"before": before[k].round(4).to_dict(), "base": base[k].round(4).to_dict()}
            for k in ("seg_thickness", "seg_arch_height", "seg_fill")
        },
    })

    pd.set_option("display.width", 200)
    print(f"렌더 {len(df)}장, 양쪽 clear {len(clear)}장, 경고 {int(df['warn'].fillna(False).astype(bool).sum())}")
    print(rec[["feature", "n", "icc_a1", "icc_ci_low", "icc_ci_high", "spearman",
               "spearman_ci_low", "spearman_ci_high", "mean_bias"]].round(3).to_string(index=False))
    show = eff[(eff["source"] == "measured") & (eff["std_effect"].abs() >= 0.5)]
    print(show.sort_values(["param", "std_effect"]).round(3).to_string(index=False))
    print(eff[eff["primary"]].round(3).to_string(index=False))
    print(var.round(3).to_string(index=False))
    print(att.round(3).to_string(index=False))
    print(f"\n결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
