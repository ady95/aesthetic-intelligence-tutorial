"""05-2 PAFD 후보 렌더 검사: 수율, 원본 보존, 품질 지표와 디자인의 독립성, 디자인 충실도, 렌더 잡음.

    uv run python experiments/ch05_dataset/05_2_render_check.py [--batch data/renders/05_2_...] \
        [--figure-face F01 --font <TrueType 글꼴>]

가설 (렌더 전에 고정)
- H2-1 수율: 1차 시도 Gate 통과율 ≥ 95%, 재렌더 후 최종 제외 ≤ 1%
- H2-2 원본 보존: 채택된 모든 렌더에서 편집 영역(roiRect) 밖 픽셀이 원본과 같다 (플랫폼 지표와 별개로 재검사)
- H2-3 품질 ⟂ 디자인: Gate·경고 지표(시술 ΔE, 주변 ΔE, 비시술 SSIM)와 연속 파라미터 4개의
  얼굴 중심화 순위상관이 모두 |ρ| < 0.3. 어기면 Gate가 특정 디자인을 체계적으로 걸러 낸다는 뜻
- H2-4 디자인 충실도: 얼굴별 디자인(S1~S5)에서 파라미터와 렌더 측정 주 특성의 얼굴 중심화 순위상관이
  두께·길이·산 높이·각도 모두 ≥ 0.5
- H2-5 렌더 잡음: 같은 디자인 재렌더(A1, A1r) 차이의 SD가 얼굴 안 디자인 간 SD의 0.5배 미만 (주 형태 특성)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

from aesthetic_intel.config import DATA_DIR
from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
from aesthetic_intel.features.brow_seg import FaceParser
from aesthetic_intel.features.seg_shape import shape_color_features
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

_spec = importlib.util.spec_from_file_location(
    "rec34", Path(__file__).parents[1] / "ch03_features" / "03_4_param_recovery.py")
rec34 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rec34)
SHAPE, COLOR = rec34.SHAPE, rec34.COLOR

PARAMS = ["thickness", "length", "archHeight", "angle"]
PRIMARY = {"thickness": "seg_thickness", "length": "seg_length", "archHeight": "seg_arch_height",
           "angle": "seg_angle"}
QUALITY = ["editDeltaE", "ringDeltaE", "outsideSsim", "rawOutsideSsim", "protectSsim", "editedPct",
           "pigmentDeltaE"]
GATE_METRICS = ["editDeltaE", "ringDeltaE", "outsideSsim"]
KO = {"soft_arch": "소프트 아치", "natural_curve": "자연 곡선", "straight": "일자형",
      "angled_arch": "각진 아치", "male_natural": "남성 자연형",
      "powder": "파우더", "microblading": "마이크로블레이딩", "combo": "콤보"}
DESIGN_SLOTS = ["A1", "A2", "A3", "A4", "A5", "A6", "S1", "S2", "S3", "S4", "S5"]
N_BOOT = 2000


def load(batch: Path) -> tuple[dict, pd.DataFrame]:
    m = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for r in m["rows"]:
        if "candidate_id" not in r:
            rows.append({"face": r["face"], "candidate_id": None, "ok": False, "reason": r.get("reason")})
            continue
        d = r.get("requested_design") or {}
        p = d.get("params", {})
        a = (r.get("applied_design") or {}).get("params", {})
        rows.append({
            "face": r["face"], "candidate_id": r["candidate_id"], "slot": r.get("slot"),
            "kind": r.get("kind"), "attempt": r.get("attempt"), "ok": r.get("ok", False),
            "accepted": r.get("accepted", False), "reason": r.get("reason"),
            "gate_fails": ",".join(r.get("gate_fails") or []),
            "latency_s": r["latencyMs"] / 1000 if r.get("latencyMs") else np.nan,
            "technique": d.get("technique"), "pigment": d.get("pigment"), "shape": p.get("shape"),
            **{k: p.get(k) for k in PARAMS},
            "applied_match": all(a.get(s, {}).get(k) == p.get(k) for s in ("left", "right")
                                 for k in p) if a else None,
            **{f"q_{k}": (r.get("quality") or {}).get(k) for k in QUALITY},
            "warn": (r.get("quality") or {}).get("warn"),
            "warnings": "|".join((r.get("quality") or {}).get("warnings") or []),
            "preservationPct": (r.get("quality") or {}).get("preservationPct"),
            "order": len(rows),
        })
    return m, pd.DataFrame(rows)


# ---------------------------------------------------------------- H2-1 수율
def yield_table(att: pd.DataFrame, n_planned: int) -> dict:
    rendered = att[att.ok]
    first = rendered[rendered.attempt == 1]
    acc = rendered[rendered.accepted]
    tries = rendered.groupby("candidate_id").attempt.max()
    infra = att[(~att.ok) & att.candidate_id.notna()]
    rejected_faces = sorted(att[att.reason.fillna("").str.startswith("analysis_rejected")].face)
    excluded = sorted(set(tries[tries >= 3].index) - set(acc.candidate_id))
    pending = n_planned - acc.candidate_id.nunique() - len(excluded)
    return {
        "planned": n_planned, "rendered_attempts": len(rendered), "infra_errors": len(infra),
        "first_attempts": len(first), "first_pass": int(first.accepted.sum()),
        "first_pass_rate": float(first.accepted.mean()) if len(first) else np.nan,
        "accepted": int(acc.candidate_id.nunique()), "excluded": excluded,
        "excluded_rate": len(excluded) / n_planned, "pending": int(pending),
        "rejected_faces": rejected_faces,
        "attempt_hist": {int(k): int(v) for k, v in acc.attempt.value_counts().sort_index().items()},
        "gate_fail_reasons": rendered[~rendered.accepted].gate_fails.value_counts().to_dict(),
        "warn_accepted": int(acc.warn.fillna(False).astype(bool).sum()),
        "warn_kinds": acc[acc.warn.fillna(False).astype(bool)].warnings.value_counts().to_dict(),
        "latency_median_s": float(rendered.latency_s.median()),
        "latency_iqr_s": [float(rendered.latency_s.quantile(.25)), float(rendered.latency_s.quantile(.75))],
        "applied_mismatch": int((acc.applied_match == False).sum()),
    }


def first_pass_by(first: pd.DataFrame) -> pd.DataFrame:
    out = []
    for col in ("kind", "shape", "technique", "pigment"):
        g = first.groupby(col).accepted.agg(["size", "mean"]).reset_index()
        g.insert(0, "factor", col)
        out.append(g.rename(columns={col: "level", "size": "n", "mean": "pass_rate"}))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- H2-2 원본 보존 (독립 재검사)
def preservation(batch: Path, acc: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    rois = {r["candidate_id"]: r["roiRect"] for r in manifest["rows"]
            if r.get("accepted") and "roiRect" in r}
    rows = []
    befores: dict[str, np.ndarray] = {}
    for _, r in acc.iterrows():
        f = r.face
        if f not in befores:
            befores[f] = np.asarray(load_rgb(batch / f"{f}_before.png")).astype(np.int16)
        b = befores[f]
        a = np.asarray(load_rgb(batch / f"{r.candidate_id}.png")).astype(np.int16)
        roi = rois[r.candidate_id]
        inside = np.zeros(b.shape[:2], bool)
        inside[roi["y"]:roi["y"] + roi["height"], roi["x"]:roi["x"] + roi["width"]] = True
        diff = np.abs(a - b).max(axis=2) > 0
        rows.append({"candidate_id": r.candidate_id, "same_size": a.shape == b.shape,
                     "outside_changed_px": int(diff[~inside].sum()),
                     "inside_changed_pct": float(diff[inside].mean() * 100),
                     "roi_pct_of_image": float(inside.mean() * 100)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 특성 측정
def measure(batch: Path, acc: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    polys = {r["candidate_id"]: (r["polygons"], r["imageSize"]) for r in manifest["rows"]
             if r.get("accepted")}
    parser = FaceParser()
    rows = []
    with LandmarkDetector() as det:
        for _, r in acc.iterrows():
            rgb = load_rgb(batch / f"{r.candidate_id}.png")
            feats, lm, labels = extract(rgb, det, parser)
            if lm is None:
                rows.append({"candidate_id": r.candidate_id, "detected": False})
                continue
            feats.update(shape_color_features(rgb, lm, labels, feats))
            poly, size = polys[r.candidate_id]
            rows.append({"candidate_id": r.candidate_id, "detected": True,
                         "seg_status_L": feats["seg_status_L"], "seg_status_R": feats["seg_status_R"],
                         **{k: feats.get(k, np.nan) for k in SHAPE + COLOR},
                         **rec34.target_features(poly, lm, (size["width"], size["height"]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 공통: 얼굴 중심화 순위상관 + 얼굴 단위 부트스트랩
def centered(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] - df.groupby("face")[col].transform("mean")


def centered_rho(df: pd.DataFrame, x: str, y: str, n_boot: int = N_BOOT) -> dict:
    d = df[["face", x, y]].dropna()
    cx, cy = centered(d, x), centered(d, y)
    if cx.nunique() < 2 or cy.nunique() < 2:  # 값이 하나뿐이면 상관이 정의되지 않는다 (예: SSIM 전부 1)
        return {"x": x, "y": y, "n": len(d), "faces": d.face.nunique(), "rho": np.nan, "ci_low": np.nan,
                "ci_high": np.nan, "constant": True}
    rho = float(spearmanr(cx, cy).statistic)
    rng = np.random.default_rng(SEED)
    faces = d.face.unique()
    idx = {f: np.flatnonzero(d.face.to_numpy() == f) for f in faces}
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[f] for f in rng.choice(faces, len(faces))])
        boots.append(spearmanr(cx.to_numpy()[pick], cy.to_numpy()[pick]).statistic)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"x": x, "y": y, "n": len(d), "faces": len(faces), "rho": rho, "ci_low": float(lo),
            "ci_high": float(hi), "constant": False}


# ---------------------------------------------------------------- H2-3 품질 ⟂ 디자인
def quality_vs_design(first: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sampled = first[first.kind == "sampled"]
    cont = pd.DataFrame([centered_rho(sampled, p, f"q_{q}") for q in QUALITY for p in PARAMS])
    cat = []
    anchors = first[first.slot.isin(["A1", "A2", "A3", "A4", "A5"])]
    for q in QUALITY:
        for name, df, col in (("shape(A1~A5)", anchors, "shape"), ("technique(S)", sampled, "technique"),
                              ("pigment(S)", sampled, "pigment")):
            d = df.assign(c=centered(df, f"q_{q}")).dropna(subset=["c"])
            groups = [g.c.to_numpy() for _, g in d.groupby(col) if len(g) >= 3]
            if len(groups) < 2 or d.c.nunique() < 2:
                continue
            h = kruskal(*groups)
            means = d.groupby(col)[f"q_{q}"].mean().round(3).to_dict()
            cat.append({"metric": q, "factor": name, "H": float(h.statistic), "p": float(h.pvalue),
                        "means": means})
    return cont, pd.DataFrame(cat)


# ---------------------------------------------------------------- H2-4 디자인 충실도
def fidelity(df: pd.DataFrame) -> pd.DataFrame:
    s = df[df.kind == "sampled"]
    rows = []
    for p, k in PRIMARY.items():
        rows.append({"param": p, "source": "target", **centered_rho(s, p, f"target_{k}")})
        rows.append({"param": p, "source": "measured", **centered_rho(s, p, k)})
    return pd.DataFrame(rows)


def anchor_split(df: pd.DataFrame) -> pd.DataFrame:
    """공통 형태 5종(A1~A5): 측정 특성 분산 중 얼굴 / 형태 / 나머지 비율.
    5종이 모두 측정된 얼굴만 쓴다 (03-4 함수는 빈 조건 열을 버리므로 여기서는 빈 얼굴 행을 버린다)."""
    a = df[df.slot.isin(["A1", "A2", "A3", "A4", "A5"])]
    rows = []
    for k in SHAPE + COLOR:
        d = a.pivot_table(index="face", columns="slot", values=k).dropna(axis=0)
        g = d.to_numpy().mean()
        ss_tot = ((d - g) ** 2).to_numpy().sum()
        ss_face = d.shape[1] * ((d.mean(axis=1) - g) ** 2).sum()
        ss_cond = d.shape[0] * ((d.mean(axis=0) - g) ** 2).sum()
        rows.append({"feature": k, "faces": d.shape[0], "conditions": d.shape[1],
                     "share_face": ss_face / ss_tot, "share_design": ss_cond / ss_tot,
                     "share_residual": 1 - (ss_face + ss_cond) / ss_tot})
    return pd.DataFrame(rows)


def technique_contrast(df: pd.DataFrame) -> pd.DataFrame:
    """A1(파우더) vs A6(마이크로블레이딩): 같은 형태·파라미터에서 기법만 다르다."""
    w = {k: df[df.slot == s].set_index("face") for k, s in (("p", "A1"), ("m", "A6"))}
    rows = []
    for k in SHAPE + COLOR:
        d = (w["m"][k] - w["p"][k]).dropna()
        sd = df[df.slot.isin(DESIGN_SLOTS)].groupby("face")[k].std().mean()
        rows.append({"feature": k, "n": len(d), "mean_diff": float(d.mean()),
                     "diff_over_design_sd": float(d.mean() / sd) if sd else np.nan,
                     "same_sign": int(max((d > 0).sum(), (d < 0).sum()))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- H2-5 렌더 잡음
def render_noise(df: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    a, r = df[df.slot == "A1"].set_index("face"), df[df.slot == "A1r"].set_index("face")
    design = df[df.slot.isin(DESIGN_SLOTS)]
    rows = []
    for k in SHAPE + COLOR:
        d = (r[k] - a[k]).dropna()
        noise_sd = float(d.std(ddof=1) / np.sqrt(2)) if len(d) > 1 else np.nan
        design_sd = float(design.groupby("face")[k].std().mean())
        rows.append({"feature": k, "source": "measured", "pairs": len(d), "noise_sd": noise_sd,
                     "design_sd": design_sd, "ratio": noise_sd / design_sd if design_sd else np.nan,
                     "primary": k in PRIMARY.values()})
    qa, qr = q[q.slot == "A1"].set_index("face"), q[q.slot == "A1r"].set_index("face")
    qd = q[q.slot.isin(DESIGN_SLOTS)]
    for k in QUALITY:
        c = f"q_{k}"
        d = (qr[c] - qa[c]).dropna()
        design_sd = float(qd.groupby("face")[c].std().mean())
        noise_sd = float(d.std(ddof=1) / np.sqrt(2)) if len(d) > 1 else np.nan
        rows.append({"feature": k, "source": "quality", "pairs": len(d), "noise_sd": noise_sd,
                     "design_sd": design_sd, "ratio": noise_sd / design_sd if design_sd else np.nan,
                     "primary": False})
    return pd.DataFrame(rows)


def drift(rendered: pd.DataFrame) -> pd.DataFrame:
    """렌더 순서(시간)와 품질 지표의 순위상관 — 배치 도중 생성 모델·프록시 변화 점검.
    얼굴을 차례로 렌더하므로 순서는 얼굴과 겹친다. 얼굴 안에서 중심화한 값도 함께 본다
    (얼굴 안 순서는 무작위)."""
    rows = []
    for q in GATE_METRICS:
        c = f"q_{q}"
        if rendered[c].nunique() < 2:
            rows.append({"metric": q, "rho_vs_order": np.nan, "rho_within_face": np.nan})
            continue
        rows.append({"metric": q, "rho_vs_order": float(spearmanr(rendered.order, rendered[c]).statistic),
                     "rho_within_face": float(spearmanr(centered(rendered, "order"),
                                                        centered(rendered, c)).statistic)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 그림
def sheet(batch: Path, manifest: dict, face: str, out: Path, font_path: str | None) -> None:
    """한 인물의 원본 + 디자인 11종 + A1 재렌더를 눈썹 부위만 잘라 격자로 (책 그림, 가상 인물)."""
    from PIL import Image, ImageDraw, ImageFont

    rows = {r["slot"]: r for r in manifest["rows"] if r.get("accepted") and r["face"] == face}
    pts = np.array([[p["x"], p["y"]] for r in rows.values() for s in ("left", "right")
                    for p in r["polygons"][s]])
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    px, py = (x1 - x0) * 0.08, (y1 - y0) * 0.6
    box = (int(x0 - px), int(y0 - py), int(x1 + px), int(y1 + py * 1.6))
    names = ["before", *[s for s in [*DESIGN_SLOTS, "A1r"] if s in rows]]
    label = {"before": "원본", "A1r": "A1 재렌더"}
    tw, cap, cols = 360, 30, 4
    th = int(tw * (box[3] - box[1]) / (box[2] - box[0]))
    font = ImageFont.truetype(font_path, 17) if font_path else ImageFont.load_default()
    nrows = (len(names) + cols - 1) // cols
    img = Image.new("RGB", (tw * cols, (th + cap) * nrows), "white")
    draw = ImageDraw.Draw(img)
    for i, n in enumerate(names):
        src = batch / (f"{face}_before.png" if n == "before" else f"{face}_{n}.png")
        tile = Image.open(src).convert("RGB").crop(box).resize((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + cap)
        img.paste(tile, (x, y))
        if n in label:
            txt = label[n]
        else:
            d = rows[n]["requested_design"]
            txt = f"{n} {KO[d['params']['shape']]} · {KO[d['technique']]}"
        draw.text((x + tw // 2, y + th + cap // 2), txt, fill=(30, 30, 30), font=font, anchor="mm")
    img.save(out, quality=88)


HYP = {"H2-1": "1차 통과율 ≥ 0.95 그리고 최종 제외율 ≤ 0.01",
       "H2-2": "편집 영역 밖 변경 픽셀 0 (채택 렌더 전부)",
       "H2-3": "Gate·경고 지표(시술 ΔE, 주변 ΔE, 비시술 SSIM) × 파라미터 4개 모두 |ρ| < 0.3",
       "H2-4": "파라미터 4개 모두 측정 주 특성과 ρ ≥ 0.5",
       "H2-5": "주 형태 특성 4개 모두 잡음 SD / 디자인 SD < 0.5"}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path, default=None)
    ap.add_argument("--figure-face", default=None)
    ap.add_argument("--font", default=None)
    args = ap.parse_args()
    batch = args.batch or max((DATA_DIR / "renders").glob("05_2_*"))
    manifest, att = load(batch)
    faces = manifest["faces"]
    n_planned = len(faces) * (len(DESIGN_SLOTS) + 1)

    run_dir = start_run(
        "05_2_render_check",
        models={"platform_commit": manifest["platform"]["commit"],
                "platform_dirty": manifest["platform"]["dirty"],
                "prompt_sha256": manifest["platform"]["prompt_sha256"],
                "image_model": manifest["image_model"], "render_batch": batch.name},
        data={"faces": len(faces), "planned": n_planned, "rows": len(att)},
        params={"rules": manifest["rules"], "hypotheses": HYP, "n_boot": N_BOOT, "seed": SEED},
    )
    att.to_csv(run_dir / "attempts.csv", index=False, encoding="utf-8-sig")
    rendered = att[att.ok]
    first = rendered[rendered.attempt == 1]
    acc = rendered[rendered.accepted].drop_duplicates("candidate_id")

    y = yield_table(att, n_planned)
    fp = first_pass_by(first)
    fp.to_csv(run_dir / "first_pass_by.csv", index=False, encoding="utf-8-sig")
    pres = preservation(batch, acc, manifest)
    pres.to_csv(run_dir / "preservation.csv", index=False, encoding="utf-8-sig")
    qc, qk = quality_vs_design(first)
    qc.to_csv(run_dir / "quality_vs_params.csv", index=False, encoding="utf-8-sig")
    qk.to_csv(run_dir / "quality_vs_categories.csv", index=False, encoding="utf-8-sig")
    dr = drift(rendered)

    feats = measure(batch, acc, manifest)
    df = acc.merge(feats, on="candidate_id")
    df.to_csv(run_dir / "renders.csv", index=False, encoding="utf-8-sig")
    clear = df[(df.detected == True) & (df.seg_status_L == "clear") & (df.seg_status_R == "clear")]
    rec = rec34.recovery(clear)
    rec.to_csv(run_dir / "recovery.csv", index=False, encoding="utf-8-sig")
    fid = fidelity(clear)
    fid.to_csv(run_dir / "fidelity.csv", index=False, encoding="utf-8-sig")
    asplit = anchor_split(clear)
    asplit.to_csv(run_dir / "anchor_variance_split.csv", index=False, encoding="utf-8-sig")
    tech = technique_contrast(clear)
    tech.to_csv(run_dir / "technique_contrast.csv", index=False, encoding="utf-8-sig")
    noise = render_noise(clear, acc)
    noise.to_csv(run_dir / "render_noise.csv", index=False, encoding="utf-8-sig")
    pig = acc[acc.kind == "sampled"].groupby("pigment").q_pigmentDeltaE.describe()[["count", "mean", "50%"]]
    if args.figure_face:
        sheet(batch, manifest, args.figure_face, run_dir / f"designs_{args.figure_face}.jpg", args.font)

    gm = qc[qc.y.isin([f"q_{q}" for q in GATE_METRICS])]
    prim = noise[noise.primary]
    meas = fid[fid.source == "measured"]
    verdict = {
        "H2-1": bool(y["first_pass_rate"] >= 0.95 and y["excluded_rate"] <= 0.01),
        "H2-2": bool((pres.outside_changed_px == 0).all() and pres.same_size.all()),
        "H2-3": bool(((gm.rho.abs() < 0.3) | gm.constant).all()),
        "H2-4": bool((meas.rho >= 0.5).all()),
        "H2-5": bool((prim.ratio < 0.5).all()),
    }
    finish_run(run_dir, {
        "yield": y, "first_pass_by": fp.round(4).to_dict(orient="records"),
        "preservation": {"n": len(pres), "outside_changed_px_max": int(pres.outside_changed_px.max()),
                         "renders_with_outside_change": int((pres.outside_changed_px > 0).sum()),
                         "inside_changed_pct_median": float(pres.inside_changed_pct.median()),
                         "roi_pct_median": float(pres.roi_pct_of_image.median()),
                         "platform_preservation_min": float(acc.preservationPct.min())},
        "quality_vs_params": qc.round(4).to_dict(orient="records"),
        "quality_vs_categories": json.loads(qk.to_json(orient="records", double_precision=4)),
        "drift": dr.round(4).to_dict(orient="records"),
        "measured": {"accepted": len(acc), "detected": int(feats.detected.sum()), "both_clear": len(clear),
                     "not_clear_by_face": df[~df.candidate_id.isin(clear.candidate_id)].face.value_counts().to_dict(),
                     "seg_status": (df.seg_status_L.fillna("na") + "/" + df.seg_status_R.fillna("na"))
                     .value_counts().to_dict()},
        "recovery": rec.round(4).to_dict(orient="records"),
        "fidelity": fid.round(4).to_dict(orient="records"),
        "anchor_variance_split": asplit.round(4).to_dict(orient="records"),
        "technique_contrast": tech.round(4).to_dict(orient="records"),
        "render_noise": noise.round(4).to_dict(orient="records"),
        "pigment_delta_e": json.loads(pig.to_json(orient="index", double_precision=3)),
        "verdict": verdict,
    })

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("수율:", json.dumps(y, ensure_ascii=False, default=str))
    print(fp.round(3).to_string(index=False))
    print(f"원본 보존(독립 재검사): {len(pres)}장, 밖 변경 픽셀 최대 {pres.outside_changed_px.max()}, "
          f"ROI 안 변경 중앙값 {pres.inside_changed_pct.median():.1f}%, ROI 면적 중앙값 {pres.roi_pct_of_image.median():.1f}%")
    print("품질 × 파라미터 (얼굴 중심화 ρ, S 디자인 1차 시도)")
    print(qc.pivot(index="y", columns="x", values="rho").round(3).to_string())
    print(qk.round(4).to_string(index=False))
    print(dr.round(3).to_string(index=False))
    print(f"측정: 채택 {len(acc)}, 검출 {int(feats.detected.sum())}, 양쪽 clear {len(clear)}")
    print(rec[["feature", "n", "icc_a1", "icc_ci_low", "icc_ci_high", "spearman", "mean_bias"]].round(3)
          .to_string(index=False))
    print(fid.round(3).to_string(index=False))
    print(asplit.round(3).to_string(index=False))
    print(tech.round(3).to_string(index=False))
    print(noise.round(3).to_string(index=False))
    print(pig.round(2).to_string())
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
