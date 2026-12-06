"""09-1 입술 스타일 평가: 눈썹에서 만든 측정·VLM 평가 방법이 입술에서도 작동하는가.

입력: 09_render_batch.py --domain lip 렌더 배치 (합성 인물 30명 × 원본 1 + 후보 11 + L1 재렌더)
- 측정 : 원본에서 잡은 입술 영역(얼굴 파서 라벨 11·12)의 Lab, 원본 대비 ΔE00 (domain_measure)
- VLM  : lip_abs_v1 (속성 5 + 이미지 자연스러움 + 어울림 1~7), gpt-6.1-terra·sol × 3회, 순서 무작위
         Gate를 통과한 후보만 보낸다. 합성 인물 이미지만 보낸다.

    uv sync --extra features
    uv run python experiments/ch09_transfer/09_1_lip.py [--batch data/renders/09_lip_...] [--workers 8]
    uv run python experiments/ch09_transfer/09_1_lip.py --resume results/<폴더>    # 실패 건만 다시
    uv run python experiments/ch09_transfer/09_1_lip.py --analyze results/<폴더>   # 분석만

가설 (실행 전에 고정, 08-2 눈썹과 같은 기준)
- H9-1a 속성 타당성: 얼굴 안 Spearman(VLM depth, 측정 ΔE00) ≥ 0.5, (VLM warmth, 측정 색상각) ≥ 0.5 (두 모델)
- H9-1b 반복 신뢰도: 얼굴 평균을 뺀 어울림의 반복 ICC(A,1) ≥ 0.5 (두 모델)
- H9-1c 렌더 잡음: L1·L1r 렌더 잡음 SD ≤ 0.5 × 얼굴 안 디자인 간 SD (측정 ΔE00, VLM 두 모델)
- H9-1d 모델 간 일치: 두 VLM 어울림(3회 평균)의 얼굴 안 Spearman ≥ 0.5
- H9-1e 화질 후광: 얼굴 안 Spearman(어울림, 이미지 자연스러움) < 0.5 (두 모델)
탐색 (가설 아님): 어울림과 측정 강도·색상각의 관계, 피부 색상각에 따라 색상각 선호가 달라지는가, 원본 순위
사후 탐색 (H9-1a 기각 뒤 추가): VLM 진하기와 측정 명도(-L*)·채도, 자연스러움과 ΔE00
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import domain_eval as de
from aesthetic_intel import domains as dm
from aesthetic_intel import engine as en
from aesthetic_intel.config import DATA_DIR
from aesthetic_intel.records import finish_run, start_run

DOMAIN = "lip"
HYPOTHESES = {
    "H9-1a": "얼굴 안 Spearman(VLM depth, 측정 ΔE00) ≥ 0.5 그리고 (VLM warmth, 측정 색상각) ≥ 0.5 (두 모델)",
    "H9-1b": "얼굴 평균을 뺀 VLM 어울림의 반복 ICC(A,1) ≥ 0.5 (두 모델)",
    "H9-1c": "L1·L1r 렌더 잡음 SD ≤ 0.5 × 얼굴 안 디자인 간 SD (측정 ΔE00, VLM 두 모델)",
    "H9-1d": "두 VLM 어울림의 얼굴 안 Spearman ≥ 0.5",
    "H9-1e": "얼굴 안 Spearman(VLM 어울림, 이미지 자연스러움) < 0.5 (두 모델)",
}


def skin_hue() -> pd.Series:
    F = en.face_table()
    return pd.Series(np.degrees(np.arctan2(F.skin_b, F.skin_a)), index=F.index, name="skin_h")


def analyze(run_dir: Path, batch: Path) -> dict:
    from aesthetic_intel.domain_measure import measure_batch

    imgs, info = de.batch_images(batch)
    mpath = run_dir / "measures.csv"
    if mpath.exists():
        M = pd.read_csv(mpath).set_index("id")
    else:
        M = measure_batch(DOMAIN, imgs)
        M.to_csv(mpath, encoding="utf-8-sig")
    v = de.ratings(run_dir, DOMAIN)
    v.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    raw = de.raw_calls(run_dir)
    faces = sorted({c.split("_")[0] for c in imgs})
    P = de.batch_specs(batch)
    attrs = list(dm.DOMAIN_ATTRIBUTES[DOMAIN])
    vm = {m: v[v.model == m].groupby(["face", "image"])[[*attrs, "image_quality", "fit"]].mean()
          .rename_axis(["face", "cid"]) for m in de.MODELS}
    cidx = de.mi(pd.Series(0, index=[c for c in imgs if not c.endswith("r")])).index  # 원본 + 채택 후보
    rend = cidx[~cidx.get_level_values(1).str.endswith("_before")]
    dE, hue = de.mi(M.lip_dE), de.mi(M.lip_h)

    rel = {m: de.within_icc(v[(v.model == m) & ~v.image.str.endswith("r")]) for m in de.MODELS}
    design = [c for c in P.index if not c.endswith("r")]
    noise = [de.render_noise(dE, "L1", "measured_dE", design)]
    for m in de.MODELS:
        r = de.render_noise(vm[m].fit, "L1", f"V:{m}", design)
        r["repeat_only_sd"] = rel[m]["rep_sd"] / np.sqrt(3)
        noise.append(r)
    pd.DataFrame(noise).to_csv(run_dir / "render_noise.csv", index=False, encoding="utf-8-sig")
    pix = {}
    for f in faces:
        a, b = batch / f"{f}_L1.png", batch / f"{f}_L1r.png"
        if a.exists() and b.exists():
            pix[f] = a.read_bytes() == b.read_bytes()

    rho = {}
    for m in de.MODELS:
        f = vm[m].reindex(rend)
        rho[f"V:{m}.depth~dE"] = de.within_rho(f.depth, dE.reindex(rend))
        rho[f"V:{m}.warmth~hue"] = de.within_rho(f.warmth, hue.reindex(rend))
        rho[f"V:{m}.vividness~chroma"] = de.within_rho(f.vividness, de.mi(M.lip_C).reindex(rend))
        rho[f"V:{m}.coverage~cover"] = de.within_rho(f.coverage, de.mi(M.lip_cover).reindex(rend))
        fc = vm[m].reindex(cidx)
        rho[f"V:{m}~image_quality"] = de.within_rho(fc.fit, fc.image_quality)
        rho[f"V:{m}~dE"] = de.within_rho(fc.fit, dE.reindex(cidx))
        rho[f"V:{m}~hue(renders)"] = de.within_rho(f.fit, hue.reindex(rend))
    posthoc = {}  # 사후 탐색 (가설 확정 뒤, H9-1a 기각을 보고 추가): 진하기가 어떤 측정값을 따르는가
    for m in de.MODELS:
        f = vm[m].reindex(rend)
        posthoc[f"V:{m}.depth~-L"] = de.within_rho(f.depth, -de.mi(M.lip_L).reindex(rend))
        posthoc[f"V:{m}.depth~chroma"] = de.within_rho(f.depth, de.mi(M.lip_C).reindex(rend))
        posthoc[f"V:{m}.image_quality~dE"] = de.within_rho(f.image_quality, dE.reindex(rend))
    rho["terra~sol"] = de.within_rho(vm[de.MODELS[0]].fit.reindex(cidx), vm[de.MODELS[1]].fit.reindex(cidx))
    pd.DataFrame([{"pair": k, **val} for k, val in rho.items()]).to_csv(run_dir / "within_rho.csv", index=False,
                                                                       encoding="utf-8-sig")
    # 탐색: 얼굴마다 (어울림 ~ 입술 색상각) Spearman → 피부 색상각과의 관계
    sh = skin_hue()
    tone = {}
    for m in de.MODELS:
        f = vm[m].reindex(rend)
        per = {}
        for face in faces:
            x = f.fit.xs(face, level="face")
            y = hue.reindex(rend).xs(face, level="face")
            ok = x.notna() & y.notna()
            if ok.sum() >= 5 and x[ok].nunique() > 1:
                per[face] = stats.spearmanr(x[ok], y[ok]).statistic
        s = pd.Series(per)
        r = stats.spearmanr(s, sh.reindex(s.index))
        tone[m] = {"faces": len(s), "slope_mean": float(s.mean()), "slope_sd": float(s.std(ddof=1)),
                   "rho_with_skin_hue": float(r.statistic), "p": float(r.pvalue)}
    # 설계 변수별 어울림 평균 (얼굴 평균을 뺀 값, 두 모델 평균)
    fit2 = de.centered(pd.concat([vm[m].fit for m in de.MODELS], axis=1).mean(axis=1)).reindex(rend)
    d = P.reindex(rend.get_level_values(1)).assign(fit_c=fit2.to_numpy())
    by = {k: d.groupby(k).fit_c.agg(["mean", "count"]).round(3).reset_index().to_dict("records")
          for k in ["technique", "tone", "depth"]}
    before = {m: de.before_stats(vm[m].fit.reindex(cidx)) for m in de.MODELS}
    qual = {m: {"before_mean": float(vm[m].image_quality.reindex(cidx)[~cidx.isin(rend)].mean()),
                "render_mean": float(vm[m].image_quality.reindex(rend).mean()),
                "render_le2": int((vm[m].image_quality.reindex(rend) <= 2).sum())} for m in de.MODELS}
    h = {
        "H9-1a": all(rho[f"V:{m}.depth~dE"]["rho"] >= 0.5 and rho[f"V:{m}.warmth~hue"]["rho"] >= 0.5
                     for m in de.MODELS),
        "H9-1b": all(rel[m]["icc_within"] >= 0.5 for m in de.MODELS),
        "H9-1c": all(r["ratio"] <= 0.5 for r in noise),
        "H9-1d": rho["terra~sol"]["rho"] >= 0.5,
        "H9-1e": all(rho[f"V:{m}~image_quality"]["rho"] < 0.5 for m in de.MODELS),
    }
    expected = len(de.MODELS) * len(imgs) * de.REPEATS
    return {"render": info, "pixel_identical_L1_L1r": {"pairs": len(pix), "identical": int(sum(pix.values()))},
            "images": len(imgs), "n_ratings": len(v), "expected": expected, "missing_final": expected - len(v),
            "calls": len(raw), "failed_calls": int((~raw.ok.astype(bool)).sum()),
            "model_ids": sorted(raw.model_id.dropna().unique().tolist()),
            "measure": {"lip_dE_render_median": float(M.lip_dE.reindex(rend.get_level_values(1)).median()),
                        "lip_dE_before_max": float(M.lip_dE.reindex(cidx.get_level_values(1)[~cidx.isin(rend)]).max())},
            "reliability": rel, "render_noise": noise, "within_rho": rho, "posthoc": posthoc, "tone_interaction": tone,
            "fit_by_design": by, "before": before, "quality": qual, "cost": de.cost(raw),
            "hypotheses": {k: {"claim": HYPOTHESES[k], "supported": bool(val)} for k, val in h.items()}}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path)
    a = ap.parse_args()
    if a.analyze or a.resume:
        run_dir = a.analyze or a.resume
        batch = DATA_DIR / "renders" / json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["data"]["render_batch"]
    else:
        batch = a.batch or de.latest_batch(DOMAIN)
    imgs, info = de.batch_images(batch)
    if not (a.analyze or a.resume):
        run_dir = start_run(
            "09_1_lip", models={"vlm": de.MODELS},
            data={"render_batch": batch.name, "platform_commit": info["platform_commit"], "images": len(imgs)},
            params={"repeats": de.REPEATS, "detail": de.DETAIL, "prompt_version": dm.DOMAIN_PROMPT_VERSION[DOMAIN],
                    "prompt_sha": dm.domain_prompt_sha256(DOMAIN), "library": dm.LIBRARY_VERSION,
                    "prices_usd_per_1m": de.PRICES, "price_date": de.PRICE_DATE, "hypotheses": HYPOTHESES})
    if not a.analyze:
        de.collect(run_dir, DOMAIN, imgs, a.workers)
    summary = analyze(run_dir, batch)
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary["hypotheses"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
