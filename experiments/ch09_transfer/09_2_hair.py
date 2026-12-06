"""09-2 헤어스타일 평가: 형태가 크게 바뀌는 생성형 렌더에서도 같은 방법이 작동하는가.

입력: 09_render_batch.py --domain hair 렌더 배치
- 컬러 HC1~HC7 : 플랫폼 local 리컬러 (결정적), 30명 전부
- 스타일 HS1~HS4 + HS1r: 플랫폼 ai-edit (이미지 생성 모델), Gate 통과까지 최대 3회
  규칙 변경: 8명(시도 97회)에서 Gate 통과 3회(3%), 실패는 모두 얼굴 보호 영역 SSIM < 0.90이어서
  나머지 얼굴은 스타일을 렌더하지 않았다 (manifest deviations에 기록)

평가 세트 (VLM 실행 전에 정함)
- 본 세트   : 원본 + 컬러 렌더 (Gate 통과). 08-2·09-1과 같은 분석
- 진단 세트 : 스타일 시도 전부 (Gate 통과·실패 모두, 추천 후보가 아니다). 같은 디자인의 반복 시도로 렌더 잡음을 재고,
              VLM이 얼굴 변형(Gate 실패)을 알아채는지 본다
- 측정 : 이미지마다 머리카락 영역(얼굴 파서 라벨 13)을 다시 잡아 색·면적·길이·폭·앞머리 (domain_measure)
- VLM  : hair_abs_v1 (속성 5 + 이미지 자연스러움 + 어울림 1~7), gpt-6.1-terra·sol × 3회. 합성 인물만 보낸다

    uv sync --extra features
    uv run python experiments/ch09_transfer/09_2_hair.py [--batch data/renders/09_hair_...] [--workers 8]
    uv run python experiments/ch09_transfer/09_2_hair.py --resume results/<폴더>
    uv run python experiments/ch09_transfer/09_2_hair.py --analyze results/<폴더>

가설 (스타일 렌더 중단 뒤, VLM 실행 전에 고정)
- H9-2a 속성 타당성: 얼굴 안 Spearman(VLM lightness, 측정 명도) ≥ 0.5 (본 세트),
        (VLM length, 측정 길이) ≥ 0.5 (진단 세트 + 원본) (두 모델)
- H9-2b 반복 신뢰도: 얼굴 평균을 뺀 어울림의 반복 ICC(A,1) ≥ 0.5 (본 세트, 두 모델)
- H9-2c 스타일 렌더 잡음: 같은 디자인 시도 간 SD ≤ 0.5 × 얼굴 안 디자인 간 SD (진단 세트, 측정 면적, VLM 두 모델)
- H9-2d 모델 간 일치: 두 VLM 어울림(3회 평균)의 얼굴 안 Spearman ≥ 0.5 (본 세트)
- H9-2e 화질 후광: 얼굴 안 Spearman(어울림, 이미지 자연스러움) < 0.5 (본 세트, 두 모델)
- H9-2f 변형 감지: 얼굴 안 Spearman(VLM 이미지 자연스러움, 얼굴 보호 영역 SSIM) ≥ 0.3 (진단 세트, 두 모델)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aesthetic_intel import domain_eval as de
from aesthetic_intel import domains as dm
from aesthetic_intel.config import DATA_DIR
from aesthetic_intel.records import finish_run, start_run

DOMAIN = "hair"
HYPOTHESES = {
    "H9-2a": "얼굴 안 Spearman(VLM lightness, 측정 명도) ≥ 0.5 (본 세트) 그리고 (VLM length, 측정 길이) ≥ 0.5 "
             "(진단 세트 + 원본) (두 모델)",
    "H9-2b": "얼굴 평균을 뺀 VLM 어울림의 반복 ICC(A,1) ≥ 0.5 (본 세트, 두 모델)",
    "H9-2c": "같은 디자인 시도 간 SD ≤ 0.5 × 얼굴 안 디자인 간 SD (진단 세트, 측정 면적, VLM 두 모델)",
    "H9-2d": "두 VLM 어울림의 얼굴 안 Spearman ≥ 0.5 (본 세트)",
    "H9-2e": "얼굴 안 Spearman(VLM 어울림, 이미지 자연스러움) < 0.5 (본 세트, 두 모델)",
    "H9-2f": "얼굴 안 Spearman(VLM 이미지 자연스러움, 얼굴 보호 영역 SSIM) ≥ 0.3 (진단 세트, 두 모델)",
}


def style_attempts(batch: Path) -> pd.DataFrame:
    """스타일 시도 전부 (Gate 판정까지 간 것). 색인: <candidate>_a<시도>."""
    m = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for r in m["rows"]:
        if r.get("kind") == "hair_style" and r.get("ok"):
            rows.append({"id": f"{r['candidate_id']}_a{r['attempt']}", "face": r["face"], "cid": r["candidate_id"],
                         "style_id": r["spec"]["style_id"], "attempt": r["attempt"], "accepted": r["accepted"],
                         "protect_ssim": r["quality"]["protectSsim"], "edit_dE": r["quality"]["editDeltaE"],
                         "wall_s": r["wall_s"], "client_ms": r["clientMs"], "path": str(batch / r["file"])})
    return pd.DataFrame(rows).set_index("id")


def eval_images(batch: Path) -> tuple[dict[str, Path], dict, pd.DataFrame]:
    imgs, info = de.batch_images(batch)
    main = {k: v for k, v in imgs.items() if "_HS" not in k}
    att = style_attempts(batch)
    diag = {k: Path(p) for k, p in att.path.items()}
    return {**main, **diag}, info, att


def render_stats(batch: Path, att: pd.DataFrame) -> dict:
    m = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    r = pd.DataFrame([x for x in m["rows"] if x.get("candidate_id")])
    col = r[r.slot.str.startswith("HC") & r.ok.astype(bool)]
    acc = att.groupby("cid").accepted.any()
    return {"deviations": m.get("deviations", []),
            "color": {"attempts": len(col), "accepted": int(col.accepted.sum()),
                      "exceptions": int((~r[r.slot.str.startswith("HC")].ok.astype(bool)).sum()),
                      "client_ms_median": float(col.clientMs.median())},
            "style": {"faces": int(att.face.nunique()), "attempts": len(att), "accepted_attempts": int(att.accepted.sum()),
                      "candidates": len(acc), "accepted_candidates": int(acc.sum()),
                      "first_attempt_pass": float(att[att.attempt == 1].accepted.mean()),
                      "protect_ssim_pct": np.percentile(att.protect_ssim, [0, 25, 50, 75, 100]).round(4).tolist(),
                      "wall_s_median": float(att.wall_s.median()), "client_ms_median": float(att.client_ms.median()),
                      "engines": sorted({f"{x['mode']}:{x['engine']}:{x['model']}" for x in m["rows"]
                                         if x.get("kind") == "hair_style" and x.get("ok")})}}


def attempt_noise(x: pd.Series, att: pd.DataFrame, name: str) -> dict:
    """같은 디자인(얼굴 × 스타일) 시도 간 SD(합동) ÷ 얼굴 안 디자인 평균 간 SD (평균)."""
    d = att.assign(x=x.reindex(att.index)).dropna(subset=["x"])
    g = d.groupby(["face", "style_id"]).x
    within = g.var(ddof=1).dropna()
    nk = g.count()[within.index] - 1
    noise = float(np.sqrt((within * nk).sum() / nk.sum()))
    between = float(g.mean().groupby(level="face").std(ddof=1).mean())
    return {"signal": name, "designs_with_repeats": len(within), "noise_sd": noise, "design_sd": between,
            "ratio": noise / between}


def analyze(run_dir: Path, batch: Path) -> dict:
    from aesthetic_intel.domain_measure import measure_batch

    imgs, info, att = eval_images(batch)
    mpath = run_dir / "measures.csv"
    if mpath.exists():
        M = pd.read_csv(mpath).set_index("id")
    else:
        M = measure_batch(DOMAIN, imgs)
        M.to_csv(mpath, encoding="utf-8-sig")
    v = de.ratings(run_dir, DOMAIN)
    v.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    raw = de.raw_calls(run_dir)
    attrs = list(dm.DOMAIN_ATTRIBUTES[DOMAIN])
    vm = {m: v[v.model == m].groupby("image")[[*attrs, "image_quality", "fit"]].mean() for m in de.MODELS}
    main = [k for k in imgs if k not in att.index]
    main_ix = de.mi(pd.Series(0, index=main)).index
    diag_faces = sorted(att.face.unique())
    diag_b = [*att.index, *[f"{f}_before" for f in diag_faces]]
    diag_ix = de.mi(pd.Series(0, index=diag_b)).index
    att_ix = de.mi(pd.Series(0, index=list(att.index))).index

    def V(m, col, ix):
        return de.mi(vm[m][col]).reindex(ix)

    def Mi(col, ix):
        return de.mi(M[col]).reindex(ix)

    rel = {m: de.within_icc(v[(v.model == m) & v.image.isin(main)]) for m in de.MODELS}
    noise = [attempt_noise(M.hair_area, att, "measured_area"), attempt_noise(M.hair_below, att, "measured_length")]
    for m in de.MODELS:
        noise.append(attempt_noise(vm[m].fit, att, f"V:{m}"))
        noise.append(attempt_noise(vm[m].image_quality, att, f"V:{m}.image_quality"))
    pd.DataFrame(noise).to_csv(run_dir / "attempt_noise.csv", index=False, encoding="utf-8-sig")
    rho = {}
    for m in de.MODELS:
        rho[f"V:{m}.lightness~L"] = de.within_rho(V(m, "lightness", main_ix), Mi("hair_L", main_ix))
        rho[f"V:{m}.warmth~hue"] = de.within_rho(V(m, "warmth", main_ix), Mi("hair_h", main_ix))
        rho[f"V:{m}~image_quality"] = de.within_rho(V(m, "fit", main_ix), V(m, "image_quality", main_ix))
        rho[f"V:{m}.length~below(diag)"] = de.within_rho(V(m, "length", diag_ix), Mi("hair_below", diag_ix))
        rho[f"V:{m}.volume~width(diag)"] = de.within_rho(V(m, "volume", diag_ix), Mi("hair_width", diag_ix))
        rho[f"V:{m}.bangs~bangs(diag)"] = de.within_rho(V(m, "bangs", diag_ix), Mi("hair_bangs", diag_ix))
        ps = de.mi(att.protect_ssim).reindex(att_ix)
        rho[f"V:{m}.image_quality~protect(diag)"] = de.within_rho(V(m, "image_quality", att_ix), ps)
        rho[f"V:{m}.fit~protect(diag)"] = de.within_rho(V(m, "fit", att_ix), ps)
        rho[f"V:{m}~image_quality(diag)"] = de.within_rho(V(m, "fit", att_ix), V(m, "image_quality", att_ix))
    rho["terra~sol"] = de.within_rho(V(de.MODELS[0], "fit", main_ix), V(de.MODELS[1], "fit", main_ix))
    rho["terra~sol(diag)"] = de.within_rho(V(de.MODELS[0], "fit", att_ix), V(de.MODELS[1], "fit", att_ix))
    pd.DataFrame([{"pair": k, **val} for k, val in rho.items()]).to_csv(run_dir / "within_rho.csv", index=False,
                                                                       encoding="utf-8-sig")
    # 진단 세트: Gate 통과/실패별 VLM 평균, 원본 대비
    diag = {}
    for m in de.MODELS:
        q = vm[m].reindex(att.index)
        b = vm[m].reindex([f"{f}_before" for f in diag_faces])
        diag[m] = {"before_quality": float(b.image_quality.mean()), "before_fit": float(b.fit.mean()),
                   "attempt_quality": float(q.image_quality.mean()), "attempt_fit": float(q.fit.mean()),
                   "quality_le2": int((q.image_quality <= 2).sum()), "attempts": len(q),
                   "pass_quality": float(q[att.accepted].image_quality.mean()),
                   "fail_quality": float(q[~att.accepted].image_quality.mean())}
    hc = [c for c in main if "_HC" in c]
    lp = de.batch_specs(batch).reindex(hc)
    fit2 = de.centered(pd.concat([V(m, "fit", main_ix) for m in de.MODELS], axis=1).mean(axis=1))
    fit2 = fit2[fit2.index.get_level_values(1).isin(hc)]
    by_color = (lp.reindex(fit2.index.get_level_values(1)).assign(fit_c=fit2.to_numpy())
                .groupby("color_id").fit_c.agg(["mean", "count"]).round(3).reset_index().to_dict("records"))
    before = {m: de.before_stats(V(m, "fit", main_ix)) for m in de.MODELS}
    qual = {m: {"before_mean": float(V(m, "image_quality", main_ix)[main_ix.get_level_values(1).str.endswith("_before")].mean()),
                "color_mean": float(vm[m].image_quality.reindex(hc).mean()),
                "color_le2": int((vm[m].image_quality.reindex(hc) <= 2).sum())} for m in de.MODELS}
    h = {
        "H9-2a": all(rho[f"V:{m}.lightness~L"]["rho"] >= 0.5 and rho[f"V:{m}.length~below(diag)"]["rho"] >= 0.5
                     for m in de.MODELS),
        "H9-2b": all(rel[m]["icc_within"] >= 0.5 for m in de.MODELS),
        "H9-2c": all(r["ratio"] <= 0.5 for r in noise if r["signal"] in ("measured_area", *[f"V:{m}" for m in de.MODELS])),
        "H9-2d": rho["terra~sol"]["rho"] >= 0.5,
        "H9-2e": all(rho[f"V:{m}~image_quality"]["rho"] < 0.5 for m in de.MODELS),
        "H9-2f": all(rho[f"V:{m}.image_quality~protect(diag)"]["rho"] >= 0.3 for m in de.MODELS),
    }
    expected = len(de.MODELS) * len(imgs) * de.REPEATS
    return {"render": info, "render_by_kind": render_stats(batch, att), "images": len(imgs),
            "main_images": len(main), "diag_images": len(att), "n_ratings": len(v), "expected": expected,
            "missing_final": expected - len(v), "calls": len(raw), "failed_calls": int((~raw.ok.astype(bool)).sum()),
            "model_ids": sorted(raw.model_id.dropna().unique().tolist()),
            "measure": {"hair_detected": int(M.hair_ok.astype(bool).sum()), "images": len(M),
                        "cut_bottom": int(M.hair_cut_bottom.fillna(False).astype(bool).sum())},
            "reliability": rel, "attempt_noise": noise, "within_rho": rho, "diag": diag, "fit_by_color": by_color,
            "before": before, "quality": qual, "cost": de.cost(raw, per_customer=8),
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
    imgs, info, att = eval_images(batch)
    if not (a.analyze or a.resume):
        run_dir = start_run(
            "09_2_hair", models={"vlm": de.MODELS},
            data={"render_batch": batch.name, "platform_commit": info["platform_commit"], "images": len(imgs),
                  "diag_images": len(att)},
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
