"""04-2 상용·오픈 VLM 비교: 형식, 반복 일관성, 지각, 분산 분해, 모델 간 일치도, 비용.

04-1과 같은 프롬프트(abs_v1)와 이미지 48장(03-4 렌더 44장 + 원본 4장)을 모델마다 3회씩 평가한다.
API 모델은 구조화 출력(strict 스키마), 로컬 모델은 스키마를 프롬프트에 붙여 JSON을 받는다.
비교 기준선으로 03-4 측정 파이프라인(MediaPipe + 얼굴 분할)의 지각 성능을 함께 계산한다.

    # 1) API 모델 수집 (실험 폴더 생성)
    uv run python experiments/ch04_vlm/04_2_model_compare.py --batch data/renders/03_4_<ID> \
        --measured results/<03-4 분석>/renders.csv --api
    # 2) 로컬 모델 수집 (같은 폴더에 이어서, GPU 필요)
    uv run python experiments/ch04_vlm/04_2_model_compare.py --batch ... --measured ... \
        --resume results/<04-2 폴더> --local [--cache-dir <모델 저장 위치>]
    # 3) 분석
    uv run python experiments/ch04_vlm/04_2_model_compare.py --measured ... --analyze results/<04-2 폴더> \
        [--prev results/<04-1 폴더>]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import brow_eval as be
from aesthetic_intel.brow_eval_stats import (
    PARAM_ATTR,
    direction,
    halo,
    perception,
    repeat_consistency,
    variance_split,
)
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import bootstrap_ci, icc_a1
from aesthetic_intel.vlm import ask_with_images, make_client

REPEATS = 3
DETAIL = "high"
API_MODELS = ["gpt-6.2-astra", "gpt-6-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-sol",
              "gpt-6.1-terra", "gpt-5.6-luna", "gpt-6-luna"]
LOCAL_NAME = "qwen3-vl-4b"
# 공식 API 표준 단가 (USD / 1M 토큰, 짧은 문맥 ≤272K). 기준일 2026-12-03, OpenAI 가격 문서
PRICES = {"gpt-6.2-astra": (8.00, 40.00), "gpt-6-astra": (10.00, 50.00),
          "gpt-6.2-sol": (2.00, 10.00), "gpt-6.1-sol": (2.00, 10.00), "gpt-6-sol": (2.00, 10.00),
          "gpt-6.1-terra": (1.00, 5.00), "gpt-5.6-luna": (0.20, 1.20), "gpt-6-luna": (0.10, 0.50)}
PRICE_DATE = "2026-12-03"
SHAPE_PARAMS = ["thickness", "length", "archHeight", "angle"]


# ---------------------------------------------------------------- 수집
def images(batch: Path) -> list[tuple[str, str, Path]]:
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    items = [(r["face"], r["condition"]) for r in manifest["rows"] if r.get("ok")]
    items += [(f, "before") for f in manifest["faces"]]
    return [(f, c, batch / f"{f}_{c}.png") for f, c in items]


def _done(log: Path) -> set:
    if not log.exists():
        return set()
    out = set()
    for line in log.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d["ok"]:
            out.add((d["model_key"], d["face"], d["condition"], d["rep"]))
    return out


def _record(rec: dict, r, text: str) -> None:
    rec.update(model=r.model, input_tokens=r.input_tokens, output_tokens=r.output_tokens,
               reasoning_tokens=r.reasoning_tokens, latency_ms=r.latency_ms, text=text)
    be.parse(text)
    rec["ok"] = True


def collect_api(run_dir: Path, batch: Path, models: list[str], workers: int) -> None:
    log = run_dir / "calls_api.jsonl"
    done = _done(log)
    # 모델을 섞어 순서를 정해 한 모델에 호출이 몰리지 않게 한다
    todo = [(m, f, c, p, r) for r in range(REPEATS) for f, c, p in images(batch) for m in models
            if (m, f, c, r) not in done]
    print(f"API 호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_client(), threading.Lock()

    def one(job) -> dict:
        m, f, c, p, rep = job
        rec = {"model_key": m, "face": f, "condition": c, "rep": rep}
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                r = ask_with_images(be.PROMPT, [p], model=m, client=client, detail=DETAIL,
                                    schema=be.SCHEMA, schema_name="brow_rating")
                _record(rec, r, r.text)
                return rec
            except Exception as e:  # noqa: BLE001 — 실패도 기록하고 한 번 재시도
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        return rec

    with ThreadPoolExecutor(workers) as ex, log.open("a", encoding="utf-8") as fh:
        futs = [ex.submit(one, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            rec = fu.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if i % 50 == 0 or not rec["ok"]:
                print(f"{i}/{len(todo)} {rec['model_key']} ok={rec['ok']} {rec.get('error', '')}",
                      flush=True)


def collect_local(run_dir: Path, batch: Path, cache_dir: str | None) -> dict:
    from aesthetic_intel.local_vlm import LocalVlm  # GPU 환경에서만 불러온다

    log = run_dir / "calls_local.jsonl"
    done = _done(log)
    from aesthetic_intel.local_vlm import QWEN3_VL_4B

    vlm = LocalVlm(QWEN3_VL_4B, cache_dir=cache_dir)
    prompt = be.prompt_with_schema()
    todo = [(f, c, p, r) for r in range(REPEATS) for f, c, p in images(batch)
            if (LOCAL_NAME, f, c, r) not in done]
    print(f"로컬 추론 {len(todo)}건, 생성 설정 {vlm.generation_config}", flush=True)
    with log.open("a", encoding="utf-8") as fh:
        for i, (f, c, p, rep) in enumerate(todo, 1):
            rec = {"model_key": LOCAL_NAME, "face": f, "condition": c, "rep": rep}
            for attempt in (1, 2):
                rec["attempt"] = attempt
                try:
                    r = vlm.ask(prompt, [p])
                    rec["raw"] = r.text[:2000]
                    _record(rec, r, be.extract_json(r.text))
                    break
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 20 == 0 or not rec["ok"]:
                print(f"{i}/{len(todo)} ok={rec['ok']} {rec.get('error', '')}", flush=True)
    import hashlib

    return {"local_model": vlm.model_id, "local_revision": vlm.revision,
            "local_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
            "hub_kernels": "off (USE_HUB_KERNELS=NO)",
            "local_generation_config": vlm.generation_config, "local_dtype": "bfloat16"}


# ---------------------------------------------------------------- 분석
def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = []
    for name in ("calls_api.jsonl", "calls_local.jsonl"):
        f = run_dir / name
        if f.exists():
            raw += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    calls = pd.DataFrame(raw)
    last = {}
    for d in raw:
        key = (d["model_key"], d["face"], d["condition"], d["rep"])
        if d["ok"] or key not in last:
            last[key] = d
    rows = [{"model_key": d["model_key"], "face": d["face"], "condition": d["condition"],
             "variant": "orig", "rep": d["rep"], **be.flat(be.parse(d["text"]))}
            for d in last.values() if d["ok"]]
    return pd.DataFrame(rows), calls


def cost_and_format(calls: pd.DataFrame, m: str) -> dict:
    c = calls[calls.model_key == m]
    ok = c[c.ok]
    jobs = c.groupby(["face", "condition", "rep"]).ok.max()
    out = {"calls": len(c), "jobs": len(jobs), "jobs_ok": int(jobs.sum()),
           "first_attempt_ok_pct": float((c.ok & (c.attempt == 1)).sum() / len(jobs) * 100),
           "latency_s": float(ok.latency_ms.median() / 1000),
           "in_tok": float(ok.input_tokens.median()), "out_tok": float(ok.output_tokens.median()),
           "reason_tok": float(ok.reasoning_tokens.median())}
    if m in PRICES:
        pin, pout = PRICES[m]
        per = (ok.input_tokens * pin + ok.output_tokens * pout) / 1e6
        out["usd_per_1k_evals"] = float(per.mean() * 1000)
    return out


def model_summary(df: pd.DataFrame, calls: pd.DataFrame, measured: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in df.model_key.unique():
        d = df[df.model_key == m]
        rep = repeat_consistency(d).set_index("var")
        dirn, _ = direction(d)
        dirn = dirn.set_index("param")
        per = perception(d, measured).set_index("attr")
        var = variance_split(d).set_index("var")
        h = halo(d)
        fits = d.fit.value_counts()
        rows.append({
            "model": m, **cost_and_format(calls, m),
            "fit_icc": rep.loc["fit", "icc"], "fit_icc_lo": rep.loc["fit", "ci_lo"],
            "fit_icc_hi": rep.loc["fit", "ci_hi"], "fit_levels": int(fits.size),
            "fit_mean": float(d.fit.mean()),
            "fit_face": var.loc["fit", "face"], "fit_design": var.loc["fit", "design"],
            "fit_inter": var.loc["fit", "interaction"], "fit_repeat": var.loc["fit", "repeat"],
            "shape_dir_16": int(sum(dirn.loc[p, "positive"] for p in SHAPE_PARAMS)),
            **{f"dir_{p}": int(dirn.loc[p, "positive"]) for p in PARAM_ATTR},
            "thick_icc": rep.loc["thickness", "icc"],
            "thick_rho": per.loc["thickness", "rho"], "thick_rho_w": per.loc["thickness", "rho_within_face"],
            "tail_rho": per.loc["tail_angle", "rho"], "tail_levels": int(d.tail_angle.nunique()),
            "halo_rho": h["rho_fit_quality"],
            "quality_render": float(d[d.condition != "before"].image_quality.mean()),
            "quality_before": float(d[d.condition == "before"].image_quality.mean()),
        })
    return pd.DataFrame(rows).set_index("model")


def cv_baseline(measured: pd.DataFrame) -> dict:
    """03-4 측정 파이프라인의 방향 일치 (형태 파라미터 4개 × 얼굴 4명 = 16)."""
    feat = {"thickness": "seg_thickness", "length": "seg_length", "archHeight": "seg_arch_height",
            "angle": "seg_angle"}
    m = measured.set_index(["face", "condition"])
    n = 0
    per = {}
    for p, col in feat.items():
        hi = m.xs(f"{p}_high", level="condition")[col]
        lo = m.xs(f"{p}_low", level="condition")[col]
        per[p] = int(((hi - lo) > 0).sum())
        n += per[p]
    return {"shape_dir_16": n, **{f"dir_{p}": v for p, v in per.items()}}


def agreement(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """모델 간 이미지별 평균 어울림의 순위상관. 얼굴 평균을 뺀 값(얼굴 안 판단)도 함께."""
    cell = df.groupby(["model_key", "face", "condition"]).fit.mean().unstack("model_key")
    within = cell - cell.groupby(level="face").transform("mean")
    return cell.corr(method="spearman"), within.corr(method="spearman")


def loo_consensus(cell_corr: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    """각 모델과 나머지 모델 평균(z점수) 사이의 순위상관."""
    cell = df.groupby(["model_key", "face", "condition"]).fit.mean().unstack("model_key")
    z = (cell - cell.mean()) / cell.std(ddof=0).replace(0, np.nan)
    out = {}
    for m in cell.columns:
        rest = z.drop(columns=m).mean(axis=1)
        out[m] = stats.spearmanr(cell[m], rest, nan_policy="omit").statistic
    return pd.Series(out)


def same_model_rerun(df: pd.DataFrame, prev_dir: Path, model: str) -> dict:
    """04-1(5회)과 04-2(3회)의 같은 모델 이미지별 평균 어울림 일치도."""
    prev = pd.read_csv(prev_dir / "ratings.csv")
    prev = prev[prev.variant == "orig"].groupby(["face", "condition"]).fit.mean()
    now = df[df.model_key == model].groupby(["face", "condition"]).fit.mean()
    j = pd.concat([prev, now], axis=1, keys=["prev", "now"]).dropna()
    a, b = j.prev.to_numpy(), j.now.to_numpy()
    return {"model": model, "n": len(j), "icc": icc_a1(a, b), "ci": bootstrap_ci(icc_a1, a, b),
            "mean_prev": float(a.mean()), "mean_now": float(b.mean())}


def analyze(run_dir: Path, measured_csv: Path, prev: Path | None) -> dict:
    df, calls = load(run_dir)
    df.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    measured = pd.read_csv(measured_csv)
    summ = model_summary(df, calls, measured)
    corr, corr_w = agreement(df)
    summ["fit_consensus_rho"] = loo_consensus(corr, df)
    summ.to_csv(run_dir / "models.csv", encoding="utf-8-sig")
    corr.to_csv(run_dir / "agreement.csv", encoding="utf-8-sig")
    corr_w.to_csv(run_dir / "agreement_within_face.csv", encoding="utf-8-sig")
    off = lambda c: c.where(~np.eye(len(c), dtype=bool)).stack()
    api = [m for m in summ.index if m in PRICES]
    summary = {
        "cv_baseline": cv_baseline(measured),
        "pair_rho_median": float(off(corr).median()),
        "pair_rho_range": [float(off(corr).min()), float(off(corr).max())],
        "pair_rho_within_median": float(off(corr_w).median()),
        "pair_rho_api_median": float(off(corr.loc[api, api]).median()),
        "price_vs_shape_dir_rho": float(stats.spearmanr(
            [PRICES[m][0] for m in api], summ.loc[api, "shape_dir_16"]).statistic),
        "price_vs_design_share_rho": float(stats.spearmanr(
            [PRICES[m][0] for m in api], summ.loc[api, "fit_design"]).statistic),
        "price_date": PRICE_DATE,
        "models_face_gt_design": int((summ.fit_face > summ.fit_design).sum()),
        "n_models": len(summ),
    }
    if prev is not None:
        summary["same_model_rerun"] = same_model_rerun(df, prev, "gpt-6.1-terra")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(summ.round(3).T.to_string())
    print("\n== agreement\n", corr.round(2).to_string())
    print("\n== agreement within face\n", corr_w.round(2).to_string())
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--measured", type=Path, required=True)
    ap.add_argument("--api", action="store_true", help="API 모델 수집")
    ap.add_argument("--local", action="store_true", help="로컬 모델 수집 (GPU)")
    ap.add_argument("--models", nargs="*", default=API_MODELS)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--analyze", type=Path, default=None)
    ap.add_argument("--prev", type=Path, default=None, help="04-1 결과 폴더 (같은 모델 재실행 비교)")
    ap.add_argument("--cache-dir", default=None, help="로컬 모델 내려받기 위치")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.analyze:
        finish_run(args.analyze, analyze(args.analyze, args.measured, args.prev))
        return
    manifest = json.loads((args.batch / "manifest.json").read_text(encoding="utf-8"))
    run_dir = args.resume or start_run(
        "04_2_model_compare",
        models={"api_models": args.models, "local_model": LOCAL_NAME,
                "prompt_version": be.PROMPT_VERSION, "prompt_sha256": be.prompt_sha256(),
                "detail": DETAIL, "reasoning_effort": "server default",
                "prices_usd_per_1m": PRICES, "price_date": PRICE_DATE,
                "render_batch": args.batch.name, "platform_commit": manifest["platform"]["commit"],
                "image_model": manifest.get("image_model")},
        data={"faces": manifest["faces"], "images": "renders ok + before"},
        params={"repeats": REPEATS, "workers": args.workers, "retry_on_error": 1})
    if args.api:
        collect_api(run_dir, args.batch, args.models, args.workers)
    if args.local:
        info = collect_local(run_dir, args.batch, args.cache_dir)
        (run_dir / "local_model.json").write_text(json.dumps(info, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
