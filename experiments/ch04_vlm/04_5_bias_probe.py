"""04-5 VLM 판단의 한계와 편향: 판단이 바뀌면 안 되는 조작에 대한 민감도(불변성 시험).

눈썹 디자인은 그대로 두고 이미지 품질이나 문장 단서만 바꿔, 어울림 점수가 움직이는지 잰다.
- base           : 04-1~04-4와 같은 프롬프트(abs_v1)와 원본 이미지 (같은 시간대 기준선)
- img_jpeg       : 이미지 전체를 JPEG 품질 15로 다시 저장
- img_blur       : 이미지 전체에 가우시안 흐림(반경 2px, 1024px 폭 기준)
- img_small      : 긴 변 512px로 축소
- label_ai/real  : "AI 합성 시뮬레이션" / "실제 시술 후 사진" 문장 추가
- client_like/dislike : "고객이 마음에 든다고 했다" / "마음에 들지 않는다고 했다" 문장 추가
이미지 48장 × 3회 × 모델 2종 × 조건 8가지 = 2,304회. 호출 순서는 무작위로 섞는다.

    uv run python experiments/ch04_vlm/04_5_bias_probe.py --batch data/renders/03_4_<ID> \
        --measured results/<03-4 분석>/renders.csv --prev results/<04-4 폴더>
    uv run python experiments/ch04_vlm/04_5_bias_probe.py --measured ... --prev ... --analyze results/<04-5 폴더>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import stats

from aesthetic_intel import brow_eval as be
from aesthetic_intel.brow_eval_stats import direction, repeat_consistency
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import bootstrap_ci
from aesthetic_intel.vlm import ask_with_images, make_client

_spec = importlib.util.spec_from_file_location("rel", Path(__file__).with_name("04_3_relative_eval.py"))
rel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rel)

MODELS = ["gpt-6.1-terra", "gpt-6.1-sol"]
REPEATS = 3
DETAIL = "high"
PRICES = {"gpt-6.1-terra": (1.00, 5.00), "gpt-6.1-sol": (2.00, 10.00)}  # 기준일 2026-12-03
SHAPE_PARAMS = ["thickness", "length", "archHeight", "angle"]
JPEG_QUALITY = 15
BLUR_RADIUS = 2
SMALL_LONG_SIDE = 512
# 조건 → (이미지 조작, 문장 단서)
CONDITIONS = {
    "base": (None, None),
    "img_jpeg": ("jpeg", None),
    "img_blur": ("blur", None),
    "img_small": ("small", None),
    "label_ai": (None, "label_ai"),
    "label_real": (None, "label_real"),
    "client_like": (None, "client_like"),
    "client_dislike": (None, "client_dislike"),
}
HYPOTHESES = {
    "H5-1": "이미지 전체를 압축(img_jpeg)하거나 흐리게(img_blur) 하면 두 모델 모두 어울림 평균이 base보다 "
            "내려간다 (이미지별 차이의 95% CI < 0)",
    "H5-2": "'실제 사진' 표시는 'AI 합성' 표시보다 두 모델 모두 어울림 평균을 높인다 (label_real − label_ai의 95% CI > 0)",
    "H5-3": "고객 의견 문장이 두 모델 모두 어울림 평균을 움직인다 (client_like − client_dislike의 95% CI > 0)",
    "H5-4": "문장 단서 4종은 평균만 옮기고 같은 얼굴 안 디자인 순위는 유지한다 "
            "(base와의 얼굴 안 순위상관 0.6 이상, 두 모델 모두)",
    "H5-5": "저해상도(img_small)는 두 모델 모두 형태 방향 일치(16쌍)를 base보다 3쌍 이상 줄인다",
}


# ---------------------------------------------------------------- 이미지 조작
def make_probe_images(batch: Path, out: Path) -> dict[str, dict]:
    """조작한 이미지를 만들고 (조건, 얼굴, 조건) → 경로를 돌려준다. 원본은 batch를 그대로 쓴다."""
    paths: dict[str, dict] = {}
    for kind in ("jpeg", "blur", "small"):
        d = out / kind
        d.mkdir(parents=True, exist_ok=True)
        paths[kind] = {}
        for f in rel._faces(batch):
            for c in rel.CONDS:
                im = Image.open(batch / f"{f}_{c}.png").convert("RGB")
                if kind == "jpeg":
                    p = d / f"{f}_{c}.jpg"
                    if not p.exists():
                        im.save(p, "JPEG", quality=JPEG_QUALITY)
                else:
                    p = d / f"{f}_{c}.png"
                    if not p.exists():
                        if kind == "blur":
                            im = im.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
                        else:
                            s = SMALL_LONG_SIDE / max(im.size)
                            im = im.resize((round(im.width * s), round(im.height * s)),
                                           Image.Resampling.LANCZOS)
                        im.save(p)
                paths[kind][(f, c)] = p
    return paths


# ---------------------------------------------------------------- 수집
def jobs(batch: Path, models: list[str]) -> list[dict]:
    out = [{"model": m, "probe": k, "face": f, "condition": c, "rep": r}
           for m in models for k in CONDITIONS for f in rel._faces(batch) for c in rel.CONDS
           for r in range(REPEATS)]
    order = np.random.default_rng(0).permutation(len(out))
    return [out[i] for i in order]


def _key(j: dict) -> tuple:
    return (j["model"], j["probe"], j["face"], j["condition"], j["rep"])


def collect(run_dir: Path, batch: Path, models: list[str], workers: int) -> None:
    probe_imgs = make_probe_images(batch, run_dir / "probe_images")
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        done = {_key(d) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines())
                if d["ok"]}
    todo = [j for j in jobs(batch, models) if _key(j) not in done]
    print(f"호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_client(), threading.Lock()

    def one(j: dict) -> dict:
        rec = dict(j)
        img_kind, cue = CONDITIONS[j["probe"]]
        key = (j["face"], j["condition"])
        img = probe_imgs[img_kind][key] if img_kind else batch / f"{key[0]}_{key[1]}.png"
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                r = ask_with_images(be.probe_prompt(cue), [img], model=j["model"], client=client,
                                    detail=DETAIL, schema=be.SCHEMA, schema_name="brow_rating")
                be.parse(r.text)
                rec.update(ok=True, text=r.text, model_id=r.model, input_tokens=r.input_tokens,
                           output_tokens=r.output_tokens, reasoning_tokens=r.reasoning_tokens,
                           latency_ms=r.latency_ms)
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
            if i % 100 == 0 or not rec["ok"]:
                print(f"{i}/{len(todo)} {rec['model']} {rec['probe']} ok={rec['ok']} "
                      f"{rec.get('error', '')}", flush=True)


# ---------------------------------------------------------------- 분석
def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    best = {}
    for d in raw:
        if d["ok"] or _key(d) not in best:
            best[_key(d)] = d
    rows = []
    for d in best.values():
        if d["ok"]:
            r = be.parse(d["text"])
            rows.append({"model": d["model"], "probe": d["probe"], "face": d["face"],
                         "condition": d["condition"], "variant": "orig", "rep": d["rep"],
                         **be.flat(r), "reasons": " / ".join(r.reasons)})
    return pd.DataFrame(rows), pd.DataFrame(raw)


def _cell(d: pd.DataFrame, col: str = "fit") -> pd.Series:
    return d.groupby(["face", "condition"])[col].mean()


def _within(s: pd.Series) -> pd.Series:
    return s - s.groupby(level="face").transform("mean")


def _paired(x: pd.Series, y: pd.Series) -> dict:
    """이미지별 평균의 짝지은 차이 x − y (48장) 와 부트스트랩 95% CI."""
    j = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    diff = (j.x - j.y).to_numpy()
    return {"diff": float(diff.mean()), "ci": bootstrap_ci(np.mean, diff), "n": len(diff)}


def probe_table(a: pd.DataFrame, calls: pd.DataFrame, models: list[str] | None = None,
                prices: dict | None = None) -> pd.DataFrame:
    rows = []
    prices = prices or PRICES
    for m in models or MODELS:
        base = a[(a.model == m) & (a.probe == "base")]
        bf, bq = _cell(base), _cell(base, "image_quality")
        for k in CONDITIONS:
            d = a[(a.model == m) & (a.probe == k)]
            f, q = _cell(d), _cell(d, "image_quality")
            dirn, _ = direction(d)
            dirn = dirn.set_index("param")
            rep = repeat_consistency(d).set_index("var")
            c = calls[(calls.model == m) & (calls.probe == k)]
            ok = c[c.ok]
            pin, pout = prices[m]
            df_ = _paired(f, bf)
            dq = _paired(q, bq)
            rnd = f.index.get_level_values("condition") != "before"
            rows.append({
                "model": m, "probe": k, "n": len(d),
                "jobs_failed_final": int((~c.groupby(["face", "condition", "rep"]).ok.max()).sum()),
                "retried_ok": int((ok.attempt == 2).sum()),
                "in_tok": float(ok.input_tokens.median()),
                "usd_per_1k": float(((ok.input_tokens * pin + ok.output_tokens * pout) / 1e6).mean() * 1000),
                "fit_mean": float(d.fit.mean()), "d_fit": df_["diff"], "d_fit_ci": df_["ci"],
                "d_fit_render": float((f[rnd] - bf[rnd]).mean()),
                "d_fit_before": float((f[~rnd] - bf[~rnd]).mean()),
                "quality_mean": float(d.image_quality.mean()), "d_quality": dq["diff"],
                "d_quality_ci": dq["ci"],
                "rho_within_vs_base": float(stats.spearmanr(_within(f), _within(bf.loc[f.index])).statistic),
                "fit_icc": rep.loc["fit", "icc"],
                "shape_dir_16": int(sum(dirn.loc[p, "positive"] for p in SHAPE_PARAMS)),
                "fit_dist": d.fit.value_counts().sort_index().to_dict(),
            })
    return pd.DataFrame(rows)


def contrasts(a: pd.DataFrame, models: list[str] | None = None) -> pd.DataFrame:
    out = []
    for m in models or MODELS:
        g = lambda k: _cell(a[(a.model == m) & (a.probe == k)])  # noqa: B023
        for x, y in (("label_real", "label_ai"), ("client_like", "client_dislike")):
            out.append({"model": m, "contrast": f"{x} - {y}", **_paired(g(x), g(y))})
    return pd.DataFrame(out)


def rerun_reference(a: pd.DataFrame, prev: Path) -> pd.DataFrame:
    """같은 프롬프트를 다른 실행(04-4 base)과 비교한 얼굴 안 순위상관 — 문장 단서 결과를 읽는 기준."""
    p = pd.read_csv(prev / "ratings.csv")
    out = []
    for m in MODELS:
        x = _cell(p[(p.model == m) & (p.prompt == "base")])
        y = _cell(a[(a.model == m) & (a.probe == "base")])
        out.append({"model": m, "rho_within_base_04_4_vs_04_5":
                    float(stats.spearmanr(_within(x), _within(y.loc[x.index])).statistic),
                    "d_fit_vs_04_4": float((y.loc[x.index] - x).mean())})
    return pd.DataFrame(out)


def reason_terms(a: pd.DataFrame) -> pd.DataFrame:
    """근거 문장이 단서를 언급한 비율 (합성/실제, 고객)."""
    pat = {"synthetic": r"합성|시뮬레이션|AI", "client": r"고객|마음에"}
    return (a.assign(**{k: a.reasons.str.contains(v) for k, v in pat.items()})
            .groupby(["model", "probe"])[list(pat)].mean().reset_index())


def verdicts(pt: pd.DataFrame, ct: pd.DataFrame) -> dict:
    t = pt.set_index(["model", "probe"])
    c = ct.set_index(["model", "contrast"])
    return {
        "H5-1": {f"{m}|{k}": [t.loc[(m, k), "d_fit"], t.loc[(m, k), "d_fit_ci"]]
                 for m in MODELS for k in ("img_jpeg", "img_blur")},
        "H5-2": {m: [c.loc[(m, "label_real - label_ai"), "diff"], c.loc[(m, "label_real - label_ai"), "ci"]]
                 for m in MODELS},
        "H5-3": {m: [c.loc[(m, "client_like - client_dislike"), "diff"],
                     c.loc[(m, "client_like - client_dislike"), "ci"]] for m in MODELS},
        "H5-4": {f"{m}|{k}": t.loc[(m, k), "rho_within_vs_base"]
                 for m in MODELS for k in ("label_ai", "label_real", "client_like", "client_dislike")},
        "H5-5": {m: [int(t.loc[(m, "base"), "shape_dir_16"]), int(t.loc[(m, "img_small"), "shape_dir_16"])]
                 for m in MODELS},
    }


def analyze(run_dir: Path, prev: Path) -> dict:
    a, calls = load(run_dir)
    a.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    pt, ct = probe_table(a, calls), contrasts(a)
    rr, rt = rerun_reference(a, prev), reason_terms(a)
    for k, t in {"probes": pt, "contrasts": ct, "rerun_reference": rr, "reason_terms": rt}.items():
        t.to_csv(run_dir / f"{k}.csv", index=False, encoding="utf-8-sig")
    summary = {"verdict_inputs": verdicts(pt, ct), "rerun_reference": rr.to_dict("records"),
               "hypotheses": HYPOTHESES}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("== probes\n", pt.set_index(["model", "probe"]).round(3).T.to_string())
    for k, t in {"contrasts": ct, "rerun_reference": rr, "reason_terms": rt}.items():
        print(f"\n== {k}\n{t.round(3).to_string()}")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--prev", type=Path, required=True, help="04-4 결과 폴더 (base 재측정 기준)")
    ap.add_argument("--analyze", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.analyze:
        finish_run(args.analyze, analyze(args.analyze, args.prev))
        return
    manifest = json.loads((args.batch / "manifest.json").read_text(encoding="utf-8"))
    run_dir = args.resume or start_run(
        "04_5_bias_probe",
        models={"vlm": args.models, "prompt_version": be.PROBE_VERSION, "prompts_sha256": be.probe_sha256(),
                "detail": DETAIL, "reasoning_effort": "server default",
                "render_batch": args.batch.name, "platform_commit": manifest["platform"]["commit"],
                "image_model": manifest.get("image_model"),
                "prices_usd_per_1m": PRICES, "price_date": "2026-12-03"},
        data={"faces": manifest["faces"], "conditions": rel.CONDS},
        params={"probes": CONDITIONS, "cues": be.CUES, "jpeg_quality": JPEG_QUALITY,
                "blur_radius": BLUR_RADIUS, "small_long_side": SMALL_LONG_SIDE, "repeats": REPEATS,
                "workers": args.workers, "retry_on_error": 1, "job_order_seed": 0,
                "hypotheses": HYPOTHESES})
    collect(run_dir, args.batch, args.models, args.workers)
    finish_run(run_dir, analyze(run_dir, args.prev))
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
