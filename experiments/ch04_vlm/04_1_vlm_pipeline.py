"""04-1 VLM 기반 미적 평가 파이프라인: 형식 준수, 반복 일관성, 지각 타당성, 분산 분해.

03-4 렌더 배치(얼굴 4명 × 기준 + 5개 파라미터 × 낮음/높음 = 44장)와 원본 4장을 평가한다.
어울림(fit)에는 정답이 없으므로 여기서는 "믿고 쓸 수 있는 신호인가"만 본다.

- 형식: 구조화 출력의 파싱 성공률
- 반복 일관성: 같은 이미지 5회 → ICC(A,1)
- 좌우 반전 불변성: 반전 이미지 2회 평균 vs 원본 2회 평균
- 지각 타당성: 파라미터를 바꾼 방향으로 속성 평가가 움직이는가, 03-4 측정값과 순위가 맞는가
- 분산 분해: 어울림 점수가 얼굴(사람)에 반응하는가, 디자인(스타일)에 반응하는가

    uv run python experiments/ch04_vlm/04_1_vlm_pipeline.py --batch data/renders/03_4_20261203_122903 \
        --measured results/<03-4 분석 폴더>/renders.csv
    uv run python experiments/ch04_vlm/04_1_vlm_pipeline.py --analyze results/<이 실험 폴더>   # 재분석만
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image

from aesthetic_intel import brow_eval as be
from aesthetic_intel.brow_eval_stats import (
    VARS,
    direction,
    fit_table,
    halo,
    perception,
    repeat_consistency,
    variance_split,
)
from aesthetic_intel.config import load_settings
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import bootstrap_ci, icc_a1
from aesthetic_intel.vlm import ask_with_images, make_client

REPEATS = 5
MIRROR_REPEATS = 2
DETAIL = "high"


# ---------------------------------------------------------------- 수집
def jobs(batch: Path, run_dir: Path) -> list[dict]:
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    items = [(r["face"], r["condition"]) for r in manifest["rows"] if r.get("ok")]
    items += [(f, "before") for f in manifest["faces"]]
    mirror_dir = run_dir / "mirror"
    mirror_dir.mkdir(exist_ok=True)
    out = []
    for face, cond in items:
        src = batch / f"{face}_{cond}.png"
        out += [{"face": face, "condition": cond, "variant": "orig", "rep": r, "path": str(src)}
                for r in range(REPEATS)]
        mpath = mirror_dir / src.name
        if not mpath.exists():
            Image.open(src).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(mpath)
        out += [{"face": face, "condition": cond, "variant": "mirror", "rep": r, "path": str(mpath)}
                for r in range(MIRROR_REPEATS)]
    return out


def collect(run_dir: Path, todo: list[dict], workers: int) -> None:
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d["ok"]:
                done.add((d["face"], d["condition"], d["variant"], d["rep"]))
    todo = [j for j in todo if (j["face"], j["condition"], j["variant"], j["rep"]) not in done]
    print(f"호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_client(), threading.Lock()

    def one(j: dict) -> dict:
        rec = {k: j[k] for k in ("face", "condition", "variant", "rep")}
        for attempt in (1, 2):
            try:
                r = ask_with_images(be.PROMPT, [j["path"]], client=client, detail=DETAIL,
                                    schema=be.SCHEMA, schema_name="brow_rating")
                rec.update(model=r.model, input_tokens=r.input_tokens,
                           output_tokens=r.output_tokens, reasoning_tokens=r.reasoning_tokens,
                           latency_ms=r.latency_ms, text=r.text, attempt=attempt)
                be.parse(r.text)
                rec["ok"] = True
                return rec
            except Exception as e:  # noqa: BLE001 — 실패도 기록하고 한 번 재시도
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}", attempt=attempt)
        return rec

    with ThreadPoolExecutor(workers) as ex, log.open("a", encoding="utf-8") as f:
        futs = [ex.submit(one, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            rec = fu.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if i % 20 == 0 or not rec["ok"]:
                print(f"{i}/{len(todo)} {rec['face']} {rec['condition']} {rec['variant']} "
                      f"ok={rec['ok']} {rec.get('error', '')}", flush=True)


# ---------------------------------------------------------------- 분석
def load_calls(run_dir: Path) -> tuple[pd.DataFrame, dict]:
    raw = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    # 재시도 결과가 덧붙는 경우 마지막 성공 기록을 쓴다
    last = {}
    for d in raw:
        key = (d["face"], d["condition"], d["variant"], d["rep"])
        if d["ok"] or key not in last:
            last[key] = d
    rows = []
    for d in last.values():
        if d["ok"]:
            rows.append({**{k: d[k] for k in ("face", "condition", "variant", "rep")},
                         **be.flat(be.parse(d["text"])),
                         "reasons": " / ".join(be.parse(d["text"]).reasons)})
    calls = pd.DataFrame(raw)
    ok = calls[calls.ok]
    meta = {
        "calls_total": len(raw), "calls_ok": int(calls.ok.sum()),
        "first_attempt_ok": int((calls.ok & (calls.get("attempt", 1) == 1)).sum()),
        "parse_fail": int((~calls.ok).sum()),
        "errors": calls.loc[~calls.ok, "error"].value_counts().head(5).to_dict() if (~calls.ok).any() else {},
        "models": ok.model.value_counts().to_dict(),
        "input_tokens_median": float(ok.input_tokens.median()),
        "output_tokens_median": float(ok.output_tokens.median()),
        "reasoning_tokens_median": float(ok.reasoning_tokens.median()),
        "latency_s_median": round(float(ok.latency_ms.median()) / 1000, 2),
        "latency_s_p90": round(float(ok.latency_ms.quantile(0.9)) / 1000, 2),
        "tokens_total": {"input": int(ok.input_tokens.sum()), "output": int(ok.output_tokens.sum())},
    }
    return pd.DataFrame(rows), meta


def mirror_invariance(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for v in VARS:
        p = df.pivot_table(index=["face", "condition"], columns=["variant", "rep"], values=v)
        orig01 = p[("orig", 0)].add(p[("orig", 1)]) / 2
        orig23 = p[("orig", 2)].add(p[("orig", 3)]) / 2
        mir = p[("mirror", 0)].add(p[("mirror", 1)]) / 2
        ok = ~(orig01.isna() | orig23.isna() | mir.isna())
        a, b, c = (s[ok].to_numpy() for s in (orig01, orig23, mir))
        out.append({"var": v, "n": int(ok.sum()),
                    "icc_mirror": icc_a1(a, c), "ci_lo": bootstrap_ci(icc_a1, a, c)[0],
                    "ci_hi": bootstrap_ci(icc_a1, a, c)[1],
                    "icc_repeat_baseline": icc_a1(a, b), "mean_diff_mirror": float((c - a).mean())})
    return pd.DataFrame(out)


def analyze(run_dir: Path, measured_csv: Path) -> dict:
    df, meta = load_calls(run_dir)
    df.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    measured = pd.read_csv(measured_csv)
    res = {
        "repeat": repeat_consistency(df), "mirror": mirror_invariance(df),
        "perception": perception(df, measured), "variance": variance_split(df),
        "fit_table": fit_table(df),
    }
    res["direction"], res["offtarget"] = direction(df)
    for k, t in res.items():
        t.to_csv(run_dir / f"{k}.csv", index=k == "fit_table", encoding="utf-8-sig")
    fit_dist = df[df.variant == "orig"].fit.value_counts().sort_index().to_dict()
    before_vs_base = (res["fit_table"].loc["base"] - res["fit_table"].loc["before"]).drop("mean")
    summary = {**meta, "fit_distribution": {int(k): int(v) for k, v in fit_dist.items()},
               "halo": halo(df), "fit_base_minus_before": before_vs_base.round(2).to_dict(),
               "n_images": int(df[df.variant == "orig"].groupby(["face", "condition"]).ngroups)}
    pd.set_option("display.width", 200)
    for k, t in res.items():
        print(f"\n== {k}\n{t.round(3).to_string()}")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path, help="03-4 렌더 배치 폴더")
    ap.add_argument("--measured", type=Path, required=True, help="03-4 분석의 renders.csv")
    ap.add_argument("--analyze", type=Path, default=None, help="수집 없이 이 결과 폴더만 재분석")
    ap.add_argument("--resume", type=Path, default=None, help="중단된 결과 폴더에 이어서 수집")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.analyze:
        finish_run(args.analyze, analyze(args.analyze, args.measured))
        return
    batch = args.batch
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    settings = load_settings()
    run_dir = args.resume or start_run(
        "04_1_vlm_pipeline",
        models={"vlm": settings.vlm_model, "prompt_version": be.PROMPT_VERSION,
                "prompt_sha256": be.prompt_sha256(), "detail": DETAIL,
                "reasoning_effort": "server default",
                "render_batch": batch.name, "platform_commit": manifest["platform"]["commit"],
                "image_model": manifest.get("image_model")},
        data={"faces": manifest["faces"], "images": "renders ok + before"},
        params={"repeats": REPEATS, "mirror_repeats": MIRROR_REPEATS, "workers": args.workers,
                "retry_on_error": 1})
    collect(run_dir, jobs(batch, run_dir), args.workers)
    finish_run(run_dir, analyze(run_dir, args.measured))
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
