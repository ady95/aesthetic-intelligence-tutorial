"""04-5 보완: 다른 회사 VLM 대조 (같은 계열 효과 점검).

04-5의 평가 이미지(합성 인물·렌더)와 평가 VLM 2종은 모두 같은 회사 모델이다. 그래서 두 모델이 잘 일치하거나
같은 편향을 보인 것이 "VLM의 성질"인지 "같은 계열의 성질"인지 가를 수 없었다. 이 스크립트는 04-5와
똑같은 조건 8가지 × 이미지 48장 × 3회를 다른 회사 VLM(DeepSeek)에 보내고, 04-5 결과와 함께 분석한다.

- 프롬프트·스키마·이미지 조작·반복 수는 04-5와 같다 (be.probe_prompt, be.SCHEMA, 04_5_bias_probe.CONDITIONS)
- 호출 형식만 다르다: Chat Completions + JSON 스키마 구조화 출력 (vlm.ask_chat_with_images)
- DeepSeek 서버는 미국 밖에 있다. 합성 인물(synthetic_v1) 이미지만 보낸다

이 실험으로 "생성 모델과 같은 회사의 평가 모델이 그 생성 이미지를 더 좋게 본다"를 직접 시험할 수는 없다.
평가 이미지가 모두 한 회사의 이미지 모델로 만들어졌기 때문이다. 직접 시험에는 다른 회사 생성 모델의 이미지가 필요하다.

    uv run python experiments/ch04_vlm/04_5_cross_vendor.py --batch data/renders/03_4_<ID> \
        --openai results/<04-5 폴더>
    uv run python experiments/ch04_vlm/04_5_cross_vendor.py --openai results/<04-5 폴더> --analyze results/<이 실험 폴더>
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
from scipy import stats

from aesthetic_intel import brow_eval as be
from aesthetic_intel.brow_eval_stats import halo, repeat_consistency, variance_split
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import N_BOOT, SEED
from aesthetic_intel.vlm import DEEPSEEK_BASE_URL, ask_chat_with_images, make_deepseek_client

_spec = importlib.util.spec_from_file_location("bias", Path(__file__).with_name("04_5_bias_probe.py"))
bias = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bias)
rel = bias.rel

DS_MODEL = "deepseek-flash"  # 이미지 입력을 받는 유일한 DeepSeek API 모델 (2026-12-06)
MAX_TOKENS = 8000  # 추론 토큰 포함
# USD / 1M 토큰 (입력 캐시 미스, 출력). 기준일 2026-12-06. 비용 환산은 피크 단가(보수적)로 한다
DS_PRICES_PEAK = {DS_MODEL: (0.30, 1.20)}
DS_PRICES_OFFPEAK = {DS_MODEL: (0.15, 0.60)}
SAME = ("gpt-6.1-terra", "gpt-6.1-sol")
HYPOTHESES = {
    "H5-6": "다른 회사 모델(DeepSeek)에서도 출처 표시와 고객 의견이 어울림 평균을 움직인다 "
            "(label_real − label_ai, client_like − client_dislike 모두 95% CI > 0)",
    "H5-7": "같은 회사 모델 쌍(terra–sol)의 base 얼굴 안 어울림 순위상관(반복 신뢰도로 보정)이 "
            "다른 회사 쌍(terra–DeepSeek, sol–DeepSeek 평균)보다 높다 (차이의 95% CI > 0)",
    "H5-8": "다른 회사 모델에서도 base 어울림 분산의 얼굴 몫이 디자인 몫보다 크다 (04-2 H2-1의 회사 간 일반화)",
}


# ---------------------------------------------------------------- 수집
def collect(run_dir: Path, batch: Path, workers: int) -> None:
    probe_imgs = bias.make_probe_images(batch, run_dir / "probe_images")
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        done = {bias._key(d) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if d["ok"]}
    todo = [j for j in bias.jobs(batch, [DS_MODEL]) if bias._key(j) not in done]
    print(f"호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_deepseek_client(), threading.Lock()

    def one(j: dict) -> dict:
        rec = dict(j)
        img_kind, cue = bias.CONDITIONS[j["probe"]]
        key = (j["face"], j["condition"])
        img = probe_imgs[img_kind][key] if img_kind else batch / f"{key[0]}_{key[1]}.png"
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                r = ask_chat_with_images(be.probe_prompt(cue), [img], model=DS_MODEL, client=client,
                                         detail=bias.DETAIL, schema=be.SCHEMA, schema_name="brow_rating",
                                         max_tokens=MAX_TOKENS)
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
                print(f"{i}/{len(todo)} {rec['probe']} ok={rec['ok']} {rec.get('error', '')}", flush=True)


# ---------------------------------------------------------------- 회사 안·회사 간 일치도
def _agreement_stats(mats: dict[str, np.ndarray], idx: np.ndarray, faces: np.ndarray) -> dict:
    """선택한 이미지(idx)로 모델별 신뢰도와 모델 쌍 상관(원값·보정값)을 계산한다."""
    out = {}
    means = {}
    for m, x in mats.items():
        xs = x[idx]
        fs = faces[idx]
        # 얼굴 안 중심화는 표본마다 다시 한다 (재표집으로 얼굴 평균이 바뀌므로)
        xc = xs - pd.DataFrame(xs).groupby(fs).transform("mean").to_numpy()
        reps = [stats.spearmanr(xc[:, i], xc[:, j]).statistic for i, j in ((0, 1), (0, 2), (1, 2))]
        r1 = float(np.nanmean(reps))
        out[f"rel_{m}"] = 3 * r1 / (1 + 2 * r1)  # 반복 3회 평균의 신뢰도 (Spearman-Brown)
        means[m] = xc.mean(axis=1)
    names = list(mats)
    for i, a_ in enumerate(names):
        for b_ in names[i + 1:]:
            r = float(stats.spearmanr(means[a_], means[b_]).statistic)
            out[f"rho_{a_}|{b_}"] = r
            ra, rb = out[f"rel_{a_}"], out[f"rel_{b_}"]
            out[f"rhoc_{a_}|{b_}"] = r / np.sqrt(ra * rb) if ra > 0 and rb > 0 else np.nan
    return out


def family_agreement(a: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """H5-7: 같은 회사 쌍 − 다른 회사 쌍 평균의 얼굴 안 순위상관 차이. 얼굴 안에서 조건을 재표집한다."""
    models = [*SAME, DS_MODEL]
    piv = {m: a[(a.model == m) & (a.probe == "base")]
           .pivot_table(index=["face", "condition"], columns="rep", values="fit").sort_index()
           for m in models}
    common = piv[models[0]].index
    for m in models[1:]:
        common = common.intersection(piv[m].index)
    mats = {m: piv[m].loc[common].to_numpy(float) for m in models}
    faces = common.get_level_values("face").to_numpy()
    groups = [np.flatnonzero(faces == f) for f in np.unique(faces)]
    t, s, d = models

    def diffs(st: dict) -> dict:
        res = {}
        for k in ("rho", "rhoc"):
            same = st[f"{k}_{t}|{s}"]
            cross = (st[f"{k}_{t}|{d}"] + st[f"{k}_{s}|{d}"]) / 2
            res[f"{k}_same"], res[f"{k}_cross"], res[f"{k}_diff"] = same, cross, same - cross
        return res

    full_idx = np.arange(len(common))
    point = _agreement_stats(mats, full_idx, faces)
    point |= diffs(point)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        st = _agreement_stats(mats, idx, faces)
        boots.append(st | diffs(st))
    bt = pd.DataFrame(boots)
    rows = [{"stat": k, "value": v, "ci_lo": float(np.nanpercentile(bt[k], 2.5)),
             "ci_hi": float(np.nanpercentile(bt[k], 97.5)), "boot_nan": int(bt[k].isna().sum())}
            for k, v in point.items()]
    return pd.DataFrame(rows), {"n_images": len(common), "faces": len(groups)}


# ---------------------------------------------------------------- 분석
def model_profile(a: pd.DataFrame) -> pd.DataFrame:
    """base 조건 모델별 요약: 반복 일관성, 분산 분해, 자연스러움(렌더/원본), 어울림-자연스러움 상관."""
    rows = []
    for m in [*SAME, DS_MODEL]:
        d = a[(a.model == m) & (a.probe == "base")]
        rep = repeat_consistency(d).set_index("var")
        var = variance_split(d).set_index("var")
        h = halo(d)
        rows.append({
            "model": m, "n": len(d), "fit_mean": float(d.fit.mean()),
            "fit_icc": rep.loc["fit", "icc"], "fit_icc_lo": rep.loc["fit", "ci_lo"],
            "fit_icc_hi": rep.loc["fit", "ci_hi"],
            "fit_face": var.loc["fit", "face"], "fit_design": var.loc["fit", "design"],
            "fit_inter": var.loc["fit", "interaction"], "fit_repeat": var.loc["fit", "repeat"],
            "quality_render": float(d[d.condition != "before"].image_quality.mean()),
            "quality_before": float(d[d.condition == "before"].image_quality.mean()),
            "halo_rho": h["rho_fit_quality"], "halo_rho_within": h["rho_within_face"],
            "fit_dist": d.fit.value_counts().sort_index().to_dict(),
        })
    return pd.DataFrame(rows)


def load_openai(openai_dir: Path) -> pd.DataFrame:
    """04-5 결과의 이미지별 평가 (OpenAI 모델 2종, 같은 조건·이미지·프롬프트)."""
    return pd.read_csv(openai_dir / "ratings.csv")


def analyze(run_dir: Path, openai_dir: Path) -> dict:
    ds, ds_calls = bias.load(run_dir)
    ds.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    oa = load_openai(openai_dir)
    a = pd.concat([oa, ds], ignore_index=True)

    pt = bias.probe_table(ds, ds_calls, models=[DS_MODEL], prices=DS_PRICES_PEAK)
    ok = ds_calls[ds_calls.ok]
    pin, pout = DS_PRICES_OFFPEAK[DS_MODEL]
    pt["usd_per_1k_offpeak"] = float(((ok.input_tokens * pin + ok.output_tokens * pout) / 1e6).mean() * 1000)
    ct = bias.contrasts(a, models=[*SAME, DS_MODEL])
    fa, fa_n = family_agreement(a)
    prof = model_profile(a)
    rt = bias.reason_terms(ds)
    for k, t in {"probes": pt, "contrasts": ct, "family_agreement": fa, "model_profile": prof,
                 "reason_terms": rt}.items():
        t.to_csv(run_dir / f"{k}.csv", index=False, encoding="utf-8-sig")

    c = ct.set_index(["model", "contrast"])
    f = fa.set_index("stat")
    p = prof.set_index("model")
    calls_summary = {
        "jobs": int(ds_calls.groupby(["probe", "face", "condition", "rep"]).ok.max().size),
        "jobs_failed_final": int((~ds_calls.groupby(["probe", "face", "condition", "rep"]).ok.max()).sum()),
        "retried_ok": int((ok.attempt == 2).sum()),
        "errors": (ds_calls[~ds_calls.ok].error.str.slice(0, 80).value_counts().to_dict()
                   if "error" in ds_calls else {}),
        "model_ids": ok.model_id.value_counts().to_dict(),
        "median_in": float(ok.input_tokens.median()), "median_out": float(ok.output_tokens.median()),
        "median_reasoning": float(ok.reasoning_tokens.median()),
        "median_latency_ms": float(ok.latency_ms.median()),
    }
    summary = {
        "calls": calls_summary,
        "verdict_inputs": {
            "H5-6": {k: [c.loc[(DS_MODEL, k), "diff"], c.loc[(DS_MODEL, k), "ci"]]
                     for k in ("label_real - label_ai", "client_like - client_dislike")},
            "H5-7": {k: [f.loc[k, "value"], [f.loc[k, "ci_lo"], f.loc[k, "ci_hi"]]]
                     for k in ("rhoc_same", "rhoc_cross", "rhoc_diff", "rho_same", "rho_cross", "rho_diff")},
            "H5-8": {"face": p.loc[DS_MODEL, "fit_face"], "design": p.loc[DS_MODEL, "fit_design"]},
        },
        "agreement_n": fa_n,
        "hypotheses": HYPOTHESES,
    }
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("== probes (DeepSeek)\n", pt.set_index(["model", "probe"]).round(3).T.to_string())
    for k, t in {"contrasts": ct, "family_agreement": fa, "model_profile": prof, "reason_terms": rt}.items():
        print(f"\n== {k}\n{t.round(3).to_string()}")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--openai", type=Path, required=True, help="04-5 결과 폴더 (OpenAI 모델 2종)")
    ap.add_argument("--analyze", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.analyze:
        finish_run(args.analyze, analyze(args.analyze, args.openai))
        return
    manifest = json.loads((args.batch / "manifest.json").read_text(encoding="utf-8"))
    run_dir = args.resume or start_run(
        "04_5_cross_vendor",
        models={"vlm": [DS_MODEL], "api": "DeepSeek Chat Completions", "base_url": DEEPSEEK_BASE_URL,
                "prompt_version": be.PROBE_VERSION, "prompts_sha256": be.probe_sha256(),
                "detail": bias.DETAIL, "max_tokens": MAX_TOKENS, "structured_output": "json_schema strict",
                "render_batch": args.batch.name, "platform_commit": manifest["platform"]["commit"],
                "image_model": manifest.get("image_model"),
                "prices_usd_per_1m_peak": DS_PRICES_PEAK, "prices_usd_per_1m_offpeak": DS_PRICES_OFFPEAK,
                "price_date": "2026-12-06", "compare_to": str(args.openai.name)},
        data={"faces": manifest["faces"], "conditions": rel.CONDS, "images": "synthetic_v1 only"},
        params={"probes": bias.CONDITIONS, "cues": be.CUES, "jpeg_quality": bias.JPEG_QUALITY,
                "blur_radius": bias.BLUR_RADIUS, "small_long_side": bias.SMALL_LONG_SIDE,
                "repeats": bias.REPEATS, "workers": args.workers, "retry_on_error": 1, "job_order_seed": 0,
                "bootstrap": {"n": N_BOOT, "seed": SEED, "unit": "condition within face"},
                "hypotheses": HYPOTHESES})
    collect(run_dir, args.batch, args.workers)
    finish_run(run_dir, analyze(run_dir, args.openai))
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
