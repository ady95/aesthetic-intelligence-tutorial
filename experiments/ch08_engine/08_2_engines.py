"""08-2 다섯 평가 엔진과 VLM을 실제 렌더에 돌린다: 무엇을 판정할 수 있고, 얼마나 안정적이며, 서로 겹치는가.

05-2 렌더 배치(합성 인물 30명 × 후보 12 = 360장, 원본 30장 포함, A1 재렌더 30장)에서
- G 형태 조화   : 온톨로지 v0.1 규칙 점수 (03-2 얼굴 측정 + 05-1 설계값 + 05-2 렌더 측정값, research 모드)
- I 목표 적합도 : 렌더 측정 강도(두께 + 0.5 산 높이, 30명 기준 z)와 고객 목표(0~4)의 거리
- V VLM         : 04장 절대 평가 프롬프트(abs_v1) 어울림 1~7, gpt-6.1-terra·sol × 3회
- S 집단 선호 · E 전문가 · P 개인 취향: A단계에는 사람 평가가 없으므로 "미관측"으로 기록 (08-4 가상 세계에서 검증)
VLM 호출: 이미지 390장(원본 30 + 렌더 330 + 재렌더 30) × 2모델 × 3회 = 2,340회, 순서 무작위. 합성 인물 이미지만 보낸다.

    uv sync --extra features
    uv run python experiments/ch08_engine/08_2_engines.py [--workers 8]
    uv run python experiments/ch08_engine/08_2_engines.py --resume results/<폴더>     # 실패 건만 다시
    uv run python experiments/ch08_engine/08_2_engines.py --analyze results/<폴더>    # 분석만

가설 (실행 전에 고정)
- H2-1 VLM 얼굴 안 반복 신뢰도: 얼굴 평균을 뺀 어울림의 반복 간 ICC(A,1)가 0.5 이상이다 (두 모델)
- H2-2 재렌더 민감도: 같은 디자인을 다시 렌더한 A1·A1r의 차이로 잰 렌더 잡음 SD가 얼굴 안 디자인 간 SD의
        0.5배 이하다 (G, 측정 강도, VLM 두 모델 모두)
- H2-3 중복도: VLM 어울림(3회 평균)과 G의 얼굴 안 Spearman 절댓값이 0.5 미만이다 (두 모델)
- H2-4 모델 간 일치: 두 VLM 어울림(3회 평균)의 얼굴 안 Spearman이 0.5 이상이다
- H2-5 화질 후광: VLM 어울림과 같은 응답의 이미지 자연스러움의 얼굴 안 Spearman이 0.5 미만이다 (두 모델)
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
from aesthetic_intel import engine as en
from aesthetic_intel import ontology as on
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED, icc_a1_matrix
from aesthetic_intel.vlm import ask_with_images, make_client

MODELS = ["gpt-6.1-terra", "gpt-6.1-sol"]
PRICES = {"gpt-6.1-terra": (1.00, 5.00), "gpt-6.1-sol": (2.00, 10.00)}  # USD / 1M 토큰, 기준일 2026-12-03 (04-2·07-4와 같은 단가표)
PRICE_DATE = "2026-12-03"
REPEATS = 3
DETAIL = "high"
HYPOTHESES = {
    "H2-1": "얼굴 평균을 뺀 VLM 어울림의 반복 ICC(A,1) ≥ 0.5 (두 모델)",
    "H2-2": "재렌더 잡음 SD ≤ 0.5 × 얼굴 안 디자인 간 SD (G, 측정 강도, VLM 두 모델)",
    "H2-3": "|얼굴 안 Spearman(VLM 어울림, G)| < 0.5 (두 모델)",
    "H2-4": "두 VLM 어울림의 얼굴 안 Spearman ≥ 0.5",
    "H2-5": "얼굴 안 Spearman(VLM 어울림, 이미지 자연스러움) < 0.5 (두 모델)",
}


# ---------------------------------------------------------------- 수집
def images(faces: list[str]) -> list[str]:
    """이미지 id: 후보 12 (원본 포함) + A1 재렌더."""
    out = []
    for f in faces:
        out += [f"{f}_before"] + [f"{f}_A{i}" for i in range(1, 7)] + [f"{f}_S{i}" for i in range(1, 6)] + [f"{f}_A1r"]
    return out


def _key(j: dict) -> tuple:
    return (j["model"], j["image"], j["rep"])


def collect(run_dir: Path, faces: list[str], workers: int) -> None:
    jobs = [{"model": m, "image": im, "rep": r} for m in MODELS for im in images(faces) for r in range(REPEATS)]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        done = {_key(d) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if d["ok"]}
    todo = [j for j in jobs if _key(j) not in done]
    print(f"호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_client(), threading.Lock()

    def one(j: dict) -> dict:
        rec = dict(j)
        img = en.RENDER_BATCH / f"{j['image']}.png"
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                r = ask_with_images(be.PROMPT, [img], model=j["model"], client=client, detail=DETAIL,
                                    schema=be.SCHEMA, schema_name="brow_rating")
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
            if i % 200 == 0 or not rec["ok"]:
                print(f"{i}/{len(todo)} {rec['model']} ok={rec['ok']} {rec.get('error', '')}", flush=True)


# ---------------------------------------------------------------- 분석
N_BOOT = 2000


def centered(s: pd.Series) -> pd.Series:
    """(face, cid) 색인 값에서 얼굴 평균을 뺀다."""
    return s - s.groupby(level="face").transform("mean")


def within_rho(x: pd.Series, y: pd.Series) -> dict:
    """얼굴 평균을 뺀 값끼리의 Spearman + 얼굴 단위 부트스트랩 95% CI."""
    j = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    j = j.assign(x=centered(j.x), y=centered(j.y))
    rho = float(stats.spearmanr(j.x, j.y).statistic)
    faces = j.index.get_level_values("face").unique().to_numpy()
    groups = {f: j.xs(f, level="face") for f in faces}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(N_BOOT):
        s = pd.concat([groups[f] for f in rng.choice(faces, len(faces))])
        bs.append(stats.spearmanr(s.x, s.y).statistic)
    return {"rho": rho, "ci": [float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))], "n": len(j)}


def within_icc(v: pd.DataFrame) -> dict:
    """후보 × 반복 행렬(얼굴 평균을 뺀 값)의 ICC(A,1) + 얼굴 단위 부트스트랩 CI. 원본 포함 12후보."""
    raw = v.pivot_table(index=["face", "image"], columns="rep", values="fit").dropna()
    m = raw - raw.groupby(level="face").transform("mean").mean(axis=1).to_numpy()[:, None]
    icc = icc_a1_matrix(m.to_numpy())
    faces = m.index.get_level_values("face").unique().to_numpy()
    groups = {f: m.xs(f, level="face").to_numpy() for f in faces}
    rng = np.random.default_rng(SEED)
    bs = [icc_a1_matrix(np.vstack([groups[f] for f in rng.choice(faces, len(faces))])) for _ in range(N_BOOT)]
    a = m.to_numpy()
    rep_sd = float(np.sqrt(((a - a.mean(1, keepdims=True)) ** 2).sum() / (a.shape[0] * (a.shape[1] - 1))))
    return {"icc_within": icc, "ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "icc_raw": icc_a1_matrix(raw.to_numpy()), "n": len(m), "rep_sd": rep_sd,
            "within_sd": float(m.mean(axis=1).std(ddof=1))}


def render_noise(x: pd.Series, name: str) -> dict:
    """A1·A1r 차이로 잰 렌더 잡음 SD(/√2) ÷ 얼굴 안 디자인 간 SD(렌더 11종, 원본·재렌더 제외)."""
    faces = sorted(x.index.get_level_values("face").unique())
    d = np.array([x.get((f, f"{f}_A1"), np.nan) - x.get((f, f"{f}_A1r"), np.nan) for f in faces])
    d = d[np.isfinite(d)]
    noise = float(np.std(d, ddof=1) / np.sqrt(2))
    keep = [not c.endswith(("_before", "r")) for c in x.index.get_level_values(1)]
    dsd = float(x[keep].groupby(level="face").std(ddof=1).mean())
    return {"signal": name, "pairs": len(d), "noise_sd": noise, "design_sd": dsd, "ratio": noise / dsd}


def _mi(s: pd.Series) -> pd.Series:
    faces = [c.split("_")[0] for c in s.index]
    return pd.Series(s.to_numpy(), index=pd.MultiIndex.from_arrays([faces, list(s.index)], names=["face", "cid"]),
                     name=s.name)


def real_engines() -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """G(재렌더 포함)와 측정 강도, 계획표. 색인 (face, cid)."""
    P, R, F = en.plan(), en.render_table(), en.face_table()
    rs = en.reasoner(F)
    G, _ = en.ontology_scores(rs, P, R, F)
    for f in en.face_ids():  # A1r: A1 설계값 + 재렌더 측정값
        row = P[P.candidate_id == f"{f}_A1"].iloc[0]
        fi = rs.evaluate(on.Case(face=F.loc[f].to_dict(), design=en.design_dict(row),
                                 measured=R.loc[f"{f}_A1r"].to_dict()), statuses=on.USABLE["research"])
        G[f"{f}_A1r"] = rs.score(fi)
    return _mi(G), _mi(en.measured_intensity(P, R, F)), P


def analyze(run_dir: Path) -> dict:
    v = en.vlm_ratings(run_dir)
    raw = pd.DataFrame(json.loads(x) for x in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines())
    v.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    G, inten, P = real_engines()
    dint = np.where(P.slot == "before", -1.5, (P.thickness - 0.5) / 0.3 + 0.5 * (P.archHeight - 0.5) / 0.3)
    design_int = _mi(pd.Series(dint, index=P.candidate_id.to_numpy()))
    vm = {m: v[v.model == m].groupby(["face", "image"])[["fit", "image_quality", "thickness", "arch"]].mean()
          .rename_axis(["face", "cid"]) for m in MODELS}
    cidx = design_int.index  # 후보 360 (원본 포함, 재렌더 제외)

    coverage = {"candidates": len(cidx), "G": int(G.reindex(cidx).notna().sum()),
                "I": int(inten.reindex(cidx).notna().sum()), "S": 0, "E": 0, "P": 0}
    for m in MODELS:
        coverage[f"V:{m}"] = int(vm[m].fit.reindex(cidx).notna().sum())
    rel = {m: within_icc(v[(v.model == m) & ~v.image.str.endswith("r")]) for m in MODELS}
    noise = [render_noise(G, "G"), render_noise(inten, "intensity")]
    for m in MODELS:
        rec = render_noise(vm[m].fit, f"V:{m}")
        rec["repeat_only_sd"] = rel[m]["rep_sd"] / np.sqrt(3)  # 3회 평균에 남는 반복 잡음
        noise.append(rec)
    pd.DataFrame(noise).to_csv(run_dir / "render_noise.csv", index=False, encoding="utf-8-sig")
    rho = {}
    for m in MODELS:
        f = vm[m].reindex(cidx)
        rho[f"V:{m}~G"] = within_rho(f.fit, G.reindex(cidx))
        rho[f"V:{m}~intensity"] = within_rho(f.fit, inten.reindex(cidx))
        rho[f"V:{m}~image_quality"] = within_rho(f.fit, f.image_quality)
        rho[f"V:{m}.thickness~intensity"] = within_rho(f.thickness, inten.reindex(cidx))
    rho["terra~sol"] = within_rho(vm[MODELS[0]].fit.reindex(cidx), vm[MODELS[1]].fit.reindex(cidx))
    rho["G~intensity"] = within_rho(G.reindex(cidx), inten.reindex(cidx))
    rho["intensity~design"] = within_rho(inten.reindex(cidx), design_int)
    rend = cidx[~cidx.get_level_values(1).str.endswith("_before")]
    rho["intensity~design(renders)"] = within_rho(inten.reindex(rend), design_int.reindex(rend))
    q = {m: vm[m].image_quality.reindex(cidx) for m in MODELS}
    isb = cidx.get_level_values(1).str.endswith("_before")
    quality = {m: {"before_mean": float(q[m][isb].mean()), "render_mean": float(q[m][~isb].mean()),
                   "render_le2": int((q[m][~isb] <= 2).sum())} for m in MODELS}
    pd.DataFrame([{"pair": k, **val} for k, val in rho.items()]).to_csv(run_dir / "within_rho.csv", index=False,
                                                                       encoding="utf-8-sig")
    before = {}
    for m in MODELS:
        fit = vm[m].fit.reindex(cidx)
        isb = fit.index.get_level_values(1).str.endswith("_before")
        rk = fit.groupby(level="face").rank(ascending=False, method="average")
        before[m] = {"before_minus_mean": float(centered(fit)[isb].mean()), "before_rank_mean": float(rk[isb].mean()),
                     "before_top1_faces": int((rk[isb] == 1).sum()),
                     "quality_le2": int((vm[m].image_quality.reindex(cidx) <= 2).sum())}
    cost = {}
    for m in MODELS:
        c = raw[(raw.model == m) & raw.ok]
        pin, pout = PRICES[m]
        usd = (c.input_tokens * pin + c.output_tokens * pout) / 1e6
        cost[m] = {"calls": len(c), "usd_total": float(usd.sum()), "usd_per_call": float(usd.mean()),
                   "usd_per_customer_1call": float(usd.mean() * 12),
                   "latency_ms_median": float(c.latency_ms.median()), "latency_ms_p95": float(c.latency_ms.quantile(0.95)),
                   "input_tokens_mean": float(c.input_tokens.mean()), "output_tokens_mean": float(c.output_tokens.mean())}
    h = {
        "H2-1": all(rel[m]["icc_within"] >= 0.5 for m in MODELS),
        "H2-2": all(r["ratio"] <= 0.5 for r in noise),
        "H2-3": all(abs(rho[f"V:{m}~G"]["rho"]) < 0.5 for m in MODELS),
        "H2-4": rho["terra~sol"]["rho"] >= 0.5,
        "H2-5": all(rho[f"V:{m}~image_quality"]["rho"] < 0.5 for m in MODELS),
    }
    expected = len(MODELS) * len(images(en.face_ids())) * REPEATS
    return {"n_ratings": len(v), "expected": expected, "missing_final": expected - len(v), "calls": len(raw),
            "failed_calls": int((~raw.ok.astype(bool)).sum()),
            "model_ids": sorted(raw.model_id.dropna().unique().tolist()), "coverage": coverage,
            "reliability": rel, "render_noise": noise, "quality": quality, "within_rho": rho, "before": before, "cost": cost,
            "hypotheses": {k: {"claim": HYPOTHESES[k], "supported": bool(val)} for k, val in h.items()}}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path)
    a = ap.parse_args()
    faces = en.face_ids()
    if a.analyze:
        run_dir = a.analyze
    else:
        run_dir = a.resume or start_run(
            "08_2_engines", models={"vlm": MODELS},
            data={"render_batch": en.RENDER_BATCH.name, "faces": len(faces), "images": len(images(faces))},
            params={"repeats": REPEATS, "detail": DETAIL, "prompt_version": be.PROMPT_VERSION,
                    "prompt_sha": be.prompt_sha256(), "prices_usd_per_1m": PRICES, "price_date": PRICE_DATE,
                    "hypotheses": HYPOTHESES})
        collect(run_dir, faces, a.workers)
    summary = analyze(run_dir)
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary["hypotheses"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
