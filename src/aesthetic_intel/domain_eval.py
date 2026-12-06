"""09장 분야 확장 VLM 평가: 수집과 얼굴 안 통계 (08-2 눈썹 평가와 같은 정의).

08-2 스크립트 안에 있던 수집·통계 함수를 분야를 인자로 받도록 옮긴 것이다.
정의는 08-2와 같다 — 얼굴 평균을 뺀 값끼리 비교하고, 신뢰구간은 얼굴 단위 부트스트랩이다.
합성 인물 이미지만 보낸다.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import domains as dm
from .config import DATA_DIR
from .reliability import SEED, icc_a1_matrix
from .vlm import ask_with_images, make_client

MODELS = ["gpt-6.1-terra", "gpt-6.1-sol"]
PRICES = {"gpt-6.1-terra": (1.00, 5.00), "gpt-6.1-sol": (2.00, 10.00)}  # USD / 1M 토큰 (08-2와 같은 단가표)
PRICE_DATE = "2026-12-03"
REPEATS = 3
DETAIL = "high"
N_BOOT = 2000


# ---------------------------------------------------------------- 렌더 배치
def latest_batch(domain: str) -> Path:
    bs = sorted(d for d in (DATA_DIR / "renders").glob(f"09_{domain}_2*") if (d / "manifest.json").exists())
    if not bs:
        raise FileNotFoundError(f"09_{domain} 렌더 배치 없음")
    return bs[-1]


def batch_images(batch: Path) -> tuple[dict[str, Path], dict]:
    """채택된 렌더 + 원본. 반환: (id → 경로, 배치 요약)."""
    m = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in m["rows"] if r.get("candidate_id")]
    acc = sorted({r["candidate_id"] for r in rows if r.get("accepted")})
    rejected_faces = sorted({r["face"] for r in m["rows"] if r.get("reason") == "analysis_rejected"})
    faces = [f for f in m["faces"] if f not in rejected_faces]
    imgs = {f"{f}_before": batch / f"{f}_before.png" for f in faces}
    imgs.update({c: batch / f"{c}.png" for c in acc})
    gate_fail = sorted({r["candidate_id"] for r in rows if r.get("ok") and not r.get("accepted")} - set(acc))
    exc = sorted({r["candidate_id"] for r in rows if not r.get("ok")} - set(acc) - set(gate_fail))
    info = {"batch": batch.name, "platform_commit": m["platform_commit"], "platform_dirty": m["platform_dirty"],
            "faces": len(faces), "analysis_rejected": rejected_faces, "accepted": len(acc),
            "gate_fail_excluded": gate_fail, "exception_excluded": exc, "render_minutes": m.get("minutes"),
            "engines": sorted({f"{r['mode']}:{r['engine']}:{r['model']}" for r in rows if r.get("ok")}),
            "client_ms_median": float(np.median([r["clientMs"] for r in rows if r.get("ok")]))}
    return dict(sorted(imgs.items())), info


def batch_specs(batch: Path) -> pd.DataFrame:
    """렌더 배치 manifest에 기록된 실제 사양 (후보 id 색인, 렌더가 된 후보만).

    후보 계획(lip_plan·hair_plan)의 난수는 얼굴 목록 안의 순번으로 정해지므로, --faces로 일부만 먼저 돌린 배치는
    전체 목록으로 다시 만든 계획표와 다를 수 있다. 분석은 항상 이 표를 기준으로 디자인을 붙인다.
    """
    m = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    rows = {}
    for r in m["rows"]:
        if r.get("candidate_id") and r.get("ok") and r["candidate_id"] not in rows:
            rows[r["candidate_id"]] = {"face": r["face"], "slot": r["slot"], "kind": r.get("kind"), **r["spec"]}
    d = pd.DataFrame.from_dict(rows, orient="index")
    if "color_id" in d and d.kind.eq("lip").any():
        d["tone"] = d.color_id.map(lambda c: dm.LIP_COLORS[c][1] if c in dm.LIP_COLORS else None)
        d["depth"] = d.color_id.map(lambda c: dm.LIP_COLORS[c][2] if c in dm.LIP_COLORS else None)
    return d


# ---------------------------------------------------------------- 수집
def spec(domain: str) -> tuple[str, dict, object]:
    """(프롬프트, 응답 스키마, 파서). domain: lip | hair | harmony."""
    if domain == "harmony":
        return dm.HARMONY_PROMPT, dm.HARMONY_SCHEMA, dm.parse_harmony
    return dm.domain_prompt(domain), dm.domain_schema(domain), lambda t: dm.parse_domain(domain, t)


def _key(j: dict) -> tuple:
    return (j["model"], j["image"], j["rep"])


def collect(run_dir: Path, domain: str, images: dict[str, Path], workers: int = 8) -> None:
    """이미지 × 모델 × 반복을 무작위 순서로 호출해 calls.jsonl에 덧붙인다. 성공한 키는 건너뛴다."""
    jobs = [{"model": m, "image": im, "rep": r} for m in MODELS for im in images for r in range(REPEATS)]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        done = {_key(d) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if d["ok"]}
    todo = [j for j in jobs if _key(j) not in done]
    print(f"호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_client(), threading.Lock()
    prompt, schema, parse = spec(domain)

    def one(j: dict) -> dict:
        rec = dict(j)
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                r = ask_with_images(prompt, [images[j["image"]]], model=j["model"], client=client, detail=DETAIL,
                                    schema=schema, schema_name=f"{domain}_rating")
                parse(r.text)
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


def raw_calls(run_dir: Path) -> pd.DataFrame:
    return pd.DataFrame(json.loads(x) for x in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines())


def ratings(run_dir: Path, domain: str) -> pd.DataFrame:
    """성공한 응답만, 같은 (model, image, rep)는 첫 성공 1건."""
    parse = spec(domain)[2]
    rows, seen = [], set()
    for d in map(json.loads, (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()):
        k = _key(d)
        if not d["ok"] or k in seen:
            continue
        seen.add(k)
        rows.append({"model": d["model"], "image": d["image"], "rep": d["rep"], "face": d["image"].split("_")[0],
                     **parse(d["text"])})
    return pd.DataFrame(rows)


def cost(raw: pd.DataFrame, per_customer: int = 12) -> dict:
    out = {}
    for m in MODELS:
        c = raw[(raw.model == m) & raw.ok.astype(bool)]
        pin, pout = PRICES[m]
        usd = (c.input_tokens * pin + c.output_tokens * pout) / 1e6
        out[m] = {"calls": len(c), "usd_total": float(usd.sum()), "usd_per_call": float(usd.mean()),
                  "usd_per_customer_1call": float(usd.mean() * per_customer),
                  "latency_ms_median": float(c.latency_ms.median()),
                  "input_tokens_mean": float(c.input_tokens.mean()), "output_tokens_mean": float(c.output_tokens.mean())}
    return out


# ---------------------------------------------------------------- 얼굴 안 통계 (08-2와 같은 정의)
def mi(s: pd.Series) -> pd.Series:
    """id 색인 → (face, cid) 색인."""
    faces = [c.split("_")[0] for c in s.index]
    return pd.Series(s.to_numpy(), index=pd.MultiIndex.from_arrays([faces, list(s.index)], names=["face", "cid"]),
                     name=s.name)


def centered(s: pd.Series) -> pd.Series:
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


def within_icc(v: pd.DataFrame, col: str = "fit") -> dict:
    """후보 × 반복 행렬(얼굴 평균을 뺀 값)의 ICC(A,1) + 얼굴 단위 부트스트랩 CI."""
    raw = v.pivot_table(index=["face", "image"], columns="rep", values=col).dropna()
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


def render_noise(x: pd.Series, slot: str, name: str, design: list[str]) -> dict:
    """<face>_<slot>과 <face>_<slot>r 차이로 잰 렌더 잡음 SD(/√2) ÷ 얼굴 안 디자인 간 SD(design 후보만)."""
    faces = sorted(x.index.get_level_values("face").unique())
    d = np.array([x.get((f, f"{f}_{slot}"), np.nan) - x.get((f, f"{f}_{slot}r"), np.nan) for f in faces])
    d = d[np.isfinite(d)]
    noise = float(np.std(d, ddof=1) / np.sqrt(2)) if len(d) > 1 else float("nan")
    keep = x.index.get_level_values(1).isin(design)
    dsd = float(x[keep].groupby(level="face").std(ddof=1).mean())
    return {"signal": name, "pairs": len(d), "noise_sd": noise, "design_sd": dsd, "ratio": noise / dsd}


def before_stats(fit: pd.Series) -> dict:
    """원본이 얼굴 안에서 몇 위인가 (어울림 3회 평균, 높을수록 1위)."""
    isb = fit.index.get_level_values(1).str.endswith("_before")
    rk = fit.groupby(level="face").rank(ascending=False, method="average")
    return {"before_minus_mean": float(centered(fit)[isb].mean()), "before_rank_mean": float(rk[isb].mean()),
            "before_top1_faces": int((rk[isb] == 1).sum()), "faces": int(isb.sum())}
