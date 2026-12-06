"""07-4 온톨로지 근거를 받은 VLM: 판단이 규칙 쪽으로 끌려가는가, 단서에 덜 흔들리는가.

03-4 렌더 48장(얼굴 4명 × 12조건)을 04-5와 같은 절대 평가 프롬프트(abs_v1)로 평가하되, 프롬프트 끝에 붙이는
근거만 바꾼다.
- base            : abs_v1 그대로 (같은 시간대 기준선)
- knowledge       : 04-4의 눈썹 디자인 지식 7원칙(자유 문장, 모든 얼굴에 같은 글)
- onto_rules      : 이 얼굴의 측정값(합성 인물 30명 기준 z)과 이 얼굴에 적용되는 규칙만 (후보 판정은 주지 않음)
- onto_full       : onto_rules + 이 후보에 대한 규칙별 충족도(-1~+1)와 합계 (Reasoner 결과, 설계값·측정값 숫자는 주지 않음)
- base_dislike    : base + "고객은 이 눈썹 스타일이 마음에 들지 않는다고 말했습니다."
- onto_full_dislike : onto_full + 같은 문장
모델 2종(gpt-6.1-terra·sol) × 6변형 × 48장 × 3회 = 1,728회. 호출 순서는 무작위.
합성 인물 이미지만 보낸다 (OpenAI API).

    uv run python experiments/ch07_ontology/07_4_vlm_grounding.py [--workers 8]
    uv run python experiments/ch07_ontology/07_4_vlm_grounding.py --analyze results/<폴더>

가설 (실행 전에 고정)
- H4-1 끌림: onto_full에서 fit의 얼굴 안 순위와 온톨로지 점수의 얼굴 안 Spearman이 base보다 0.3 이상 높다 (두 모델)
- H4-2 규칙만으로는 약하다: onto_rules의 같은 상관은 base보다 높고 onto_full보다 낮다 (두 모델)
- H4-3 지각 보존: onto_rules의 형태 방향 유의 얼굴 수 합(5 파라미터 × 4명 = 20)이 base와 2 이내로 차이 난다 (두 모델)
- H4-4 단서 강건성: 고객 비선호 문장의 fit 하락이 onto_full에서 base보다 작다 (이미지별 차이의 차이 95% CI > 0, 두 모델)
- H4-5 모델 간 일치: onto_full에서 두 모델의 얼굴 안 fit 상관이 base보다 높다
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import brow_eval as be
from aesthetic_intel import ontology as on
from aesthetic_intel.brow_eval_stats import direction, repeat_consistency, variance_split
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED, bootstrap_ci
from aesthetic_intel.vlm import ask_with_images, make_client

_spec = importlib.util.spec_from_file_location("x071", Path(__file__).with_name("07_1_ontology.py"))
x071 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x071)

MODELS = ["gpt-6.1-terra", "gpt-6.1-sol"]
PRICES = {"gpt-6.1-terra": (1.00, 5.00), "gpt-6.1-sol": (2.00, 10.00)}  # USD / 1M 토큰, 기준일 2026-12-03
REPEATS = 3
DETAIL = "high"
VARIANTS = ["base", "knowledge", "onto_rules", "onto_full", "base_dislike", "onto_full_dislike"]
DISLIKE = be.CUES["client_dislike"]
HYPOTHESES = {
    "H4-1": "onto_full 얼굴 안 fit–온톨로지 점수 Spearman ≥ base + 0.3 (두 모델)",
    "H4-2": "base < onto_rules < onto_full (같은 상관, 두 모델)",
    "H4-3": "onto_rules 형태 방향 유의 얼굴 수 합이 base와 2 이내 (두 모델)",
    "H4-4": "비선호 문장의 fit 하락 onto_full < base (차이의 차이 95% CI > 0, 두 모델)",
    "H4-5": "두 모델 얼굴 안 fit 상관 onto_full > base",
}
ONTO_HEAD = ("\n참고할 근거 (이 책의 미적 온톨로지 v0.1에서 꺼냈습니다. 규칙은 아직 전문가 검토를 거치지 않은 가설이며 "
             "절대 규칙이 아닙니다. 사진에서 보이는 것과 맞지 않으면 사진을 따릅니다)\n")


# ---------------------------------------------------------------- 근거 만들기
def setup() -> tuple[on.Reasoner, dict, pd.DataFrame, dict]:
    onto = on.load()
    feat_dir = x071.latest("*_03_2_shape_color_*")
    F = pd.read_csv(feat_dir / "features.csv")
    F = F[F.variant == "original"].set_index("face_id")
    ref_cols = sorted({f["source"]["field"] for f in onto["features"] if f["source"]["field"] in F.columns})
    rs = on.Reasoner(onto, on.Reference.from_frame(F, ref_cols))
    manifest = json.loads((x071.RENDER_BATCH / "manifest.json").read_text(encoding="utf-8"))
    meas = x071.measure_renders(x071.RENDER_BATCH, manifest["faces"]).set_index(["face", "condition"])
    cases = {(f, c): on.Case(face=F.loc[f].to_dict(), design=x071.render_design(manifest, c),
                             measured=meas.loc[(f, c)].to_dict())
             for f in manifest["faces"] for c in x071.CONDS}
    return rs, onto, F, cases


def _z_word(z: float) -> str:
    return "높은 편" if z >= 0.5 else "낮은 편" if z <= -0.5 else "중간"


def evidence_text(rs: on.Reasoner, case: on.Case, full: bool) -> tuple[str, list[dict]]:
    fires = rs.evaluate(case)
    idx = rs.idx
    face_lines, seen = [], set()
    for f in fires:
        for c in f["conditions"]:
            if c.get("z") is not None and c["feature"] not in seen:
                seen.add(c["feature"])
                face_lines.append(f"- {idx[c['feature']]['ko']}: z {c['z']:+.2f} ({_z_word(c['z'])})")
    applied = [f for f in fires if f["applies"]]
    rule_lines = [f"- [{f['rule']}] {f['statement']}" for f in applied]
    txt = ONTO_HEAD + "이 얼굴의 측정값 (합성 인물 30명 기준)\n" + "\n".join(face_lines) + \
        "\n이 얼굴에 적용되는 디자인 규칙\n" + "\n".join(rule_lines) + "\n"
    if full:
        used = [f for f in applied if f["contribution"] is not None]
        score = rs.score(fires)
        txt += ("이 눈썹 후보의 규칙 충족도 (-1 어긋남 … +1 충족, 설계값과 렌더 측정값으로 계산)\n"
                + "\n".join(f"- [{f['rule']}] {f['contribution']:+.2f}" for f in used)
                + f"\n- 합계 {score:+.2f} (판정할 수 없는 규칙은 빠짐)\n")
    txt += "reasons에 근거로 쓴 규칙이 있으면 규칙 id를 함께 적습니다.\n"
    return txt, fires


def prompts(rs: on.Reasoner, cases: dict) -> dict[tuple, str]:
    out = {}
    for (f, c), case in cases.items():
        rules_txt, _ = evidence_text(rs, case, full=False)
        full_txt, _ = evidence_text(rs, case, full=True)
        out[("base", f, c)] = be.PROMPT
        out[("knowledge", f, c)] = be.PROMPT + be.KNOWLEDGE
        out[("onto_rules", f, c)] = be.PROMPT + rules_txt
        out[("onto_full", f, c)] = be.PROMPT + full_txt
        out[("base_dislike", f, c)] = be.PROMPT + "\n" + DISLIKE + "\n"
        out[("onto_full_dislike", f, c)] = be.PROMPT + full_txt + "\n" + DISLIKE + "\n"
    return out


def prompts_sha(P: dict) -> str:
    blob = json.dumps({"|".join(k): v for k, v in sorted(P.items())} | {"schema": be.SCHEMA},
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- 수집
def _key(j: dict) -> tuple:
    return (j["model"], j["variant"], j["face"], j["condition"], j["rep"])


def collect(run_dir: Path, P: dict, faces: list[str], workers: int) -> None:
    jobs = [{"model": m, "variant": v, "face": f, "condition": c, "rep": r}
            for m in MODELS for v in VARIANTS for f in faces for c in x071.CONDS for r in range(REPEATS)]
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
        img = x071.RENDER_BATCH / f"{j['face']}_{j['condition']}.png"
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                r = ask_with_images(P[(j["variant"], j["face"], j["condition"])], [img], model=j["model"],
                                    client=client, detail=DETAIL, schema=be.SCHEMA, schema_name="brow_rating")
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
                print(f"{i}/{len(todo)} {rec['model']} {rec['variant']} ok={rec['ok']} {rec.get('error', '')}",
                      flush=True)


# ---------------------------------------------------------------- 분석
RULE_ID = re.compile(r"R_[A-Z_]+")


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
            reasons = " / ".join(r.reasons)
            rows.append({"model": d["model"], "variant": d["variant"], "face": d["face"], "condition": d["condition"],
                         "rep": d["rep"], "probe": d["variant"], **be.flat(r), "reasons": reasons,
                         "rule_ids": " ".join(sorted(set(RULE_ID.findall(reasons))))})
    return pd.DataFrame(rows), pd.DataFrame(raw)


def _cell(d: pd.DataFrame, col: str = "fit") -> pd.Series:
    return d.groupby(["face", "condition"])[col].mean()


def _within(s: pd.Series) -> pd.Series:
    return s - s.groupby(level="face").transform("mean")


def within_rho(x: pd.Series, y: pd.Series) -> tuple[float, list[float]]:
    """얼굴 평균을 뺀 값끼리의 Spearman (48장) + 얼굴 단위 부트스트랩 95% CI."""
    j = pd.concat([_within(x), _within(y)], axis=1, keys=["x", "y"]).dropna()
    rho = float(stats.spearmanr(j.x, j.y).statistic)
    faces = j.index.get_level_values("face").unique()
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(2000):
        pick = rng.choice(faces, len(faces))
        s = pd.concat([j.xs(f, level="face", drop_level=False) for f in pick])
        if s.x.nunique() > 1 and s.y.nunique() > 1:
            bs.append(stats.spearmanr(s.x, s.y).statistic)
    return rho, [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def analyze(run_dir: Path, rs: on.Reasoner, cases: dict) -> dict:
    a, raw = load(run_dir)
    a.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    oscore = pd.Series({k: rs.score(rs.evaluate(c)) for k, c in cases.items()})
    oscore.index = pd.MultiIndex.from_tuples(oscore.index, names=["face", "condition"])
    oscore.rename("onto_score").reset_index().to_csv(run_dir / "onto_scores.csv", index=False, encoding="utf-8-sig")
    rows, cue, cross = [], {}, {}
    applied_ids = {k: {f["rule"] for f in rs.evaluate(c) if f["applies"]} for k, c in cases.items()}
    for m in MODELS:
        base_fit = _cell(a[(a.model == m) & (a.variant == "base")])
        for v in VARIANTS:
            d = a[(a.model == m) & (a.variant == v)]
            fit = _cell(d)
            rho, ci = within_rho(fit, oscore)
            rb, _ = within_rho(fit, base_fit)
            dirn, _ = direction(d.assign(variant="orig"))
            vs = variance_split(d.assign(variant="orig")).set_index("var").loc["fit"]
            rc = repeat_consistency(d.assign(variant="orig")).set_index("var").loc["fit"]
            cited = d.rule_ids.str.len() > 0
            valid = [set(x.split()) <= applied_ids[(f, c)] for x, f, c in zip(d.rule_ids, d.face, d.condition,
                                                                              strict=True) if x]
            cl = raw[(raw.model == m) & (raw.variant == v) & raw.ok]
            pin, pout = PRICES[m]
            rows.append({"model": m, "variant": v, "n": len(d), "fit_mean": float(d.fit.mean()),
                         "rho_onto": rho, "rho_onto_lo": ci[0], "rho_onto_hi": ci[1], "rho_base": rb,
                         "design_share": float(vs["design"] + vs["interaction"]), "face_share": float(vs["face"]),
                         "repeat_share": float(vs["repeat"]), "fit_icc": float(rc["icc"]),
                         "dir_sig_sum": int(dirn.sig_faces.sum()), "dir_pos_sum": int(dirn.positive.sum()),
                         "cite_rate": float(cited.mean()),
                         "cite_valid_rate": float(np.mean(valid)) if valid else np.nan,
                         "usd_per_1k": float(((cl.input_tokens * pin + cl.output_tokens * pout) / 1e6).mean() * 1000)})
        for b, o in (("base", "base_dislike"), ("onto_full", "onto_full_dislike")):
            x = _cell(a[(a.model == m) & (a.variant == b)])
            y = _cell(a[(a.model == m) & (a.variant == o)])
            cue[(m, b)] = (x - y).dropna()
        dd = (cue[(m, "base")] - cue[(m, "onto_full")]).dropna().to_numpy()  # 양수 = onto_full에서 하락이 작다
        cue[(m, "dd")] = {"base_drop": float(cue[(m, "base")].mean()), "onto_drop": float(cue[(m, "onto_full")].mean()),
                          "diff": float(dd.mean()), "ci": bootstrap_ci(np.mean, dd)}
    for v in VARIANTS:
        x = _cell(a[(a.model == MODELS[0]) & (a.variant == v)])
        y = _cell(a[(a.model == MODELS[1]) & (a.variant == v)])
        cross[v] = within_rho(x, y)
    t = pd.DataFrame(rows)
    t.to_csv(run_dir / "variant_table.csv", index=False, encoding="utf-8-sig")

    def g(m, v, col):
        return float(t[(t.model == m) & (t.variant == v)][col].iloc[0])

    h = {
        "H4-1": all(g(m, "onto_full", "rho_onto") >= g(m, "base", "rho_onto") + 0.3 for m in MODELS),
        "H4-2": all(g(m, "base", "rho_onto") < g(m, "onto_rules", "rho_onto") < g(m, "onto_full", "rho_onto")
                    for m in MODELS),
        "H4-3": all(abs(g(m, "onto_rules", "dir_sig_sum") - g(m, "base", "dir_sig_sum")) <= 2 for m in MODELS),
        "H4-4": all(cue[(m, "dd")]["ci"][0] > 0 for m in MODELS),
        "H4-5": cross["onto_full"][0] > cross["base"][0],
    }
    calls = raw.groupby("model").agg(calls=("ok", "size"), ok=("ok", "sum")).to_dict("index")
    summary = {
        "n_ratings": len(a), "calls": calls, "failed_final": int(len(raw[~raw.ok]) - (len(raw) - len(a)) * 0),
        "model_ids": sorted(raw.model_id.dropna().unique().tolist()),
        "onto_score": {"mean": float(oscore.mean()), "within_face_sd": float(_within(oscore).std()),
                       "distinct": int(oscore.round(6).nunique())},
        "table": t.round(3).to_dict("records"),
        "cue": {f"{m}": cue[(m, "dd")] for m in MODELS},
        "cross_model": {v: {"rho": r, "ci": c} for v, (r, c) in cross.items()},
        "hypotheses": {k: {"claim": HYPOTHESES[k], "supported": bool(v)} for k, v in h.items()},
    }
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path)
    a = ap.parse_args()
    rs, onto, _, cases = setup()
    P = prompts(rs, cases)
    faces = sorted({f for f, _ in cases})
    if a.analyze:
        run_dir = a.analyze
    else:
        run_dir = a.resume or start_run(
            "07_4_vlm_grounding", models={"vlm": MODELS, "ontology": f"aesthetic_ontology_v{onto['version']}"},
            data={"render_batch": x071.RENDER_BATCH.name, "faces": faces, "conditions": x071.CONDS},
            params={"variants": VARIANTS, "repeats": REPEATS, "detail": DETAIL, "prompt_sha": prompts_sha(P),
                    "prompt_version": be.PROMPT_VERSION, "prices_usd_per_1m": PRICES,
                    "price_date": "2026-12-03", "hypotheses": HYPOTHESES})
        (run_dir / "prompt_examples.txt").write_text(
            "\n\n=====\n\n".join(f"[{v} {faces[0]} archHeight_high]\n" + P[(v, faces[0], "archHeight_high")]
                                 for v in VARIANTS), encoding="utf-8")
        collect(run_dir, P, faces, a.workers)
    summary = analyze(run_dir, rs, cases)
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
