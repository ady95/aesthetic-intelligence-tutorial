"""07-5 설명 가능성과 유지보수: 규칙 설명은 어디까지 추적되고, 원인을 가리키며, 고치기 쉬운가.

    uv sync --extra ontology --extra features
    uv run python experiments/ch07_ontology/07_5_explain_maintain.py

대상: 05-1 후보 설계(30명 × 12)와 03-4 렌더(4명 × 12)에 v0.1 규칙을 적용한 결과 (07-1과 같은 입력).
1. 추적 가능성: 기여한 규칙마다 규칙 → 출처 → 근거(검증 여부) → 사용 특성(측정 장·신뢰도) → 검토 상태를 따라간다.
   '구조상 추적'(연결이 끊기지 않음)과 '품질까지 추적'(검증된 근거 + 신뢰할 수 있는 특성 + 사람 승인 또는 데이터 지지)을 나눈다.
2. 충실도: (가) 가법성 — 기여가 가장 큰 규칙을 빼면 점수가 정확히 그 기여만큼 바뀌는가
   (나) 원인 정밀도 — 렌더 10조건(파라미터 하나만 바꿈)에서 기본 대비 규칙 기여 변화 중, 바꾼 파라미터와 관련된 규칙의 몫
   (다) VLM 인용 — 07-4 onto_full에서 VLM이 reasons에 쓴 규칙 id가 실제로 이 얼굴에 적용되는 규칙인가,
        인용된 규칙의 |기여|가 인용되지 않은 적용 규칙보다 큰가
3. 유지보수: 편집 3종(문턱 조정, LLM 대기열 규칙 추가, 규칙 폐기)을 사본에 적용해 바뀐 JSON 줄 수, 검사 통과,
   전체 후보 재계산 시간, 점수가 바뀐 후보 수, 얼굴별 1순위가 바뀐 얼굴 수를 잰다.
   같은 변경을 VLM 프롬프트 지식으로 했다면 필요한 재평가(렌더 48장 × 2모델 × 3회)의 비용·시간을 07-4 실측으로 환산한다.

가설 (실행 전에 고정)
- H5-1 구조상 추적: 모든 기여(100%)가 규칙 → 출처 → 근거 → 특성의 측정 장까지 끊기지 않고 이어진다
- H5-2 품질까지 추적: 검증된 근거와 신뢰할 수 있는 특성(reliable·exact)만으로 이어지는 기여는 절반 미만이다
- H5-3 가법성: 상위 규칙을 뺀 점수 변화와 그 규칙 기여의 차이가 모든 사례에서 1e-9 미만이다
- H5-4 원인 정밀도: 렌더 10조건 평균 원인 정밀도가 0.5 미만이다 (측정 규칙의 잡음 때문)
- H5-5 유지보수: 편집 3종 모두 형식·참조·이력 검사를 통과하고, 영향 재계산이 1초 미만이다
- H5-6 VLM 인용: 07-4 onto_full에서 VLM이 인용한 규칙 id의 90% 이상이 그 얼굴에 적용되는 규칙이다 (두 모델)
"""

from __future__ import annotations

import copy
import difflib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aesthetic_intel import ontology as on
from aesthetic_intel import pafd
from aesthetic_intel.records import finish_run, start_run

_spec = importlib.util.spec_from_file_location("x071", Path(__file__).with_name("07_1_ontology.py"))
x071 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x071)

QUALITY_FEATURE = {"reliable", "exact"}
QUALITY_EVIDENCE = {"yes", "partial"}
QUALITY_REVIEW = {"expert_approved", "data_supported"}
# 렌더 조건의 파라미터 → 그 파라미터를 바꾸면 움직여야 할 규칙 권고 특성
RELEVANT = {
    "thickness": {"F_D_THICKNESS", "F_SEG_AREA"},
    "length": {"F_D_LENGTH", "F_SEG_LENGTH", "F_SEG_TAIL_RULE"},
    "archHeight": {"F_D_ARCH", "F_SEG_ARCH", "F_SEG_PEAK_REL", "F_SEG_CURVATURE"},
    "angle": {"F_D_ANGLE", "F_SEG_ANGLE", "F_SEG_TAIL_RULE"},
    "density": {"F_D_DENSITY", "F_SEG_FILL", "F_SEG_SKIN_CONTRAST", "F_BROW_HAIR_DL", "F_SEG_LIGHTNESS"},
}
VLM_CALLS_PER_REEVAL = 48 * 2 * 3
TODAY = "2026-12-06"
HYPOTHESES = {
    "H5-1": "기여 100%가 규칙 → 출처 → 근거 → 특성 측정 장까지 이어진다",
    "H5-2": "검증된 근거 + reliable·exact 특성만으로 이어지는 기여 < 50%",
    "H5-3": "상위 규칙 삭제 점수 변화 − 기여 < 1e-9 (모든 사례)",
    "H5-4": "렌더 10조건 평균 원인 정밀도 < 0.5",
    "H5-5": "편집 3종 검사 통과 + 영향 재계산 < 1초",
    "H5-6": "07-4 onto_full VLM 인용 규칙 id의 90% 이상이 적용 규칙 (두 모델)",
}


def build_cases(onto: dict) -> tuple[on.Reasoner, list, list, on.Reference]:
    feat_dir = x071.latest("*_03_2_shape_color_*")
    F = pd.read_csv(feat_dir / "features.csv")
    F = F[F.variant == "original"].set_index("face_id")
    ref_cols = sorted({f["source"]["field"] for f in onto["features"] if f["source"]["field"] in F.columns})
    ref = on.Reference.from_frame(F, ref_cols)
    plan = pafd.candidate_plan(list(F.index), seed=0)
    plan_cases = []
    for _, row in plan.iterrows():
        d = {} if row.slot == "before" else {k: row[k] for k in x071.DESIGN_PARAMS if k in row and pd.notna(row[k])}
        plan_cases.append((row.face_id, row.slot, on.Case(face=F.loc[row.face_id].to_dict(), design=d)))
    manifest = json.loads((x071.RENDER_BATCH / "manifest.json").read_text(encoding="utf-8"))
    meas = x071.measure_renders(x071.RENDER_BATCH, manifest["faces"])
    render_cases = [(r["face"], r["condition"], on.Case(face=F.loc[r["face"]].to_dict(),
                                                        design=x071.render_design(manifest, r["condition"]),
                                                        measured=r.to_dict()))
                    for _, r in meas.iterrows()]
    return on.Reasoner(onto, ref), plan_cases, render_cases, ref


# ---------------------------------------------------------------- 1. 추적
def trace(onto: dict, rs: on.Reasoner, cases: list) -> pd.DataFrame:
    idx = on.index(onto)
    rows = []
    for face, cand, case in cases:
        for f in rs.evaluate(case):
            if f["contribution"] is None:
                continue
            r = idx[f["rule"]]
            evs = [idx.get(e) for e in r["evidence"]]
            feats = [idx[x["feature"]] for x in r["if"]] + [idx[x["feature"]] for x in f["recommendations"]
                                                           if x["score"] is not None]
            linked = (bool(r["source"]["ref"]) and len(evs) > 0 and all(e is not None for e in evs)
                      and all(ft["source"]["chapter"] not in ("", "-") for ft in feats))
            ev_ok = any(e["verified"] in QUALITY_EVIDENCE for e in evs if e)
            ft_ok = all(ft["reliability"] in QUALITY_FEATURE for ft in feats)
            rows.append({"face": face, "candidate": cand, "rule": f["rule"], "contribution": f["contribution"],
                         "linked": linked, "evidence_verified": ev_ok, "features_reliable": ft_ok,
                         "reviewed": r["review_status"] in QUALITY_REVIEW,
                         "weak_features": " ".join(sorted({ft["id"] for ft in feats
                                                           if ft["reliability"] not in QUALITY_FEATURE}))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. 충실도
def additivity(rs: on.Reasoner, cases: list) -> dict:
    errs = []
    for _, _, case in cases:
        fires = rs.evaluate(case)
        used = [f for f in fires if f["contribution"] is not None]
        if not used:
            continue
        top = max(used, key=lambda f: abs(f["contribution"]))
        rest = rs.evaluate(case, rules=[f["rule"] for f in fires if f["rule"] != top["rule"]])
        errs.append(abs((rs.score(fires) - rs.score(rest)) - top["contribution"]))
    return {"cases": len(errs), "max_abs_error": float(max(errs))}


def cause_precision(onto: dict, rs: on.Reasoner, render_cases: list) -> pd.DataFrame:
    idx = on.index(onto)
    then_feats = {r["id"]: {t["feature"] for t in r["then"]} for r in onto["rules"]}
    contrib = {}
    for face, cond, case in render_cases:
        contrib[(face, cond)] = {f["rule"]: (f["contribution"] or 0.0) for f in rs.evaluate(case)}
    rows = []
    for (face, cond), c in contrib.items():
        if cond in ("base", "before"):
            continue
        param = cond.rsplit("_", 1)[0]
        base = contrib[(face, "base")]
        delta = {k: c[k] - base.get(k, 0.0) for k in c}
        tot = sum(abs(v) for v in delta.values())
        rel = sum(abs(v) for k, v in delta.items() if then_feats[k] & RELEVANT[param])
        kind_of = {k: ("design" if all(idx[t]["kind"] == "design" for t in then_feats[k]) else "measured")
                   for k in delta}
        rows.append({"face": face, "condition": cond, "param": param, "total_change": tot, "relevant_change": rel,
                     "precision": rel / tot if tot > 1e-12 else np.nan,
                     "measured_change": sum(abs(v) for k, v in delta.items() if kind_of[k] == "measured"),
                     "changed_rules": " ".join(k for k, v in delta.items() if abs(v) > 1e-9)})
    return pd.DataFrame(rows)


def vlm_citation(rs: on.Reasoner, render_cases: list) -> dict:
    runs = sorted(p for p in x071.RESULTS_DIR.glob("*_07_4_vlm_grounding_*") if (p / "ratings.csv").exists())
    if not runs:
        return {"source": None}
    a = pd.read_csv(runs[-1] / "ratings.csv").fillna({"rule_ids": ""})
    fires = {(f, c): {x["rule"]: x for x in rs.evaluate(case)} for f, c, case in render_cases}
    out = {"source": runs[-1].name}
    for m, d in a[a.variant == "onto_full"].groupby("model"):
        cited_n = valid_n = 0
        cited_abs, uncited_abs, sign_rows = [], [], []
        for r in d.itertuples():
            fs = fires[(r.face, r.condition)]
            applied = {k for k, v in fs.items() if v["applies"]}
            ids = set(r.rule_ids.split()) if r.rule_ids else set()
            cited_n += len(ids)
            valid_n += len(ids & applied)
            for k in applied:
                c = fs[k]["contribution"]
                if c is None:
                    continue
                (cited_abs if k in ids else uncited_abs).append(abs(c))
                if k in ids:
                    sign_rows.append({"contribution": c, "fit": r.fit})
        sr = pd.DataFrame(sign_rows)
        out[m] = {"ratings": len(d), "cite_rate": float((d.rule_ids.str.len() > 0).mean()),
                  "cited_ids": cited_n, "valid_share": valid_n / cited_n if cited_n else np.nan,
                  "abs_contrib_cited": float(np.mean(cited_abs)) if cited_abs else np.nan,
                  "abs_contrib_uncited": float(np.mean(uncited_abs)) if uncited_abs else np.nan,
                  "fit_when_cited_negative": float(sr[sr.contribution < 0].fit.mean()) if len(sr) else np.nan,
                  "fit_when_cited_positive": float(sr[sr.contribution > 0].fit.mean()) if len(sr) else np.nan}
    return out


# ---------------------------------------------------------------- 3. 유지보수
def scores(rs: on.Reasoner, cases: list) -> pd.Series:
    return pd.Series({(f, c): rs.score(rs.evaluate(case)) for f, c, case in cases})


def edits(onto: dict) -> dict[str, dict]:
    e1 = copy.deepcopy(onto)
    r = next(x for x in e1["rules"] if x["id"] == "R_ARCH_MODERATE")
    r["then"][0].update({"min": 0.30, "max": 0.60})
    r["history"].append({"date": TODAY, "status": r["review_status"], "by": "author",
                         "note": "07-5 편집 예시: 권장 범위 0.35~0.65 → 0.30~0.60"})
    e2 = copy.deepcopy(onto)
    e2["rules"].append({
        "id": "R_ROUND_FACE_ARCH_LLM", "statement": "둥근(짧은) 얼굴은 아치를 조금 높여 세로 길이감을 준다",
        "if": [{"feature": "F_FACE_ASPECT", "op": "<=", "value": -0.5, "scale": "z"}],
        "then": [{"feature": "F_D_ARCH", "kind": "increase"}],
        "because": [], "source": {"type": "llm_draft", "ref": "07-2 안정 원자 (gpt-6.1-sol·deepseek-v4-pro)"},
        "confidence": "low", "review_status": "draft", "evidence": ["EV_FIELD_0404"],
        "operational": {"status": "full", "note": "얼굴 기하 조건 + 설계값 권고"},
        "history": [{"date": TODAY, "status": "draft", "by": "llm_extraction", "note": "07-2 대기열에서 추가"}]})
    e3 = copy.deepcopy(onto)
    r = next(x for x in e3["rules"] if x["id"] == "R_COLOR_HAIR")
    on.transition(r, "deprecated", by="author", date=TODAY, note="07-5 편집 예시: 폐기")
    return {"threshold": e1, "add_llm_rule": e2, "deprecate": e3}


def maintenance(onto: dict, ref: on.Reference, plan_cases: list, render_cases: list, vlm_cost: dict) -> pd.DataFrame:
    base_rs = on.Reasoner(onto, ref)
    base_plan, base_render = scores(base_rs, plan_cases), scores(base_rs, render_cases)
    before = json.dumps(onto, ensure_ascii=False, indent=2).splitlines()
    rows = []
    for name, e in edits(onto).items():
        after = json.dumps(e, ensure_ascii=False, indent=2).splitlines()
        diff = [x for x in difflib.unified_diff(before, after, lineterm="", n=0)
                if x[:1] in "+-" and not x.startswith(("+++", "---"))]
        t0 = time.perf_counter()
        rs = on.Reasoner(e, ref)
        statuses = on.USABLE["research"]
        sp = pd.Series({(f, c): rs.score(rs.evaluate(case, statuses=statuses)) for f, c, case in plan_cases})
        sr = pd.Series({(f, c): rs.score(rs.evaluate(case, statuses=statuses)) for f, c, case in render_cases})
        dt = time.perf_counter() - t0
        top_b = base_plan.drop(index=[k for k in base_plan.index if k[1] == "before"]).groupby(level=0).idxmax()
        top_a = sp.drop(index=[k for k in sp.index if k[1] == "before"]).groupby(level=0).idxmax()
        rows.append({"edit": name, "json_lines_changed": len(diff), "schema_errors": len(on.schema_errors(e)),
                     "integrity_errors": len(on.integrity_errors(e)), "history_errors": len(on.history_errors(e)),
                     "recompute_s": dt, "cases": len(sp) + len(sr),
                     "plan_changed": int(((sp - base_plan).abs() > 1e-9).sum()),
                     "render_changed": int(((sr - base_render).abs() > 1e-9).sum()),
                     "faces_top1_changed": int((top_a != top_b).sum()),
                     "vlm_reeval_calls": VLM_CALLS_PER_REEVAL, **vlm_cost})
    return pd.DataFrame(rows)


def vlm_cost() -> dict:
    runs = sorted(p for p in x071.RESULTS_DIR.glob("*_07_4_vlm_grounding_*") if (p / "variant_table.csv").exists())
    if not runs:
        return {"vlm_reeval_usd": np.nan, "vlm_reeval_min_at_8": np.nan}
    t = pd.read_csv(runs[-1] / "variant_table.csv")
    raw = [json.loads(x) for x in (runs[-1] / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    lat = np.mean([d["latency_ms"] for d in raw if d.get("ok") and d["variant"] == "onto_full"]) / 1000
    usd = float(t[t.variant == "onto_full"].usd_per_1k.mean()) / 1000 * VLM_CALLS_PER_REEVAL
    return {"vlm_reeval_usd": usd, "vlm_reeval_min_at_8": lat * VLM_CALLS_PER_REEVAL / 8 / 60,
            "vlm_source": runs[-1].name}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    onto = on.load()
    rs, plan_cases, render_cases, ref = build_cases(onto)
    run_dir = start_run("07_5_explain_maintain", models={"ontology": f"aesthetic_ontology_v{onto['version']}"},
                        data={"render_batch": x071.RENDER_BATCH.name, "plan": "pafd.candidate_plan(30명, seed 0)"},
                        params={"relevant": {k: sorted(v) for k, v in RELEVANT.items()}, "hypotheses": HYPOTHESES})
    tr = trace(onto, rs, plan_cases + render_cases)
    tr.to_csv(run_dir / "trace.csv", index=False, encoding="utf-8-sig")
    quality = tr.evidence_verified & tr.features_reliable
    add = additivity(rs, plan_cases + render_cases)
    cp = cause_precision(onto, rs, render_cases)
    cp.to_csv(run_dir / "cause_precision.csv", index=False, encoding="utf-8-sig")
    cite = vlm_citation(rs, render_cases)
    vc = vlm_cost()
    mt = maintenance(onto, ref, plan_cases, render_cases, vc)
    mt.to_csv(run_dir / "maintenance.csv", index=False, encoding="utf-8-sig")
    weak = tr[~tr.features_reliable].weak_features.str.split().explode().value_counts()
    by_param = cp.groupby("param").agg(precision=("precision", "mean"), total=("total_change", "mean"),
                                       measured=("measured_change", "mean"))
    models = [m for m in cite if m != "source"]
    h = {
        "H5-1": bool(tr.linked.all()),
        "H5-2": bool(quality.mean() < 0.5),
        "H5-3": bool(add["max_abs_error"] < 1e-9),
        "H5-4": bool(cp.precision.mean() < 0.5),
        "H5-5": bool(((mt.schema_errors + mt.integrity_errors + mt.history_errors) == 0).all()
                     and (mt.recompute_s < 1).all()),
        "H5-6": bool(models and all(cite[m]["valid_share"] >= 0.9 for m in models)) if models else None,
    }
    summary = {
        "trace": {"contributions": len(tr), "linked": float(tr.linked.mean()),
                  "evidence_verified": float(tr.evidence_verified.mean()),
                  "features_reliable": float(tr.features_reliable.mean()), "quality_chain": float(quality.mean()),
                  "reviewed": float(tr.reviewed.mean()), "weak_feature_uses": weak.to_dict(),
                  "by_rule": tr.groupby("rule").agg(n=("rule", "size"), feat_ok=("features_reliable", "mean"))
                  .round(3).to_dict("index")},
        "additivity": add,
        "cause_precision": {"conditions": len(cp), "mean": float(cp.precision.mean()),
                            "no_change": int(cp.precision.isna().sum()),
                            "by_param": by_param.round(3).to_dict("index")},
        "vlm_citation": cite, "maintenance": mt.round(4).to_dict("records"),
        "hypotheses": {k: {"claim": HYPOTHESES[k], "supported": v} for k, v in h.items()},
    }
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
