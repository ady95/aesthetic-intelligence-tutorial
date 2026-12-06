"""07-1 Aesthetic Ontology v0.1 설계 검사: 형식·참조·운용 가능성·RDF 왕복, 실제 후보에 대한 규칙 적용 범위.

온톨로지 v0.1은 이 책의 앞 장에서 이미 정의한 것만으로 만들었다.
- 용어·인상: 03-3 의미 공간 개념층, 04-4 현장 원칙
- 특성: 03-1·03-2 측정값(신뢰도 포함), 05-1 후보 설계 파라미터, 04 VLM 평가 항목, 05-4 사전 문진
- 규칙: 04-4 눈썹 디자인 지식 7개 원칙을 조건 → 권고 형태로 나눈 12개 + 문진 규칙 1개

검사
1. JSON Schema 형식, id 참조, 운용 가능성 표시의 모순
2. 03-2 반복 신뢰도 표와 온톨로지의 신뢰도 표시 대조
3. JSON → RDF(Turtle) → JSON 왕복이 원본과 같은가
4. 규칙 적용 범위: 05-1 후보 설계(30명 × 12)와 03-4 렌더(4명 × 12, 렌더 결과를 03-2 방식으로 재측정)

    uv run python experiments/ch07_ontology/07_1_ontology.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aesthetic_intel import ontology as on
from aesthetic_intel import pafd
from aesthetic_intel.config import DATA_DIR, RESULTS_DIR
from aesthetic_intel.records import finish_run, start_run

RENDER_BATCH = DATA_DIR / "renders" / "03_4_20261203_122903"
CONDS = ["before", "base", "thickness_low", "thickness_high", "length_low", "length_high",
         "archHeight_low", "archHeight_high", "angle_low", "angle_high", "density_low", "density_high"]
DESIGN_PARAMS = ["thickness", "length", "archHeight", "angle", "density", "shape", "technique", "pigment"]
RELIABLE_CI_LOW = 0.75  # 03-3 측정층 선정 기준과 같다
HYPOTHESES = {
    "H1-1": "규칙 13개 중 조건과 권고를 모두 지금 측정값으로 판정할 수 있는 규칙이 절반 이상이다",
    "H1-2": "JSON → RDF(Turtle) → JSON 왕복 변환이 원본과 같다 (무손실)",
    "H1-3": "05-1 후보 설계(얼굴당 원본 제외 11개)에서 규칙 점수가 서로 다른 값의 수가 얼굴 평균 6개 이상이다",
    "H1-4": "03-4 렌더의 디자인 변화 10조건 중 기본(base)과 규칙 점수가 다른 조건이 얼굴 평균 5개 이상이다",
}


def latest(pattern: str) -> Path:
    runs = sorted(RESULTS_DIR.glob(pattern))
    if not runs:
        raise FileNotFoundError(pattern)
    return runs[-1]


# ---------------------------------------------------------------- 신뢰도 대조
def reliability_check(onto: dict, rel_csv: Path) -> pd.DataFrame:
    r = pd.read_csv(rel_csv)
    rows = []
    for f in onto["features"]:
        name = f["source"]["field"]
        x = r[r.feature == name]
        if x.empty:
            rows.append({"feature": f["id"], "field": name, "declared": f["reliability"], "tests": 0,
                         "min_ci_low": np.nan, "table": "not_in_table", "match": None})
            continue
        lo = float(x.icc_ci_low.min())
        table = "reliable" if lo >= RELIABLE_CI_LOW else "unreliable"
        declared = f["reliability"]
        match = (declared == table) or (declared == "redundant")
        rows.append({"feature": f["id"], "field": name, "declared": declared, "tests": len(x), "min_ci_low": lo,
                     "table": table, "match": match})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 렌더 재측정 (03-2 방식)
def measure_renders(batch: Path, faces: list[str]) -> pd.DataFrame:
    cache = DATA_DIR / "features" / f"{batch.name}_full.csv"
    if cache.exists():
        return pd.read_csv(cache)
    from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
    from aesthetic_intel.features.brow_seg import FaceParser
    from aesthetic_intel.features.seg_shape import shape_color_features

    rows = []
    parser = FaceParser()
    with LandmarkDetector() as det:
        for f in faces:
            for c in CONDS:
                rgb = load_rgb(batch / f"{f}_{c}.png")
                feats, lm, labels = extract(rgb, det, parser)
                if lm is not None:
                    feats.update(shape_color_features(rgb, lm, labels, feats))
                rows.append({"face": f, "condition": c, **feats})
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def render_design(manifest: dict, cond: str) -> dict:
    if cond == "before":
        return {}
    d = {**manifest["base_design"]["params"], "technique": manifest["base_design"]["technique"],
         "pigment": manifest["base_design"]["pigment"]}
    if cond != "base":
        p, lv = cond.rsplit("_", 1)
        d[p] = manifest["levels"][p][0 if lv == "low" else 1]
    return d


# ---------------------------------------------------------------- 규칙 적용
def apply_rules(rs: on.Reasoner, cases: list[tuple[str, str, on.Case]]) -> pd.DataFrame:
    rows = []
    for face, cand, case in cases:
        fi = rs.evaluate(case)
        for f in fi:
            n_eval = sum(r["score"] is not None for r in f["recommendations"])
            rows.append({"face": face, "candidate": cand, "rule": f["rule"], "applies": f["applies"],
                         "n_recs": len(f["recommendations"]), "n_evaluable": n_eval,
                         "contribution": f["contribution"]})
    return pd.DataFrame(rows)


def score_table(fires: pd.DataFrame) -> pd.DataFrame:
    s = fires.groupby(["face", "candidate"]).contribution.apply(lambda x: float(x.dropna().sum()))
    n = fires.groupby(["face", "candidate"]).contribution.apply(lambda x: int(x.notna().sum()))
    return pd.DataFrame({"score": s, "rules_used": n}).reset_index()


def design_coverage(onto: dict) -> pd.DataFrame:
    idx = on.index(onto)
    rows = []
    for p in DESIGN_PARAMS:
        fids = [f["id"] for f in onto["features"] if f["kind"] == "design" and f["source"]["field"] == p]
        touching = [r["id"] for r in onto["rules"]
                    if any(t["feature"] in fids for t in r["then"])]
        operational = [r for r in touching if idx[r]["operational"]["status"] != "none"]
        rows.append({"param": p, "rules": len(touching), "operational_rules": len(operational),
                     "rule_ids": " ".join(touching)})
    return pd.DataFrame(rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    onto = on.load()
    feat_dir = latest("*_03_2_shape_color_*")
    manifest = json.loads((RENDER_BATCH / "manifest.json").read_text(encoding="utf-8"))
    run_dir = start_run(
        "07_1_ontology",
        models={"ontology": f"aesthetic_ontology_v{onto['version']}", "schema": on.SCHEMA_PATH.name},
        data={"features": feat_dir.name, "render_batch": RENDER_BATCH.name, "faces_render": manifest["faces"],
              "candidate_plan": "pafd.candidate_plan(synthetic_v1 30명, seed 0)"},
        params={"reliable_ci_low": RELIABLE_CI_LOW, "hypotheses": HYPOTHESES})

    # 1. 형식·참조
    schema_err, integ_err = on.schema_errors(onto), on.integrity_errors(onto)
    cov = on.coverage(onto)
    rc = pd.DataFrame(cov["rules_computed"])
    rc["computed"] = np.where(rc.if_measurable & (rc.then_evaluable == rc.then_total), "full",
                              np.where(rc.if_measurable & (rc.then_evaluable > 0), "partial", "none"))
    rc.to_csv(run_dir / "rules_operational.csv", index=False, encoding="utf-8-sig")

    # 2. 신뢰도 대조
    relc = reliability_check(onto, feat_dir / "reliability.csv")
    relc.to_csv(run_dir / "reliability_check.csv", index=False, encoding="utf-8-sig")

    # 3. RDF 왕복
    g = on.to_rdf(onto)
    ttl = g.serialize(format="turtle")
    (run_dir / f"aesthetic_ontology_v{onto['version']}.ttl").write_text(ttl, encoding="utf-8")
    from rdflib import Graph

    g2 = Graph().parse(data=ttl, format="turtle")
    back = on.from_rdf(g2)
    roundtrip = on.canonical(back) == on.canonical(onto)
    n_classes = len(set(g2.subjects(predicate=None, object=None)))

    # 4. 규칙 적용 범위
    F = pd.read_csv(feat_dir / "features.csv")
    F = F[F.variant == "original"].set_index("face_id")
    ref_cols = sorted({f["source"]["field"] for f in onto["features"] if f["source"]["field"] in F.columns})
    ref = on.Reference.from_frame(F, ref_cols)
    rs = on.Reasoner(onto, ref)
    face_ids = list(F.index)
    plan = pafd.candidate_plan(face_ids, seed=0)
    plan_cases = []
    for _, row in plan.iterrows():
        d = {} if row.slot == "before" else {k: row[k] for k in DESIGN_PARAMS if k in row and pd.notna(row[k])}
        plan_cases.append((row.face_id, row.slot, on.Case(face=F.loc[row.face_id].to_dict(), design=d)))
    plan_fires = apply_rules(rs, plan_cases)
    plan_scores = score_table(plan_fires)
    cand = plan_scores[plan_scores.candidate != "before"]
    distinct = cand.groupby("face").score.apply(lambda s: int(s.round(6).nunique()))
    face_types = plan_fires[plan_fires.candidate == "A1"].pivot(index="face", columns="rule", values="applies")

    meas = measure_renders(RENDER_BATCH, manifest["faces"])
    rcases = []
    for _, row in meas.iterrows():
        rcases.append((row.face, row.condition, on.Case(face=F.loc[row.face].to_dict(),
                                                         design=render_design(manifest, row.condition),
                                                         measured=row.to_dict())))
    rfires = apply_rules(rs, rcases)
    rscores = score_table(rfires)
    base = rscores[rscores.candidate == "base"].set_index("face").score
    changed = rscores[~rscores.candidate.isin(["base", "before"])].assign(
        diff=lambda d: d.score - d.face.map(base))
    changed_n = changed.groupby("face")["diff"].apply(lambda x: int((x.abs() > 1e-9).sum()))
    by_cond = changed.groupby("candidate")["diff"].agg(["mean", "min", "max"])

    # 디자인 규칙(권고가 설계값만 씀)과 측정 규칙(렌더 측정값을 씀)으로 나눈 기본 대비 변화
    idx = on.index(onto)
    kind = {r["id"]: ("design" if all(idx[t["feature"]]["kind"] == "design" for t in r["then"]) else "measured")
            for r in onto["rules"]}
    rf = rfires.assign(kind=rfires.rule.map(kind))
    part = rf.groupby(["face", "candidate", "kind"]).contribution.apply(lambda x: float(x.dropna().sum())).unstack()
    part_base = part.xs("base", level="candidate")
    split = (part.drop(index=["base", "before"], level="candidate") - part_base.reindex(
        part.drop(index=["base", "before"], level="candidate").index.get_level_values("face")).to_numpy())
    split_n = split.groupby(level="face").apply(lambda d: (d.abs() > 1e-9).sum())
    split_cond = split.groupby(level="candidate").agg(["mean", "min", "max"]).round(3)
    split.reset_index().to_csv(run_dir / "render_split.csv", index=False, encoding="utf-8-sig")

    for k, t in {"plan_fires": plan_fires, "plan_scores": plan_scores, "render_fires": rfires,
                 "render_scores": rscores, "design_coverage": design_coverage(onto)}.items():
        t.to_csv(run_dir / f"{k}.csv", index=False, encoding="utf-8-sig")

    rule_use_plan = (plan_fires[plan_fires.candidate != "before"].groupby("rule")
                     .agg(applies_faces=("applies", lambda s: int((s == True).sum() / 11)),
                          evaluable=("contribution", lambda s: float(s.notna().mean()))))
    summary = {
        "schema_errors": len(schema_err), "integrity_errors": len(integ_err),
        "counts": cov["counts"], "feature_status": cov["feature_status"],
        "feature_reliability": cov["feature_reliability"], "feature_kind": cov["feature_kind"],
        "rule_operational_declared": cov["rule_operational"],
        "rule_operational_computed": rc.computed.value_counts().to_dict(),
        "declared_vs_computed_mismatch": rc[rc.declared != rc.computed].id.tolist(),
        "rule_review_status": cov["rule_review_status"], "relation_review_status": cov["relation_review_status"],
        "evidence_verified": cov["evidence_verified"],
        "reliability_check": {"in_table": int((relc.table != "not_in_table").sum()),
                              "mismatch": relc[relc.match == False].feature.tolist()},
        "rdf": {"triples": len(g), "turtle_bytes": len(ttl.encode("utf-8")), "roundtrip_equal": roundtrip,
                "subjects": n_classes},
        "plan": {"faces": len(face_ids), "distinct_scores_mean": float(distinct.mean()),
                 "distinct_scores_min": int(distinct.min()), "distinct_scores_max": int(distinct.max()),
                 "rules_used_mean": float(cand.rules_used.mean()),
                 "face_rules_applied": {r: int((face_types[r] == True).sum()) for r in face_types.columns},
                 "rule_use": rule_use_plan.to_dict("index")},
        "render": {"faces": manifest["faces"], "changed_conditions_mean": float(changed_n.mean()),
                   "changed_conditions": changed_n.to_dict(), "by_condition": by_cond.round(3).to_dict("index"),
                   "rules_used_mean": float(rscores.rules_used.mean()),
                   "changed_by_kind_mean": {k: float(v) for k, v in split_n.mean().items()},
                   "split_by_condition": {f"{k}|{stat}": split_cond[(k, stat)].to_dict()
                                          for k, stat in split_cond.columns},
                   "seg_status_clear": int(((meas.get("seg_status_L") == "clear") & (meas.get("seg_status_R") == "clear")).sum())},
        "verdict_inputs": {
            "H1-1": {"full": int((rc.computed == "full").sum()), "total": len(rc)},
            "H1-2": roundtrip,
            "H1-3": float(distinct.mean()),
            "H1-4": float(changed_n.mean()),
            "H1-4_design_rules_only": float(split_n["design"].mean()),
        },
        "errors": schema_err[:10] + integ_err[:10],
    }
    finish_run(run_dir, summary)
    pd.set_option("display.width", 220)
    print(rc.to_string())
    print(relc[relc.table != "not_in_table"].to_string())
    print(design_coverage(onto).to_string())
    print(rule_use_plan.to_string())
    print(by_cond.round(3).to_string())
    print(split_cond.to_string())
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
