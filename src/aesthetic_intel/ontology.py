"""07장 미적 온톨로지: 불러오기·검사, RDF 변환, 규칙 추론(근거 추적).

온톨로지 원본은 사람이 고치는 JSON(ontology/aesthetic_ontology_v*.json)이고, JSON Schema로 형식을 검사한다.
RDF(Turtle) 변환은 다른 도구와 주고받기 위한 표현이며, 다시 JSON으로 되돌렸을 때 원본과 같아야 한다(왕복 검사).

규칙 추론은 결정적이다. 얼굴 측정값(기준 모집단 대비 z)·후보 설계값·렌더 측정값·고객 목표를 받아
조건이 맞는 규칙을 고르고, 규칙마다 권고를 만족한 정도(-1~+1)와 그 계산에 쓴 측정값을 돌려준다.
점수 = 적용된 규칙 점수의 합이므로, 설명(어떤 규칙이 얼마나 기여했는가)과 점수가 항상 일치한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

from aesthetic_intel.config import REPO_ROOT

ONTOLOGY_DIR = REPO_ROOT / "ontology"
SCHEMA_PATH = ONTOLOGY_DIR / "schema" / "aesthetic_ontology.schema.json"
SECTIONS = ("terms", "features", "relations", "rules", "evidence", "contexts", "preference_models")
NS = "urn:aesthetic-ontology:"
CLASS_OF = {"terms": "Term", "features": "Feature", "relations": "Relation", "rules": "Rule",
            "evidence": "Evidence", "contexts": "Context", "preference_models": "PreferenceModel"}
ID_PREFIX = ("T_", "F_", "REL_", "R_", "EV_", "CX_", "PM_")


def ontology_path(version: str = "0.1") -> Path:
    return ONTOLOGY_DIR / f"aesthetic_ontology_v{version}.json"


def load(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or ontology_path()).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 검사
def schema_errors(onto: dict) -> list[str]:
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    v = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in v.iter_errors(onto)]


def index(onto: dict) -> dict[str, dict]:
    return {x["id"]: x for s in SECTIONS for x in onto[s]}


def integrity_errors(onto: dict) -> list[str]:
    """id 중복, 끊긴 참조, 범주 수준 불일치, 운용 가능성 표시와 특성 상태의 모순."""
    errs: list[str] = []
    ids = [x["id"] for s in SECTIONS for x in onto[s]]
    errs += [f"중복 id: {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    idx = index(onto)

    def need(ref: str, where: str, prefix: str | tuple = ID_PREFIX) -> None:
        if not ref.startswith(prefix) or ref not in idx:
            errs.append(f"{where}: 없는 참조 {ref}")

    for r in onto["relations"]:
        need(r["subject"], r["id"], "F_")
        need(r["object"], r["id"], "T_")
        for e in r["evidence"]:
            need(e, r["id"], "EV_")
        for c in r.get("contexts", []):
            need(c, r["id"], "CX_")
    for r in onto["rules"]:
        for c in r["if"]:
            need(c["feature"], f"{r['id']}.if", "F_")
        for t in r["then"]:
            need(t["feature"], f"{r['id']}.then", "F_")
            f = idx.get(t["feature"], {})
            for lv in t.get("levels", []):
                if lv not in f.get("levels", []):
                    errs.append(f"{r['id']}.then: {lv}는 {t['feature']}의 수준이 아님")
            if t["kind"] == "band" and not ("min" in t and "max" in t):
                errs.append(f"{r['id']}.then: band에 min/max 없음")
        for b in r["because"]:
            need(b, f"{r['id']}.because", ("T_", "REL_"))
        for e in r["evidence"]:
            need(e, r["id"], "EV_")
        for c in r.get("contexts", []):
            need(c, r["id"], "CX_")
        used = [c["feature"] for c in r["if"]] + [t["feature"] for t in r["then"]]
        unmeas = [u for u in used if idx.get(u, {}).get("status") == "unmeasurable"]
        if r["operational"]["status"] == "full" and unmeas:
            errs.append(f"{r['id']}: 운용 가능(full)인데 측정 불가 특성 사용 {unmeas}")
    for c in onto["contexts"]:
        if "feature" in c:
            need(c["feature"], c["id"], "F_")
    return errs


def coverage(onto: dict) -> dict:
    """구성 요소 수, 특성 상태·신뢰도 분포, 규칙의 운용 가능성과 검토 상태."""
    idx = index(onto)
    feats = onto["features"]
    rules = onto["rules"]

    def rule_features(r: dict) -> list[dict]:
        return [idx[x["feature"]] for x in r["if"] + r["then"] if x["feature"] in idx]

    computed = []
    for r in rules:
        fs = rule_features(r)
        then_ok = [t for t in r["then"] if idx[t["feature"]]["status"] != "unmeasurable"
                   and not (t["kind"] == "toward" and "target" not in t)]
        if_ok = all(idx[c["feature"]]["status"] != "unmeasurable" for c in r["if"])
        reliable = all(f["reliability"] in ("reliable", "exact", "untested") for f in fs)
        computed.append({"id": r["id"], "declared": r["operational"]["status"],
                         "if_measurable": if_ok, "then_evaluable": len(then_ok), "then_total": len(r["then"]),
                         "all_features_reliable": reliable})
    return {
        "counts": {s: len(onto[s]) for s in SECTIONS},
        "feature_status": _count(f["status"] for f in feats),
        "feature_reliability": _count(f["reliability"] for f in feats),
        "feature_kind": _count(f["kind"] for f in feats),
        "rule_operational": _count(r["operational"]["status"] for r in rules),
        "rule_review_status": _count(r["review_status"] for r in rules),
        "relation_review_status": _count(r["review_status"] for r in onto["relations"]),
        "evidence_verified": _count(e["verified"] for e in onto["evidence"]),
        "rules_computed": computed,
    }


def _count(it) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in it:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- RDF (Turtle) 변환
def to_rdf(onto: dict):
    """JSON → RDF 그래프. 항목은 urn:aesthetic-ontology:<id> 개체, id 참조 문자열은 같은 IRI로 연결한다.
    목록은 rdf:List(순서 보존), 중첩 객체는 빈 노드. OWL 클래스·속성 선언과 rdfs:label(ko)을 덧붙인다."""
    from rdflib import BNode, Graph, Literal, Namespace, URIRef
    from rdflib.collection import Collection
    from rdflib.namespace import OWL, RDF, RDFS

    A = Namespace(NS)
    g = Graph()
    g.bind("aio", A)
    g.bind("owl", OWL)
    root = A["ontology"]
    g.add((root, RDF.type, OWL.Ontology))
    for c in CLASS_OF.values():
        g.add((A[c], RDF.type, OWL.Class))
    for p, dom, rng in (("subject", "Relation", "Feature"), ("object", "Relation", "Term"),
                        ("evidence", None, "Evidence"), ("because", "Rule", None), ("contexts", None, "Context")):
        g.add((A[p], RDF.type, OWL.ObjectProperty))
        if dom:
            g.add((A[p], RDFS.domain, A[dom]))
        if rng:
            g.add((A[p], RDFS.range, A[rng]))
    ids = set(index(onto))

    def node(v, top_item: str | None = None):
        if isinstance(v, dict):
            n = URIRef(A[top_item]) if top_item else BNode()
            for k, x in v.items():
                g.add((n, A[k], node(x)))
            return n
        if isinstance(v, list):
            if not v:
                return RDF.nil
            n = BNode()
            Collection(g, n, [node(x) for x in v])
            return n
        if isinstance(v, str) and v in ids:
            return URIRef(A[v])
        return Literal(v)

    for s in ("name", "version", "status", "scope"):
        g.add((root, A[s], node(onto[s])))
    for s in SECTIONS:
        items = []
        for x in onto[s]:
            n = node(x, top_item=x["id"])
            g.add((n, RDF.type, A[CLASS_OF[s]]))
            if "ko" in x:
                g.add((n, RDFS.label, Literal(x["ko"], lang="ko")))
            items.append(n)
        lst = BNode()
        Collection(g, lst, items)
        g.add((root, A[s], lst))
    return g


def from_rdf(g) -> dict:
    """to_rdf의 역변환. 선언용 트리플(rdf:type, rdfs:label)은 건너뛴다."""
    from rdflib import BNode, Literal, URIRef
    from rdflib.collection import Collection
    from rdflib.namespace import RDF

    root = URIRef(NS + "ontology")

    def is_list(n) -> bool:
        return n == RDF.nil or (n, RDF.first, None) in g

    def val(n, expand_item: bool = False):
        if isinstance(n, Literal):
            return n.toPython()
        if is_list(n):
            return [val(x) for x in Collection(g, n)]
        if isinstance(n, URIRef) and not expand_item:
            return str(n)[len(NS):]
        return obj(n)

    def obj(n) -> dict:
        out = {}
        for p, o in g.predicate_objects(n):
            if not str(p).startswith(NS):
                continue
            out[str(p)[len(NS):]] = val(o)
        return out

    onto = {s: val(g.value(root, URIRef(NS + s))) for s in ("name", "version", "status")}
    onto["scope"] = obj(g.value(root, URIRef(NS + "scope")))
    for s in SECTIONS:
        lst = g.value(root, URIRef(NS + s))
        onto[s] = [val(x, expand_item=True) for x in Collection(g, lst)]
    assert all(not isinstance(v, BNode) for v in onto.values())
    return onto


def canonical(onto: dict) -> str:
    """키 순서와 무관한 비교용 문자열."""
    return json.dumps(onto, ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------- 규칙 추론
# ---------------------------------------------------------------- 검토 워크플로 (07-3)
# 상태 전이: 규칙은 초안 → 가설 → (전문가 판단) → (데이터 판단) 순으로 움직인다. 전문가 판단과 데이터 판단은
# 서로 다른 축이므로, 전문가가 승인한 규칙도 데이터가 반박하면 data_refuted가 된다. 폐기(deprecated)는 끝 상태.
TRANSITIONS: dict[str, set[str]] = {
    "draft": {"hypothesis", "deprecated"},
    "hypothesis": {"expert_approved", "expert_rejected", "contested", "needs_evidence", "deprecated"},
    "expert_approved": {"needs_evidence", "data_supported", "data_refuted", "contested", "deprecated"},
    "expert_rejected": {"hypothesis", "contested", "deprecated"},
    "contested": {"needs_evidence", "expert_approved", "expert_rejected", "deprecated"},
    "needs_evidence": {"data_supported", "data_refuted", "contested", "deprecated"},
    "data_supported": {"contested", "data_refuted", "deprecated"},
    "data_refuted": {"hypothesis", "deprecated"},
    "deprecated": set(),
}
# 추론에 쓸 상태: 연구용은 반박·폐기만 빼고, 운영용은 사람 승인 또는 데이터 지지를 받은 규칙만 쓴다.
USABLE = {
    "research": set(TRANSITIONS) - {"expert_rejected", "data_refuted", "deprecated"},
    "production": {"expert_approved", "data_supported"},
}


class TransitionError(ValueError):
    pass


def transition(rule: dict, to: str, *, by: str, date: str, note: str = "") -> dict:
    """규칙의 review_status를 바꾸고 history에 남긴다. 허용되지 않는 전이는 TransitionError.
    by는 역할(예: 'expert_panel', 'data:07-3')이며 사람 이름을 넣지 않는다."""
    now = rule["review_status"]
    if to not in TRANSITIONS[now]:
        raise TransitionError(f"{rule['id']}: {now} → {to} 는 허용되지 않음 (가능: {sorted(TRANSITIONS[now])})")
    rule["review_status"] = to
    rule["history"].append({"date": date, "status": to, "by": by} | ({"note": note} if note else {}))
    return rule


def history_errors(onto: dict) -> list[str]:
    """history가 허용된 전이만 거쳐 현재 상태에 이르는지 검사한다 (첫 기록은 draft 또는 hypothesis).
    같은 상태가 이어지는 기록은 상태 변경 없는 내용 수정(문턱 조정 등)으로 보고 허용한다."""
    errs = []
    for r in onto["rules"]:
        h = [x["status"] for x in r["history"]]
        if not h:
            errs.append(f"{r['id']}: history 없음")
            continue
        if h[0] not in ("draft", "hypothesis"):
            errs.append(f"{r['id']}: 첫 상태 {h[0]}")
        errs += [f"{r['id']}: {a} → {b} 불가" for a, b in pairwise(h) if a != b and b not in TRANSITIONS[a]]
        if h[-1] != r["review_status"]:
            errs.append(f"{r['id']}: 마지막 기록 {h[-1]} ≠ 현재 {r['review_status']}")
    return errs


REVIEW_FIELDS = ("rule_id", "statement", "condition", "recommendation", "source", "operational",
                 "agree(동의/조건부/반대/판단불가)", "scope_note(적용 범위·예외)", "counter_example",
                 "confidence(1~5)", "reviewer_role", "years_band", "date")


def review_form(onto: dict, statuses: set[str] | None = None) -> list[dict]:
    """전문가 검토 양식의 행. 규칙 내용은 채우고 판단 칸은 비워 둔다 (검토 결과를 지어내지 않는다)."""
    idx = index(onto)
    rows = []
    for r in onto["rules"]:
        if statuses is not None and r["review_status"] not in statuses:
            continue
        cond = " 그리고 ".join(f"{idx[c['feature']]['ko']} {c['op']} {c['value']}({c['scale']})" for c in r["if"]) or "모든 얼굴"
        rec = "; ".join(f"{idx[t['feature']]['ko']} {t['kind']}"
                        + (f" {[idx[x]['ko'] for x in t['levels']]}" if "levels" in t else "")
                        + (f" [{t.get('min')}, {t.get('max')}]" if t["kind"] == "band" else "") for t in r["then"])
        rows.append({k: "" for k in REVIEW_FIELDS} | {
            "rule_id": r["id"], "statement": r["statement"], "condition": cond, "recommendation": rec,
            "source": f"{r['source']['type']}: {r['source']['ref']}", "operational": r["operational"]["status"]})
    return rows


@dataclass
class Case:
    """한 얼굴의 후보 하나를 판단하는 데 필요한 값. 값이 없으면 해당 조건·권고는 '판정 불가'로 남는다."""
    face: dict[str, float]                       # 03-1/03-2 원시값 (예: face_aspect)
    design: dict[str, float | str] = field(default_factory=dict)  # 05-1 설계값 (thickness, shape 코드 등)
    measured: dict[str, float] = field(default_factory=dict)      # 렌더 측정값 (seg_* 등)
    goal: int | None = None                      # 사전 문진 0~4


@dataclass
class Reference:
    """z 계산과 권고 점수의 척도: 특성 필드 → (평균, 표준편차)."""
    stats: dict[str, tuple[float, float]]

    @classmethod
    def from_frame(cls, df, cols) -> Reference:
        return cls({c: (float(df[c].mean()), float(df[c].std(ddof=1))) for c in cols if c in df})

    def z(self, f: str, v: float) -> float | None:
        if f not in self.stats or self.stats[f][1] == 0:
            return None
        m, s = self.stats[f]
        return (v - m) / s


class Reasoner:
    def __init__(self, onto: dict, ref: Reference):
        self.onto, self.ref, self.idx = onto, ref, index(onto)
        self.code = {t["id"]: t["code"] for t in onto["terms"] if "code" in t}

    def _value(self, fid: str, case: Case):
        f = self.idx[fid]
        name = f["source"]["field"].split(" ")[0]
        if f["kind"] == "design":
            v = case.design.get(name)
            return name, v
        if f["kind"] == "context":
            return name, case.goal
        if f["kind"] == "face":
            return name, case.face.get(name)
        return name, case.measured.get(name)  # 렌더의 눈썹 측정값만 쓴다 (원본 눈썹 값으로 대신하지 않음)

    def _cond(self, c: dict, case: Case) -> dict:
        name, v = self._value(c["feature"], case)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return {"feature": c["feature"], "value": None, "met": None}
        x = self.ref.z(name, v) if c["scale"] == "z" else v
        if x is None:
            return {"feature": c["feature"], "value": v, "met": None}
        met = (x >= c["value"]) if c["op"] == ">=" else (x <= c["value"]) if c["op"] == "<=" else (x in c["value"])
        return {"feature": c["feature"], "value": float(v), "z": None if c["scale"] != "z" else float(x),
                "met": bool(met)}

    def _rec(self, t: dict, case: Case) -> dict:
        f = self.idx[t["feature"]]
        name, v = self._value(t["feature"], case)
        base = {"feature": t["feature"], "kind": t["kind"], "value": v}
        if v is None or (isinstance(v, float) and np.isnan(v)) or f["status"] == "unmeasurable":
            return base | {"score": None}
        if t["kind"] in ("prefer", "avoid"):
            hit = v in {self.code[lv] for lv in t["levels"]}
            return base | {"score": (1.0 if hit else 0.0) if t["kind"] == "prefer" else (-1.0 if hit else 0.0)}
        v = float(v)
        if "range" in f:  # 설계값: 범위를 -1~+1로
            lo, hi = f["range"]
            scaled, width = (v - (lo + hi) / 2) / ((hi - lo) / 2), hi - lo
        else:
            z = self.ref.z(name, v)
            if z is None:
                return base | {"score": None}
            scaled, width = z, None
        if t["kind"] == "increase":
            s = float(np.clip(scaled, -1, 1))
        elif t["kind"] == "decrease":
            s = float(np.clip(-scaled, -1, 1))
        elif t["kind"] == "band":
            w = t["max"] - t["min"]
            dist = max(t["min"] - v, 0.0, v - t["max"])
            s = 1.0 if dist == 0 else float(1 - 2 * min(1.0, dist / w))
        elif t["kind"] == "toward":
            if "target" not in t:
                return base | {"score": None}
            sd = (width / 4) if width else self.ref.stats.get(name, (0, 0))[1]
            s = float(np.clip(1 - abs(v - t["target"]) / sd, -1, 1)) if sd else None  # 1 SD → 0, 2 SD → -1
        else:
            s = None
        return base | {"score": s}

    def evaluate(self, case: Case, rules: list[str] | None = None, statuses: set[str] | None = None) -> list[dict]:
        """규칙마다 {적용 여부, 조건 근거, 권고 점수, 기여}를 돌려준다. statuses: 쓸 review_status (USABLE 참고)."""
        out = []
        for r in self.onto["rules"]:
            if rules is not None and r["id"] not in rules:
                continue
            if statuses is not None and r["review_status"] not in statuses:
                continue
            conds = [self._cond(c, case) for c in r["if"]]
            applies = None if any(c["met"] is None for c in conds) else all(c["met"] for c in conds)
            recs = [self._rec(t, case) for t in r["then"]] if applies else []
            scores = [x["score"] for x in recs if x["score"] is not None]
            out.append({"rule": r["id"], "statement": r["statement"], "applies": applies, "conditions": conds,
                        "recommendations": recs, "contribution": float(np.mean(scores)) if scores else None})
        return out

    @staticmethod
    def score(firings: list[dict]) -> float:
        return float(sum(f["contribution"] for f in firings if f["contribution"] is not None))

    def explain(self, firings: list[dict], top: int = 3) -> list[str]:
        """기여가 큰 규칙부터 근거 문장 (규칙 id, 기여, 사용한 값)."""
        used = [f for f in firings if f["contribution"] is not None]
        used.sort(key=lambda f: -abs(f["contribution"]))
        lines = []
        for f in used[:top]:
            ev = ", ".join(f"{c['feature']}={c['value']:.3g}" + (f"(z {c['z']:+.2f})" if c.get("z") is not None else "")
                           for c in f["conditions"])
            rv = ", ".join(f"{x['feature']}={x['value']}" for x in f["recommendations"] if x["score"] is not None)
            lines.append(f"[{f['rule']}] {f['contribution']:+.2f} · {f['statement']} · 조건 {ev or '없음'} · 값 {rv}")
        return lines
