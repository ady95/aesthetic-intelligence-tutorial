"""07장 온톨로지: 형식·참조 검사, RDF 왕복, 검토 상태 전이, 규칙 추론의 가법성."""

import copy

import numpy as np
import pytest

from aesthetic_intel import ontology as on

pytest.importorskip("jsonschema")


@pytest.fixture(scope="module")
def onto():
    return on.load()


def test_v01_is_valid(onto):
    assert on.schema_errors(onto) == []
    assert on.integrity_errors(onto) == []
    assert on.history_errors(onto) == []


def test_rdf_roundtrip(onto):
    pytest.importorskip("rdflib")
    from rdflib import Graph

    ttl = on.to_rdf(onto).serialize(format="turtle")
    assert on.canonical(on.from_rdf(Graph().parse(data=ttl, format="turtle"))) == on.canonical(onto)


def test_transitions(onto):
    r = copy.deepcopy(onto["rules"][0])
    assert r["review_status"] == "draft"
    with pytest.raises(on.TransitionError):
        on.transition(copy.deepcopy(r), "expert_approved", by="t", date="2026-12-06")  # 가설 단계를 건너뜀
    on.transition(r, "hypothesis", by="t", date="2026-12-06")
    on.transition(r, "needs_evidence", by="t", date="2026-12-06")
    on.transition(r, "data_refuted", by="t", date="2026-12-06")
    assert [h["status"] for h in r["history"]][-3:] == ["hypothesis", "needs_evidence", "data_refuted"]
    on.transition(r, "deprecated", by="t", date="2026-12-06")
    for s in on.TRANSITIONS:
        with pytest.raises(on.TransitionError):
            on.transition(copy.deepcopy(r), s, by="t", date="2026-12-06")  # 폐기는 끝 상태
    o2 = copy.deepcopy(onto)
    o2["rules"][0] = r
    assert on.history_errors(o2) == []
    o2["rules"][0]["review_status"] = "draft"  # 이력과 현재 상태가 어긋나면 잡는다
    assert on.history_errors(o2)


def test_review_form_leaves_judgement_blank(onto):
    rows = on.review_form(onto)
    assert len(rows) == len(onto["rules"])
    judge = [k for k in on.REVIEW_FIELDS if k.startswith(("agree", "confidence", "reviewer"))]
    assert all(r[k] == "" for r in rows for k in judge)


def test_reasoner_score_is_sum_of_contributions(onto):
    ref = on.Reference({"face_aspect": (1.0, 0.1), "jaw_cheek_ratio": (0.8, 0.05)})
    rs = on.Reasoner(onto, ref)
    case = on.Case(face={"face_aspect": 1.08, "jaw_cheek_ratio": 0.8},
                   design={"archHeight": 0.8, "angle": 2.0, "shape": "straight"})
    fires = rs.evaluate(case)
    long_face = next(f for f in fires if f["rule"] == "R_LONG_FACE")
    assert long_face["applies"] is True  # z = +0.8
    total = rs.score(fires)
    assert total == pytest.approx(sum(f["contribution"] for f in fires if f["contribution"] is not None))
    drop = rs.score(rs.evaluate(case, rules=[f["rule"] for f in fires if f["rule"] != "R_LONG_FACE"]))
    assert total - drop == pytest.approx(long_face["contribution"])
    # 운영 모드: 승인·지지된 규칙이 없으면 아무 규칙도 쓰지 않는다
    assert rs.evaluate(case, statuses=on.USABLE["production"]) == []
    assert np.isfinite(total)
