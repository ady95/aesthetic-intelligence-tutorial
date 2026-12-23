"""08장 엔진 v0.1: 게이트, 특성 행렬, 결합 모형(가법성·불확실성), 순위, API 계약."""

from __future__ import annotations

import numpy as np
import pytest

from aesthetic_intel import engine as en
from aesthetic_intel import preference as pf

DESIGN = {"thickness": 0.5, "length": 0.5, "archHeight": 0.5, "angle": 0.0, "density": 0.5, "shape": "soft_arch",
          "technique": "powder", "pigment": "dark_brown"}
RENDER = {"accepted": True, "ok": True, "warn": False, "seg_thickness": 0.02}


def test_gate_rules():
    assert en.gate(DESIGN, RENDER).status == "pass"
    assert en.gate({}, None).status == "pass"  # 원본 얼굴
    assert en.gate({**DESIGN, "angle": 20}, RENDER).status == "fail"
    assert en.gate({**DESIGN, "shape": "unknown"}, RENDER).status == "fail"
    assert en.gate(DESIGN, None).status == "fail"
    assert en.gate(DESIGN, {**RENDER, "accepted": False}).status == "fail"
    assert en.gate(DESIGN, {**RENDER, "seg_thickness": float("nan")}).status == "flag"
    assert en.gate(DESIGN, {**RENDER, "warn": True}).status == "flag"
    assert en.gate(DESIGN, RENDER, vlm_quality=2.0).status == "flag"


def _inputs(rng):
    X = rng.normal(size=(12, 18))
    eng = {"G": rng.normal(size=12), "E": rng.normal(size=12), "S": None, "P": rng.normal(size=12)}
    eng["G"][3] = np.nan
    return X, rng.normal(size=3), eng


def test_features_missing_and_nan():
    X, g, eng = _inputs(np.random.default_rng(0))
    F, names, miss = en.features(("X", "XG", "G", "S"), X, g, eng)
    assert F.shape == (12, 18 + 12 + 2)
    assert miss == {"G": False, "S": True}
    assert F[3, names.index("G")] == 0.0 and np.all(F[:, names.index("S")] == 0)


def test_predict_additive_and_uncertainty():
    rng = np.random.default_rng(1)
    X, g, eng = _inputs(rng)
    blocks = ("X", "G", "E", "P")
    F, names, miss = en.features(blocks, X, g, eng)
    p = len(names)
    m = en.Model(blocks, rng.normal(size=p) * 0.3, np.eye(p) * 0.01, names)
    li, ri = np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])
    pred = m.predict(F, names, miss, (li, ri, np.array([1, 0, 1, 1])))
    assert en.additivity_error(pred) < 1e-12
    cold = m.predict(F, names, miss)
    assert np.all(cold.sd >= pred.sd - 1e-12) and np.all(cold.sd[:8] > pred.sd[:8])  # 쌍에 나온 후보는 불확실성이 준다
    F2, names2, miss2 = en.features(blocks, X, g, {**eng, "E": None})
    assert np.all(m.predict(F2, names2, miss2).sd > cold.sd)  # 엔진이 빠지면 불확실성이 는다
    flat = en.Model(blocks, m.w, m.cov, names, personal=False).predict(F, names, miss, (li, ri, np.ones(4)))
    assert np.all(flat.b == 0)


def test_feedback_moves_chosen_up():
    rng = np.random.default_rng(2)
    X, g, eng = _inputs(rng)
    F, names, miss = en.features(("G", "P"), X, g, eng)
    m = en.Model(("G", "P"), np.array([0.2, 0.3]), np.zeros((2, 2)), names)
    li, ri, y = np.array([0]), np.array([1]), np.array([0])  # 1번을 골랐다
    before = m.predict(F, names, miss)
    after = m.predict(F, names, miss, (li, ri, y))
    assert (after.score[1] - after.score[0]) > (before.score[1] - before.score[0])


def test_model_json_roundtrip():
    m = en.Model.prior()
    m2 = en.Model.from_json(m.to_json())
    assert m2.blocks == m.blocks and np.allclose(m2.w, m.w) and m2.source == "prior"


def test_rank_excludes_fail_and_flag_option():
    pred = en.Prediction(np.arange(4.0), np.ones(4), {"b": np.zeros(4)}, np.zeros(4))
    gates = {"c3": en.GateResult("fail", ("x",)), "c2": en.GateResult("flag", ("y",))}
    r = en.rank(pred, ["c0", "c1", "c2", "c3"], gates)
    assert r.set_index("candidate_id")["rank"].to_dict()["c2"] == 1 and np.isnan(r.set_index("candidate_id").loc["c3", "rank"])
    r2 = en.rank(pred, ["c0", "c1", "c2", "c3"], gates, exclude_flagged=True)
    assert r2.set_index("candidate_id").loc["c1", "rank"] == 1


def test_draw_anchor_keeps_world_without_share():
    from aesthetic_intel.synthetic import load_faces

    try:
        ids = [f.face_id for f in load_faces()][:4]
        faces = pf.Faces.load(ids)
    except FileNotFoundError:
        pytest.skip("합성 인물 데이터 또는 03-1 결과 없음")
    a = pf.draw(faces, pf.World(), np.random.default_rng(3))
    b = pf.draw(faces, pf.World(), np.random.default_rng(3), S_anchor={f: np.arange(12.0) for f in ids})
    assert all(np.array_equal(a.u[f], b.u[f]) and a.pairs[f].y.equals(b.pairs[f].y) for f in ids)
    c = pf.draw(faces, pf.World(), np.random.default_rng(3), S_anchor={f: np.arange(12.0) for f in ids},
                anchor_share=1.0)
    assert np.allclose(c.S[ids[0]], pf.zscore_within(np.arange(12.0)))


def test_api_contract():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from aesthetic_intel.engine_api import create_app

    client = TestClient(create_app())
    assert client.get("/v1/health").json()["status"] == "ok"
    cands = [{"candidate_id": f"c{i}", "design": {**DESIGN, "thickness": 0.2 + 0.05 * i},
              "engines": {"G": float(i % 3), "P": float(i % 4)}, "intensity": 0.1 * i,
              "render": {"accepted": True, "ok": True}} for i in range(6)]
    cands.append({"candidate_id": "orig", "design": {}, "engines": {"P": 2.0}, "intensity": -1.0})
    cands[1]["render"]["accepted"] = False
    body = {"geometry": [0.1, -0.2, 0.3], "goal": 2, "candidates": cands,
            "pairs": [{"left": "c0", "right": "c2", "choice": "right"}]}
    r = client.post("/v1/evaluate", json=body)
    assert r.status_code == 200
    out = r.json()
    ranks = {it["candidate_id"]: it["rank"] for it in out["ranking"]}
    assert ranks["c1"] is None and sorted(v for v in ranks.values() if v) == list(range(1, 7))
    assert set(out["missing_engines"]) == {"S", "E"}
    bad = dict(body, pairs=[{"left": "c0", "right": "zz", "choice": "left"}])
    assert client.post("/v1/evaluate", json=bad).status_code == 422
    dup = dict(body, candidates=[cands[0], cands[0]])
    assert client.post("/v1/evaluate", json=dup).status_code == 422
