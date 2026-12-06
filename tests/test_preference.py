"""06장 공통 모듈: 로지스틱 MAP, 지표, 가상 취향 세계의 성질."""

import numpy as np
import pandas as pd
import pytest

from aesthetic_intel import preference as pf


def test_logit_map_matches_sklearn():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    D = rng.normal(size=(200, 5))
    y = (rng.random(200) < 1 / (1 + np.exp(-D @ np.array([1, -0.5, 0, 0.3, 2])))).astype(float)
    w, H = pf.logit_map(D, y, prior_prec=2.0)
    ref = sk.LogisticRegression(C=1 / 2.0, fit_intercept=False, tol=1e-10, max_iter=10_000).fit(D, y)
    assert np.allclose(w, ref.coef_.ravel(), atol=1e-5)
    assert H.shape == (5, 5) and np.all(np.linalg.eigvalsh(H) > 0)
    # 오프셋과 사전분포 평균: 오프셋 = D @ m 이면 사전분포 평균 m과 같은 답
    m = np.array([0.2, 0.1, -0.1, 0.0, 0.5])
    w1, _ = pf.logit_map(D, y, 2.0, prior_mean=m)
    w2, _ = pf.logit_map(D, y, 2.0, offset=D @ m)
    assert np.allclose(w1, w2 + m, atol=1e-6)


def test_metrics():
    u = np.arange(12, dtype=float)
    assert pf.true_acc(u, u) == 1.0 and pf.true_acc(-u, u) == 0.0
    assert pf.ndcg(u, u, 3) == pytest.approx(1.0) and pf.top_hit(u, u, 1) == 1.0
    assert pf.pair_acc(np.zeros(12), np.array([0, 1]), np.array([2, 3]), np.array([1, 0])) == 0.5
    p = np.array([0.1, 0.9, 0.9, 0.1])
    assert pf.brier(p, np.array([0, 1, 1, 0])) == pytest.approx(0.01)
    assert pf.ece(np.full(10, 0.7), np.array([1] * 7 + [0] * 3)) == pytest.approx(0.0)


def test_world_shares():
    """개인 취향을 S와 직교화했으므로 고객 안에서 corr(u, S) = sqrt(1 - π)."""
    rng = np.random.default_rng(1)
    plan = pd.DataFrame({"candidate_id": [f"F_{i}" for i in range(12)], "face_id": "F",
                         "slot": ["before"] + [f"S{i}" for i in range(11)],
                         "shape": [None] + list(rng.choice(pf.pafd.SHAPES, 11)),
                         "technique": [None] + list(rng.choice(pf.pafd.TECHNIQUES, 11)),
                         "pigment": [None] + list(rng.choice(pf.pafd.PIGMENTS, 11)),
                         **{k: [np.nan] + list(rng.uniform(0.2, 0.8, 11)) for k in pf.CONT}})
    plan["angle"] = [np.nan] + list(rng.uniform(-8, 8, 11))
    X = pf.design_features(plan)
    geom = pd.DataFrame([[0.3, -0.2, 0.1]], index=["F"], columns=list(pf.GEOM))
    faces = pf.Faces(["F"], plan, X, geom, {"F": plan.candidate_id.tolist()},
                     {"F": pf.pafd.pair_schedule(plan.candidate_id.tolist(), pf.K_PAIR, pf.N_REPEAT, 0)})
    for pi in (0.25, 0.75):
        d = pf.draw(faces, pf.World(personal=pi), rng)
        assert np.corrcoef(d.u["F"], d.S["F"])[0, 1] == pytest.approx(np.sqrt(1 - pi), abs=1e-9)
        sch = d.pairs["F"]
        assert (sch.split == "test").sum() == 16 and (sch.split == "repeat").sum() == pf.N_REPEAT
