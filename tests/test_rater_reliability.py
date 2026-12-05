"""05-4·05-5 평가자 신뢰도 지표: 참조 구현과 같은 값을 내는지 확인한다."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import friedmanchisquare

from aesthetic_intel import rater_reliability as rr


def test_kripp_alpha_matches_reference_package():
    # 참조값: krippendorff 패키지(PyPI)로 같은 데이터를 계산한 값
    rng = np.random.default_rng(7)
    d = rng.integers(1, 8, (20, 4)).astype(float) + np.repeat(rng.integers(-2, 3, (20, 1)), 4, 1)
    d[rng.random(d.shape) < 0.2] = np.nan
    ref = {"nominal": 0.09161735700197249, "ordinal": 0.36927278234411365, "interval": 0.3937247701074048}
    for level, v in ref.items():
        assert rr.kripp_alpha(d, level) == pytest.approx(v, abs=1e-12)


def test_icc_matches_pingouin():
    pg = pytest.importorskip("pingouin")
    rng = np.random.default_rng(0)
    y = rng.normal(size=(30, 1)) + rng.normal(size=(30, 4)) + rng.normal(size=(1, 4))
    long = pd.DataFrame([(i, j, y[i, j]) for i in range(30) for j in range(4)], columns=["t", "r", "s"])
    ref = pg.intraclass_corr(long, targets="t", raters="r", ratings="s").set_index("Type").ICC
    assert rr.icc1(y) == pytest.approx(ref["ICC(1,1)"])
    assert rr.icc_a1(y) == pytest.approx(ref["ICC(A,1)"])
    c1, ck = rr.within_face_consistency([y])
    assert c1 == pytest.approx(ref["ICC(C,1)"]) and ck == pytest.approx(ref["ICC(C,k)"])
    # 불균형 일반형은 균형 자료에서 ICC(1)과 같다
    long2 = pd.DataFrame({"candidate_id": long.t, "fit": long.s})
    assert rr.icc1_long(long2) == pytest.approx(rr.icc1(y))


def test_kendall_w_matches_friedman():
    rng = np.random.default_rng(1)
    for b in (rng.normal(size=(12, 5)), rng.integers(1, 8, (12, 5)).astype(float)):  # 동점 포함
        assert rr.kendall_w(b) == pytest.approx(friedmanchisquare(*b).statistic / (5 * 11))


def test_disattenuated_and_screen():
    assert rr.disattenuated(0.5, 0.5, 0.5) == pytest.approx(1.0)
    assert np.isnan(rr.disattenuated(0.5, 0.0, 0.5))
    rat = pd.DataFrame({"rater_id": ["a"] * 12 + ["b"] * 12, "assignment_id": [1] * 12 + [2] * 12,
                        "candidate_id": [f"c{i}" for i in range(12)] * 2,
                        "fit": [4] * 12 + list(range(1, 7)) * 2})
    ch = pd.DataFrame({"assignment_id": [1, 2], "best": [["c0", "c1", "c2"], ["c5", "c11", "c4"]],
                       "worst": [["c3", "c4", "c5"], ["c0", "c6", "c1"]]})
    sc = rr.screen(rat, ch, threshold=0.678).set_index("rater_id")
    assert sc.loc["a"].consistency == 0.5 and bool(sc.loc["a"].flag)
    assert sc.loc["b"].consistency == 1.0 and not bool(sc.loc["b"].flag)
