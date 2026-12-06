"""09장 분야 확장 모듈: 후보 계획, 프롬프트 응답 파싱, 얼굴 안 통계."""

import json

import numpy as np
import pandas as pd
import pytest

from aesthetic_intel import domain_eval as de
from aesthetic_intel import domains as dm

FACES = ["F01", "F02", "M01"]
GENDER = {"F01": "F", "F02": "F", "M01": "M"}


def test_lip_plan_structure():
    p = dm.lip_plan(FACES)
    assert len(p) == len(FACES) * (1 + dm.N_LIP)
    for f, g in p[p.kind == "lip"].groupby("face_id"):
        assert g.color_id.nunique() == dm.N_LIP  # 얼굴 안에서 컬러가 겹치지 않는다
        counts = g.technique.value_counts()
        assert counts.max() - counts.min() <= 1  # 기법을 고르게 배정
        for _, r in g.iterrows():
            lo, hi = dm.LIP_TECHNIQUES[r.technique]
            assert lo - 1e-9 <= r.intensity <= hi + 1e-9
    assert p.equals(dm.lip_plan(FACES))  # 같은 seed면 같은 계획


def test_hair_plan_matches_gender():
    p = dm.hair_plan(FACES, GENDER)
    assert len(p) == len(FACES) * (1 + dm.N_HAIR_COLOR + dm.N_HAIR_STYLE)
    st = p[p.kind == "hair_style"]
    assert all(dm.HAIR_STYLES[s][0] == GENDER[f] for s, f in zip(st.style_id, st.face_id, strict=True))
    assert (p[p.kind == "hair_color"].groupby("face_id").color_id.nunique() == dm.N_HAIR_COLOR).all()


def test_platform_spec():
    p = dm.lip_plan(["F01"]).iloc[1].to_dict()
    assert dm.platform_spec(p)[0] == "lip"
    h = dm.hair_plan(["M01"], GENDER)
    kinds = {dm.platform_spec(r)[1].get("style_id") is not None for r in h[h.kind != "before"].to_dict("records")}
    assert kinds == {True, False}
    with pytest.raises(ValueError):
        dm.platform_spec({"kind": "before"})


@pytest.mark.parametrize("domain", ["lip", "hair"])
def test_domain_parse(domain):
    attrs = dict.fromkeys(dm.DOMAIN_ATTRIBUTES[domain], 3)
    ok = json.dumps({"attributes": attrs, "image_quality": 4, "reasons": ["근거"], "fit": 6})
    r = dm.parse_domain(domain, ok)
    assert r["fit"] == 6 and r["image_quality"] == 4 and len(r) == len(attrs) + 2
    bad = json.dumps({"attributes": attrs, "image_quality": 4, "reasons": [], "fit": 8})
    with pytest.raises(ValueError):
        dm.parse_domain(domain, bad)
    assert set(dm.domain_schema(domain)["properties"]["attributes"]["required"]) == set(attrs)
    assert "외모 자체를 평가하지 않습니다" in dm.domain_prompt(domain)


def test_harmony_parse():
    d = {"brow_fit": 5, "lip_fit": 4, "hair_fit": 6, "image_quality": 3, "reasons": [], "harmony": 5}
    assert dm.parse_harmony(json.dumps(d))["harmony"] == 5
    with pytest.raises(ValueError):
        dm.parse_harmony(json.dumps({**d, "image_quality": 6}))


def _series(values: dict[str, float]) -> pd.Series:
    return de.mi(pd.Series(values))


def test_render_noise_zero_for_identical_rerender():
    v = {}
    rng = np.random.default_rng(0)
    for f in ["F01", "F02", "F03"]:
        for k in range(1, 6):
            v[f"{f}_L{k}"] = rng.normal()
        v[f"{f}_L1r"] = v[f"{f}_L1"]
    r = de.render_noise(_series(v), "L1", "x", [c for c in v if not c.endswith("r")])
    assert r["noise_sd"] == 0 and r["ratio"] == 0 and r["pairs"] == 3


def test_within_rho_removes_face_mean():
    # 얼굴 평균만 다르고 얼굴 안 순서는 정반대 → 얼굴 안 상관은 -1
    x, y = {}, {}
    for i, f in enumerate(["F01", "F02", "F03", "F04"]):
        for k in range(4):
            x[f"{f}_L{k}"] = 10 * i + k
            y[f"{f}_L{k}"] = 10 * i - k
    r = de.within_rho(_series(x), _series(y))
    assert r["rho"] == pytest.approx(-1.0)
    assert r["n"] == 16


def test_before_stats():
    fit = _series({"F01_before": 6, "F01_L1": 4, "F01_L2": 5, "F02_before": 3, "F02_L1": 5, "F02_L2": 4})
    s = de.before_stats(fit)
    assert s["before_top1_faces"] == 1 and s["faces"] == 2
    assert s["before_rank_mean"] == pytest.approx(2.0)
