import json

import numpy as np
import pytest

from aesthetic_intel import brow_eval as be
from aesthetic_intel.reliability import icc_a1, icc_a1_matrix


def _sample(**over):
    d = {"attributes": dict.fromkeys(be.ATTRIBUTES, 3), "image_quality": 4,
         "reasons": ["근거"], "fit": 5}
    d.update(over)
    return json.dumps(d, ensure_ascii=False)


def test_parse_and_flat():
    r = be.parse(_sample())
    assert r.fit == 5
    assert set(be.flat(r)) == {*be.ATTRIBUTES, "image_quality", "fit"}


def test_parse_rejects_out_of_range():
    with pytest.raises(ValueError):
        be.parse(_sample(fit=8))


def test_schema_is_strict():
    assert be.SCHEMA["additionalProperties"] is False
    assert set(be.SCHEMA["required"]) == set(be.SCHEMA["properties"])
    assert len(be.prompt_sha256()) == 16


def test_icc_matrix_matches_two_rater_form():
    rng = np.random.default_rng(1)
    x = rng.normal(size=30)
    y = x + rng.normal(size=30) * 0.5
    assert icc_a1_matrix(np.c_[x, y]) == pytest.approx(icc_a1(x, y))
    m = np.c_[x, x, x]
    assert icc_a1_matrix(m + rng.normal(size=m.shape) * 1e-6) == pytest.approx(1.0, abs=1e-6)


def test_local_prompt_template_and_extract():
    p = be.prompt_with_schema()
    assert p.startswith(be.PROMPT)
    assert all(f'"{k}"' in p for k in be.ATTRIBUTES)
    noisy = "```json\n" + _sample() + "\n```"
    assert be.parse(be.extract_json(noisy)).fit == 5
    with pytest.raises(ValueError):
        be.extract_json("JSON 없음")


def test_prompt_variants_are_additive():
    # base는 04-1~04-3의 abs_v1과 같아야 한다 (기준선 비교)
    assert be.abs_prompt("base") == be.PROMPT
    for v, (rubric, knowledge, crop) in be.VARIANTS.items():
        p = be.abs_prompt(v)
        assert p.startswith(be.PROMPT)
        assert (be.RUBRIC in p) == rubric
        assert (be.KNOWLEDGE in p) == knowledge
        assert (be.CROP_NOTE in p) == crop
    assert be.PAIR_PROMPT_V2.startswith(be.PAIR_PROMPT)
    assert len(be.variants_sha256()) == 16


def test_probe_prompts():
    assert be.probe_prompt(None) == be.PROMPT
    for k, v in be.CUES.items():
        p = be.probe_prompt(k)
        assert p.startswith(be.PROMPT) and v in p
    assert len(be.probe_sha256()) == 16
