"""05-2 렌더 배치 계획과 Gate 판정 (플랫폼·브라우저 없이 검사)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("playwright")
_spec = importlib.util.spec_from_file_location(
    "r52", Path(__file__).parents[1] / "experiments" / "ch05_dataset" / "05_2_render_batch.py")
r52 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r52)

FACES = [f"F{i:02d}" for i in range(1, 31)]


def test_jobs_cover_plan_with_repeat():
    plan = r52.jobs(FACES)
    ids = [r["candidate_id"] for rows in plan.values() for r in rows]
    assert len(ids) == len(set(ids)) == 30 * 12
    for rows in plan.values():
        by = {r["slot"]: r for r in rows}
        assert set(by) == {*(f"A{i}" for i in range(1, 7)), *(f"S{i}" for i in range(1, 6)), "A1r"}
        assert r52.to_platform_design(by["A1r"]) == r52.to_platform_design(by["A1"])
    assert r52.jobs(FACES) == plan  # 순서 고정 (seed 0)
    assert [r["slot"] for r in plan["F01"]] != [r["slot"] for r in plan["F02"]]  # 얼굴마다 다른 순서


def test_gate_matches_platform_thresholds():
    ok = {"preservationPct": 100, "outsideSsim": 0.97, "editDeltaE": 3.0}
    assert r52.gate(ok) == (True, [])
    assert r52.gate({**ok, "outsideSsim": 0.969})[1] == ["outside_ssim"]
    assert r52.gate({**ok, "editDeltaE": 2.99, "preservationPct": 99.9})[1] == ["preservation", "edit_delta_e"]
