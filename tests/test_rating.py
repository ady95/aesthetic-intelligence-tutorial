"""05-3 블라인드 평가 시스템: 저장 계층과 API (작은 가짜 이미지로 검사)."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from aesthetic_intel import pafd
from aesthetic_intel.rating.app import create_app
from aesthetic_intel.rating.store import SD_SLOTS, Store

FACES = ["F01", "F02"]


@pytest.fixture
def study(tmp_path):
    plan = pafd.candidate_plan(FACES)
    images = {}
    for i, cid in enumerate(plan.candidate_id):
        p = tmp_path / "src" / f"{cid}.png"
        p.parent.mkdir(exist_ok=True)
        Image.fromarray(np.full((30, 20, 3), i * 9 % 255, np.uint8)).save(p)
        images[cid] = p
    raters = pd.DataFrame({"rater_id": ["E01", "G01"], "role": ["expert", "general"]})
    assign = pd.DataFrame([(r, f, 1) for r in ("E01", "G01") for f in FACES] + [("E01", "F02", 2)],
                          columns=["rater_id", "face_id", "session"])
    s = Store.create(tmp_path / "study" / "s.sqlite", plan[["candidate_id", "face_id", "slot", "kind"]], images,
                     raters, assign, retest_gap_days=0)
    return s, TestClient(create_app(s)), plan


def answer(t, v=4):
    a = {k: v if k == "fit" else 3 for k in t["items"]}
    a.update({k: 4 for k in t["sd"]})
    return a


def run_block(c, key, t):
    while t["type"] == "rate":
        t = c.post("/api/rate", json={"k": key, "token": t["token"], "answers": answer(t), "rt_ms": 5}).json()
    assert t["type"] == "choose"
    tok = t["tokens"]
    return c.post("/api/choose", json={"k": key, "block_token": t["block_token"], "best": tok[:3],
                                       "worst": tok[3:6]}).json()


def test_full_flow_blind_and_retest(study):
    s, c, plan = study
    keys = s.access_keys()
    t = c.get("/api/next", params={"k": keys["E01"]}).json()
    seen = []
    while t["type"] != "done":
        seen.append(json.dumps(t))
        if t["type"] == "rate":
            assert ("feasibility" in t["items"]) and len(t["sd"]) in (0, 7)
            img = c.get(f"/img/{t['token']}")
            assert img.headers["content-type"] == "image/jpeg"
        t = run_block(c, keys["E01"], t) if t["type"] == "rate" else t
    blob = " ".join(seen)
    for cid in plan.candidate_id:  # 응답 어디에도 후보 ID·슬롯이 없다
        assert cid not in blob
    for word in ("before", "A1", "S1", "soft_arch", "powder", ".png", ".jpg"):
        assert word not in blob
    out = s.export()
    r = out["ratings"]
    assert len(r) == 12 * 3 and not r.duplicated(["assignment_id", "candidate_id"]).any()
    assert r[r.candidate_id.str.split("_").str[1].isin(SD_SLOTS)].sd_soft.notna().all()
    assert set(out["choices"].session) == {1, 2}
    # 재평가: 같은 이미지 파일, 다른 토큰
    first = r[(r.session == 1) & r.candidate_id.str.startswith("F02")].set_index("candidate_id")
    second = r[r.session == 2].set_index("candidate_id")
    assert set(first.index) == set(second.index)


def test_general_rater_has_no_feasibility_and_rejects_bad_input(study):
    s, c, _ = study
    keys = s.access_keys()
    t = c.get("/api/next", params={"k": keys["G01"]}).json()
    assert "feasibility" not in t["items"]
    bad = answer(t, v=8)
    assert c.post("/api/rate", json={"k": keys["G01"], "token": t["token"], "answers": bad}).status_code == 400
    extra = {**answer(t), "feasibility": 3}
    assert c.post("/api/rate", json={"k": keys["G01"], "token": t["token"], "answers": extra}).status_code == 400
    # 다른 평가자의 토큰은 거절
    assert c.post("/api/rate", json={"k": keys["E01"], "token": t["token"], "answers": answer(t)}).status_code == 400
    ok = c.post("/api/rate", json={"k": keys["G01"], "token": t["token"], "answers": answer(t)})
    assert ok.status_code == 200
    # 같은 항목을 두 번 저장하지 않는다
    assert c.post("/api/rate", json={"k": keys["G01"], "token": t["token"], "answers": answer(t)}).status_code == 400
    assert c.get("/api/next", params={"k": "nope"}).status_code == 400


def test_order_fixed_on_reconnect_and_retest_waits(study, tmp_path):
    s, c, _ = study
    keys = s.access_keys()
    a = c.get("/api/next", params={"k": keys["G01"]}).json()
    s2 = Store(s.db)  # 서버 재시작
    b = TestClient(create_app(s2)).get("/api/next", params={"k": keys["G01"]}).json()
    assert a["token"] == b["token"] and a["pos"] == b["pos"] == 1
    s.con.execute("UPDATE meta SET value = '7' WHERE key = 'retest_gap_days'")
    t = c.get("/api/next", params={"k": keys["E01"]}).json()
    for _ in range(2):
        t = run_block(c, keys["E01"], t)
    assert t["type"] == "wait"


def test_images_share_encoding(study):
    s, _, _ = study
    files = sorted(s.img_dir.glob("*.jpg"))
    q = {json.dumps(Image.open(f).quantization, sort_keys=True) for f in files}
    sizes = {Image.open(f).size for f in files}
    assert len(q) == 1 and len(sizes) == 1
    assert all("exif" not in Image.open(f).info for f in files)


def test_concurrent_requests(study):
    """여러 평가자가 동시에 접속해도 조회가 섞이지 않는다 (05-3 첫 실행에서 잠금 없는 조회가 깨졌다)."""
    from concurrent.futures import ThreadPoolExecutor

    s, c, _ = study
    keys = s.access_keys()
    toks = {r: c.get("/api/next", params={"k": k}).json()["token"] for r, k in keys.items()}

    def hit(i):
        r = list(keys)[i % 2]
        a = c.get(f"/img/{toks[r]}")
        b = c.get("/api/next", params={"k": keys[r]})
        return a.status_code, b.status_code, b.json()["token"] == toks[r]

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(hit, range(400)))
    assert all(x == (200, 200, True) for x in res)
