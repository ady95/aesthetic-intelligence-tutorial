"""08-3 개인화 스타일 순위 시스템: 품질·실현 가능성 게이트 → 순위 → 근거, 통합 평가 API.

    uv sync --extra features --extra ontology --extra app
    uv run python experiments/ch08_engine/08_3_ranking_api.py

모형은 사전 가중치(BFS 01-5: 0.20G + 0.15S + 0.25E + 0.25P + 0.15I)다. A단계에는 학습할 사람 데이터가 없기 때문이다.
1부 게이트: 렌더 360장(05-2) + 08-2 VLM 이미지 자연스러움. 05-3에서 눈으로 확인한 실패(F03·M02 눈썹이 머리카락 위)와 대조
2부 API: 30명 요청(실제 G·렌더 측정 강도·VLM 자연스러움, 목표 2, S·E 미관측), 비정상 요청 6종, 지연(FastAPI TestClient)
3부 재렌더 강건성: A1 대신 A1r(같은 디자인 재렌더)의 G·강도를 넣었을 때 1순위 유지 비율
4부 피드백: 가상 고객 봇(06장 세계 π = 0.5, 20회)이 05-4 흐름대로 자기 후보 12개 평가(P) 후 쌍 32개에 답할 때 true_acc

가설 (실행 전에 고정)
- H3-1 계약: 30명 응답이 모두 응답 스키마를 통과하고 fail 후보에는 순위가 없으며, 비정상 요청 6종이 모두 422로 거부된다
- H3-2 지연: /v1/evaluate p95 < 50 ms (후보 12, 쌍 32, 프로세스 안 TestClient, 30명 × 20회)
- H3-3 재렌더 강건성: A1 → A1r로 바꿔도 1순위가 유지되는 얼굴이 80% 이상이다 (쌍 없음)
- H3-4 피드백: 쌍 32개 응답 후 true_acc가 응답 전(본인 평가만)보다 평균 0.05 이상 높다 (봇 30명 × 20회)
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from aesthetic_intel import engine as en
from aesthetic_intel import preference as pf
from aesthetic_intel.engine_api import EvaluateResponse, create_app
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

KNOWN_FAIL = ("F03", "M02")  # 05-3 봇 검증 중 눈으로 확인: 눈썹이 머리카락 위에 그려짐 (Gate 통과)
N_BOT, N_LAT = 20, 20
HYP = {
    "H3-1": "30명 응답 스키마 통과, fail 후보 순위 없음, 비정상 요청 6종 모두 422",
    "H3-2": "/v1/evaluate p95 < 50 ms (후보 12, 쌍 32)",
    "H3-3": "A1 → A1r 교체 후 1순위 유지 얼굴 ≥ 80%",
    "H3-4": "쌍 32개 후 true_acc − 본인 평가만 ≥ 0.05 (평균)",
}


def load_inputs() -> dict:
    P, R, F = en.plan(), en.render_table(), en.face_table()
    rs = en.reasoner(F)
    G, fires = en.ontology_scores(rs, P, R, F)
    inten = en.measured_intensity(P, R, F)
    from aesthetic_intel import ontology as on

    for f in en.face_ids():  # 재렌더 A1r의 G (A1 설계값 + 재렌더 측정값)
        row = P[P.candidate_id == f"{f}_A1"].iloc[0]
        G[f"{f}_A1r"] = rs.score(rs.evaluate(on.Case(face=F.loc[f].to_dict(), design=en.design_dict(row),
                                                     measured=R.loc[f"{f}_A1r"].to_dict()),
                                             statuses=on.USABLE["research"]))
    try:
        v = en.vlm_ratings()
        q = v[~v.image.str.endswith("r")].groupby("image").image_quality.mean()
    except FileNotFoundError:
        q = pd.Series(dtype=float)
    return {"P": P, "R": R, "F": F, "rs": rs, "G": G, "fires": fires, "inten": inten, "q": q,
            "geom": pf.face_geometry(en.face_ids())}


def candidate(inp: dict, cid: str, src: str | None = None, P_val: float | None = None) -> dict:
    """요청용 후보. src: 엔진값·렌더를 가져올 다른 이미지 (재렌더 시험)."""
    P, R = inp["P"], inp["R"]
    row = P[P.candidate_id == cid].iloc[0]
    s = src or cid
    design = {k: (float(v) if not isinstance(v, str) else v) for k, v in en.design_dict(row).items()}
    rr = R.loc[s] if s in R.index else None
    render = None if rr is None else {"accepted": bool(rr.accepted), "ok": bool(rr.ok), "warn": bool(rr.warn),
                                      "measured": bool(np.isfinite(rr.seg_thickness))}
    g = inp["G"].get(s, np.nan)
    it = inp["inten"].get(s, np.nan)
    q = inp["q"].get(s, np.nan) if s in inp["q"].index else np.nan
    eng = {"G": None if not np.isfinite(g) else float(g)}
    if P_val is not None:
        eng["P"] = float(P_val)
    return {"candidate_id": cid, "design": design, "engines": eng, "intensity": None if not np.isfinite(it) else float(it),
            "render": render, "vlm_quality": None if not np.isfinite(q) else float(q)}


def request(inp: dict, fid: str, goal: int | None = 2, swap: dict | None = None, P_vals=None, pairs=None) -> dict:
    cids = inp["P"][inp["P"].face_id == fid].candidate_id.tolist()
    swap = swap or {}
    cands = [candidate(inp, c, swap.get(c), None if P_vals is None else P_vals[i]) for i, c in enumerate(cids)]
    return {"geometry": inp["geom"].loc[fid].round(6).tolist(), "goal": goal, "candidates": cands,
            "pairs": pairs or []}


def bad_requests(base: dict) -> dict[str, dict]:
    b = json.loads(json.dumps(base))
    out = {}
    x = json.loads(json.dumps(b))
    x["candidates"][1]["candidate_id"] = x["candidates"][0]["candidate_id"]
    out["중복 후보 id"] = x
    x = json.loads(json.dumps(b))
    x["pairs"] = [{"left": "없는후보", "right": b["candidates"][0]["candidate_id"], "choice": "left"}]
    out["목록에 없는 쌍"] = x
    x = json.loads(json.dumps(b))
    x["pairs"] = [{"left": b["candidates"][0]["candidate_id"], "right": b["candidates"][0]["candidate_id"],
                   "choice": "left"}]
    out["같은 후보끼리 쌍"] = x
    x = json.loads(json.dumps(b))
    x["goal"] = 7
    out["목표 범위 밖"] = x
    x = json.loads(json.dumps(b))
    x["geometry"] = [0.1, 0.2]
    out["얼굴 기하 길이"] = x
    x = json.loads(json.dumps(b))
    x["candidates"][0]["engines"] = {"Z": 1.0}
    out["알 수 없는 엔진"] = x
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    model = en.Model.prior()
    run_dir = start_run("08_3_ranking_api", models={"engine": en.VERSION, "weights": "BFS prior (01-5)"},
                        data={"faces": "synthetic_v1 30", "render_batch": en.RENDER_BATCH.name},
                        params={"n_bot": N_BOT, "n_latency": N_LAT, "known_fail": KNOWN_FAIL, "hypotheses": HYP})
    t0 = time.time()
    inp = load_inputs()
    ids = en.face_ids()
    client = TestClient(create_app(model))

    # ---- 1부 게이트
    rows = []
    for _, row in inp["P"].iterrows():
        c = row.candidate_id
        r = inp["R"].loc[c].to_dict() if c in inp["R"].index else None
        q = inp["q"].get(c, np.nan) if c in inp["q"].index else np.nan
        g = en.gate(en.design_dict(row), r, None if not np.isfinite(q) else float(q))
        rows.append({"face": row.face_id, "candidate_id": c, "status": g.status, "reasons": " / ".join(g.reasons),
                     "measure_fail": "눈썹 측정 실패" in " ".join(g.reasons),
                     "platform_warn": "플랫폼 경고" in " ".join(g.reasons),
                     "vlm_low": "VLM" in " ".join(g.reasons)})
    gt = pd.DataFrame(rows)
    gt.to_csv(run_dir / "gate.csv", index=False, encoding="utf-8-sig")
    renders = gt[~gt.candidate_id.str.endswith("_before")]
    by_face = renders.groupby("face").agg(renders=("status", "size"), flagged=("status", lambda s: int((s != "pass").sum())),
                                          measure_fail=("measure_fail", "sum"), platform_warn=("platform_warn", "sum"),
                                          vlm_low=("vlm_low", "sum"))
    by_face.to_csv(run_dir / "gate_by_face.csv", encoding="utf-8-sig")
    known = by_face.loc[list(KNOWN_FAIL)]
    other = by_face.drop(list(KNOWN_FAIL))
    gate_sum = {"status": gt.status.value_counts().to_dict(),
                "known_fail_flagged": {f: f"{int(known.loc[f, 'flagged'])}/{int(known.loc[f, 'renders'])}"
                                       for f in KNOWN_FAIL},
                "other_flagged": int(other.flagged.sum()), "other_renders": int(other.renders.sum()),
                "other_faces_with_flags": other[other.flagged > 0].flagged.astype(int).to_dict(),
                "vlm_low": int(renders.vlm_low.sum()), "vlm_low_faces": renders[renders.vlm_low].face.value_counts().to_dict()}

    # ---- 2부 API 계약·지연
    schema_ok, fail_unranked, examples = [], [], {}
    for fid in ids:
        res = client.post("/v1/evaluate", json=request(inp, fid))
        ok = res.status_code == 200
        body = res.json() if ok else {}
        try:
            EvaluateResponse.model_validate(body)
        except Exception:  # noqa: BLE001
            ok = False
        schema_ok.append(ok)
        fail_unranked.append(all(it["rank"] is None for it in body.get("ranking", []) if it["gate"] == "fail"))
        if fid in ("F01", "M02"):
            examples[fid] = body["ranking"][:3]
    leak = any(k in json.dumps(examples, ensure_ascii=False) for k in ("png", "renders", "data/", "\\\\"))
    bad = {name: client.post("/v1/evaluate", json=b).status_code for name, b in bad_requests(request(inp, "F01")).items()}
    health = client.get("/v1/health").json()

    rng = np.random.default_rng([SEED, 83])
    faces = pf.Faces.load(ids)
    d0 = pf.draw(faces, pf.World(personal=0.5), rng)
    lat = []
    for _ in range(N_LAT):
        for fid in ids:
            cids = faces.cids[fid]
            sch = d0.pairs[fid]
            tr = sch[sch.split == "train"].head(32)
            pairs = [{"left": r.left, "right": r.right, "choice": "left" if r.y == 1 else "right"} for r in tr.itertuples()]
            body = request(inp, fid, P_vals=d0.P[fid], pairs=pairs)
            t = time.perf_counter()
            client.post("/v1/evaluate", json=body)
            lat.append((time.perf_counter() - t) * 1000)
            assert len(cids) == 12
    lat = np.array(lat)

    # ---- 3부 재렌더 강건성
    keep_top, a1_rank_change = [], []
    for fid in ids:
        r0 = client.post("/v1/evaluate", json=request(inp, fid)).json()["ranking"]
        r1 = client.post("/v1/evaluate", json=request(inp, fid, swap={f"{fid}_A1": f"{fid}_A1r"})).json()["ranking"]
        top0 = next(it["candidate_id"] for it in r0 if it["rank"] == 1)
        top1 = next(it["candidate_id"] for it in r1 if it["rank"] == 1)
        keep_top.append(top0 == top1)
        ra = {it["candidate_id"]: it["rank"] for it in r0}
        rb = {it["candidate_id"]: it["rank"] for it in r1}
        if ra.get(f"{fid}_A1") is not None and rb.get(f"{fid}_A1") is not None:
            a1_rank_change.append(abs(ra[f"{fid}_A1"] - rb[f"{fid}_A1"]))

    # ---- 4부 피드백 (봇)
    fb = []
    for r in range(N_BOT):
        d = pf.draw(faces, pf.World(personal=0.5), np.random.default_rng([SEED, 83, r]))
        for fid in ids:
            sch = d.pairs[fid]
            tr = sch[sch.split == "train"]
            res = {}
            for n in (0, 8, 32):
                pairs = [{"left": x.left, "right": x.right, "choice": "left" if x.y == 1 else "right"}
                         for x in tr.head(n).itertuples()]
                body = client.post("/v1/evaluate", json=request(inp, fid, P_vals=d.P[fid], pairs=pairs)).json()
                score = {it["candidate_id"]: it["score"] for it in body["ranking"]}
                s = np.array([score[c] for c in faces.cids[fid]])
                res[n] = (pf.true_acc(s, d.u[fid]), pf.top_hit(s, d.u[fid], 1))
            fb.append({"rep": r, "face": fid, **{f"true_acc_{n}": res[n][0] for n in res},
                       **{f"top1_{n}": res[n][1] for n in res}})
    fbd = pd.DataFrame(fb)
    fbd.to_csv(run_dir / "feedback.csv", index=False, encoding="utf-8-sig")
    gain = fbd.groupby("rep").apply(lambda g: (g.true_acc_32 - g.true_acc_0).mean(), include_groups=False).to_numpy()

    h = {
        "H3-1": bool(all(schema_ok) and all(fail_unranked) and all(c == 422 for c in bad.values())),
        "H3-2": bool(np.percentile(lat, 95) < 50),
        "H3-3": bool(np.mean(keep_top) >= 0.8),
        "H3-4": bool(gain.mean() >= 0.05),
    }
    summary = {
        "gate": gate_sum,
        "api": {"schema_ok": int(sum(schema_ok)), "faces": len(ids), "fail_unranked": bool(all(fail_unranked)),
                "bad_requests": bad, "health": health, "path_leak": leak,
                "latency_ms": {"n": len(lat), "median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)),
                               "max": float(lat.max())}, "examples": examples},
        "rerender": {"top1_kept": float(np.mean(keep_top)), "faces": len(keep_top),
                     "a1_rank_change_mean": float(np.mean(a1_rank_change)), "a1_rank_changed": int(np.sum(np.array(a1_rank_change) > 0))},
        "feedback": {k: float(fbd[k].mean()) for k in fbd.columns if k.startswith(("true_acc", "top1"))} |
                    {"gain32": float(gain.mean()), "gain32_range": [float(gain.min()), float(gain.max())]},
        "hypotheses": {k: {"claim": HYP[k], "supported": v} for k, v in h.items()},
        "elapsed_min": round((time.time() - t0) / 60, 1),
    }
    finish_run(run_dir, summary=summary)
    print(json.dumps({k: summary[k] for k in ("gate", "rerender", "feedback", "hypotheses")}, ensure_ascii=False,
                     indent=1, default=str))


if __name__ == "__main__":
    main()
