"""08-3 통합 평가 API (FastAPI): 엔진값을 받아 게이트 → 순위 → 근거를 돌려준다.

엔진값(G·S·E·P·V, 렌더 측정 강도)은 미리 계산해 둔다. VLM 호출은 1회 수 초가 걸리고 비용이 들므로 요청 경로에 두지 않는다.
API는 상태를 저장하지 않는다: 고객의 쌍 비교 응답 전체를 요청마다 보내면, 그때마다 개인 보정을 다시 계산한다.
응답에는 이미지·파일 경로·VLM 원문을 넣지 않는다.

    uv sync --extra app
    uv run python -m aesthetic_intel.engine_api --port 8766    # 사전 가중치(BFS) 모형으로 실행 (기본 127.0.0.1)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator, model_validator

from aesthetic_intel import engine as en
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf


class RenderInfo(BaseModel):
    accepted: bool
    ok: bool
    warn: bool = False
    measured: bool = True  # 렌더에서 눈썹 측정 성공 여부


class Candidate(BaseModel):
    candidate_id: str = Field(min_length=1, max_length=64)
    design: dict[str, float | str] = Field(default_factory=dict)  # 원본 얼굴은 빈 dict
    engines: dict[Literal["G", "S", "E", "P", "V"], float | None] = Field(default_factory=dict)
    intensity: float | None = None   # 렌더 측정 강도 (I 계산용)
    render: RenderInfo | None = None
    vlm_quality: float | None = Field(default=None, ge=1, le=5)


class Pair(BaseModel):
    left: str
    right: str
    choice: Literal["left", "right"]

    @model_validator(mode="after")
    def _distinct(self):
        if self.left == self.right:
            raise ValueError("left와 right가 같습니다")
        return self


class EvaluateRequest(BaseModel):
    geometry: list[float] = Field(min_length=3, max_length=3)  # 얼굴 기하 z (face_aspect, brow_eye_gap, jaw_cheek_ratio)
    goal: int | None = Field(default=None, ge=0, le=4)
    candidates: list[Candidate] = Field(min_length=2, max_length=20)
    pairs: list[Pair] = Field(default_factory=list, max_length=200)
    exclude_flagged: bool = False

    @field_validator("candidates")
    @classmethod
    def _unique(cls, v):
        ids = [c.candidate_id for c in v]
        if len(set(ids)) != len(ids):
            raise ValueError("candidate_id가 겹칩니다")
        return v

    @model_validator(mode="after")
    def _pairs_known(self):
        ids = {c.candidate_id for c in self.candidates}
        bad = [p for p in self.pairs if p.left not in ids or p.right not in ids]
        if bad:
            raise ValueError(f"후보 목록에 없는 쌍 {len(bad)}개")
        return self


class Item(BaseModel):
    candidate_id: str
    rank: int | None
    score: float
    sd: float
    gate: str
    gate_reasons: list[str]
    rationale: list[str]


class EvaluateResponse(BaseModel):
    version: str
    model_source: str
    n_pairs: int
    missing_engines: list[str]
    ranking: list[Item]


def _design_frame(cands: list[Candidate]) -> pd.DataFrame:
    rows = []
    for c in cands:
        d = c.design
        row = {"candidate_id": c.candidate_id, "slot": "before" if not d else "x"}
        for k in ("shape", "technique", "pigment"):
            row[k] = d.get(k, pafd.DEFAULT.get(k) if d else None)
        for k in ("thickness", "length", "archHeight", "angle"):
            row[k] = float(d.get(k, 0.0 if k == "angle" else 0.5)) if d else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(model: en.Model, req: EvaluateRequest) -> EvaluateResponse:
    cands = req.candidates
    cids = [c.candidate_id for c in cands]
    X = pf.design_features(_design_frame(cands)).to_numpy()
    eng: dict[str, np.ndarray | None] = {}
    for k in ("G", "S", "E", "P", "V"):
        vals = [c.engines.get(k) for c in cands]
        eng[k] = None if all(v is None for v in vals) else np.array([np.nan if v is None else v for v in vals], float)
    inten = np.array([np.nan if c.intensity is None else c.intensity for c in cands], float)
    eng["I"] = None if req.goal is None or np.all(np.isnan(inten)) else en.goal_fit(inten, req.goal)
    F, names, miss = en.features(model.blocks, X, np.asarray(req.geometry, float), eng)
    ix = {c: i for i, c in enumerate(cids)}
    pairs = None
    if req.pairs:
        pairs = (np.array([ix[p.left] for p in req.pairs]), np.array([ix[p.right] for p in req.pairs]),
                 np.array([1 if p.choice == "left" else 0 for p in req.pairs]))
    pred = model.predict(F, names, miss, pairs)
    gates = {}
    for c in cands:
        r = None if c.render is None else {"accepted": c.render.accepted, "ok": c.render.ok, "warn": c.render.warn,
                                           "seg_thickness": 0.0 if c.render.measured else np.nan}
        gates[c.candidate_id] = en.gate(c.design, r, c.vlm_quality)
    rk = en.rank(pred, cids, gates, req.exclude_flagged)
    items = []
    for _, row in rk.iterrows():
        j = ix[row.candidate_id]
        items.append(Item(candidate_id=row.candidate_id, rank=None if pd.isna(row["rank"]) else int(row["rank"]),
                          score=float(pred.score[j]), sd=float(pred.sd[j]), gate=row.gate,
                          gate_reasons=list(gates[row.candidate_id].reasons), rationale=en.explain(pred, j)))
    return EvaluateResponse(version=en.VERSION, model_source=model.source, n_pairs=len(req.pairs),
                            missing_engines=[k for k, m in miss.items() if m], ranking=items)


def create_app(model: en.Model | None = None) -> FastAPI:
    model = model or en.Model.prior()
    app = FastAPI(title="Aesthetic Intelligence Engine", version=en.VERSION)

    @app.get("/v1/health")
    def health() -> dict:
        return {"status": "ok", "version": en.VERSION, "model_source": model.source, "blocks": list(model.blocks)}

    @app.post("/v1/evaluate", response_model=EvaluateResponse)
    def _evaluate(req: EvaluateRequest) -> EvaluateResponse:
        return evaluate(model, req)

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--model", default=None, help="Model.to_json() 파일 (기본: 사전 가중치)")
    a = ap.parse_args()
    model = en.Model.from_json(Path(a.model).read_text(encoding="utf-8")) if a.model else en.Model.prior()
    uvicorn.run(create_app(model), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
