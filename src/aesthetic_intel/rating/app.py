"""블라인드 평가 화면 API (FastAPI).

    uv sync --extra app
    uv run python -m aesthetic_intel.rating.app --db data/rating/<연구>/study.sqlite --port 8765

평가자는 /?k=<접속 키> 로 들어온다. 응답에는 무작위 토큰과 문항만 있고 후보 ID·슬롯·파일명은 없다.
기본값은 이 컴퓨터에서만 접속(127.0.0.1). 외부 평가자를 받을 때는 HTTPS 역방향 프록시 뒤에 둔다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from aesthetic_intel.rating.store import Rejected, Store, rubric_for

STATIC = Path(__file__).parent / "static"
NO_STORE = {"Cache-Control": "no-store"}


class RateIn(BaseModel):
    k: str
    token: str
    answers: dict[str, int]
    rt_ms: int | None = None


class PairIn(BaseModel):
    k: str
    pair_token: str
    choice: str
    rt_ms: int | None = None


class ChooseIn(BaseModel):
    k: str
    block_token: str
    best: list[str]
    worst: list[str]
    rt_ms: int | None = None


def create_app(store: Store) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def guard(fn):
        try:
            return fn()
        except Rejected as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"), headers=NO_STORE)

    @app.get("/api/rubric")
    def rubric(k: str) -> JSONResponse:
        r = guard(lambda: store.rater(k))
        return JSONResponse(rubric_for(r["role"]), headers=NO_STORE)

    @app.get("/api/next")
    def next_task(k: str) -> JSONResponse:
        t = guard(lambda: store.next_task(k))
        return JSONResponse({"type": t.kind, **t.payload}, headers=NO_STORE)

    @app.get("/img/{token}")
    def image(token: str) -> Response:
        data = guard(lambda: store.image(token))
        return Response(data, media_type="image/jpeg", headers=NO_STORE)

    @app.post("/api/rate")
    def rate(body: RateIn) -> JSONResponse:
        guard(lambda: store.rate(body.k, body.token, body.answers, body.rt_ms))
        return next_task(body.k)

    @app.post("/api/choose")
    def choose(body: ChooseIn) -> JSONResponse:
        guard(lambda: store.choose(body.k, body.block_token, body.best, body.worst, body.rt_ms))
        return next_task(body.k)

    @app.post("/api/pair")
    def pair(body: PairIn) -> JSONResponse:
        guard(lambda: store.pair(body.k, body.pair_token, body.choice, body.rt_ms))
        return next_task(body.k)

    @app.middleware("http")
    async def no_referrer(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["Referrer-Policy"] = "no-referrer"  # 접속 키가 담긴 주소를 밖으로 넘기지 않는다
        return resp

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    uvicorn.run(create_app(Store(args.db)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
