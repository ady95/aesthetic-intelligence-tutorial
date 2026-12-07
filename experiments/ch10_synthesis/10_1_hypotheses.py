"""10-1 핵심 연구 가설 검증 결과: 03~09장 가설 대장(hypotheses.csv)을 RQ·판정·근거별로 집계한다.

hypotheses.csv는 각 절 페이지의 가설 판정을 한 줄씩 옮긴 대장이다 (판정 문구는 페이지 표현을 따른다).
- verdict: 지지 / 부분 지지 / 기각 / 판정 불가 (대체로 지지·경계·단서 있는 지지는 "지지"로 세고 statement에 적었다)
- basis : 판정에 쓴 자료. 실측(렌더·CV 측정) / VLM / LLM / 가상(가상 취향 세계 등 시뮬레이션) / 봇(모의 평가자). "+"로 여러 개
- cause : 지지가 아닌 가설(부분 지지·기각·판정 불가)의 주된 원인. 페이지가 적은 원인을 다음 6개로 묶었다 (10-3)
          측정 정의 / 렌더 / AI 모델 특성(VLM·LLM·임베딩) / 표본·해상도 / 설계·구현(가설·방법·코드 설계의 잘못) /
          효과 크기(효과가 예상보다 작거나 반대)

    uv run python experiments/ch10_synthesis/10_1_hypotheses.py [--pages <원고 pages 폴더>]

--pages를 주면 대장의 (페이지, 가설 ID)가 실제 원고 페이지에 있는지 대조한다 (원고 저장소는 이 저장소 밖).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from aesthetic_intel.records import finish_run, start_run

HERE = Path(__file__).parent
VERDICTS = ["지지", "부분 지지", "기각", "판정 불가"]
RQ_ORDER = ["RQ1", "RQ2~4 도구", "RQ5", "RQ6", "RQ7", "RQ8", "RQ9"]


def basis_group(b: str) -> str:
    """판정 근거를 세 묶음으로: 사람 대신 가정한 세계(가상·봇)가 들어가면 '가상·봇', AI 응답이 들어가면 'AI 응답'."""
    parts = set(b.split("+"))
    if parts & {"가상", "봇"}:
        return "가상·봇"
    if parts & {"VLM", "LLM"}:
        return "AI 응답"
    return "실측"


def check_pages(df: pd.DataFrame, pages: Path) -> list[str]:
    missing = []
    for (page, hid), _ in df.groupby(["page", "id"]):
        files = list(pages.glob(f"{page}-*.md"))
        if len(files) != 1 or hid not in files[0].read_text(encoding="utf-8"):
            missing.append(f"{page}/{hid}")
    return missing


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=Path)
    a = ap.parse_args()
    df = pd.read_csv(HERE / "hypotheses.csv", dtype=str)
    assert df.verdict.isin(VERDICTS).all(), df[~df.verdict.isin(VERDICTS)]
    assert not df.duplicated(["page", "id"]).any()
    df["group"] = df.basis.map(basis_group)
    df["chapter"] = df.page.str[:2]
    run_dir = start_run("10_1_hypotheses", models={},
                        data={"hypotheses": len(df), "pages": int(df.page.nunique()), "chapters": "03~09"},
                        params={"verdicts": VERDICTS})

    def table(by: str, order: list[str]) -> dict:
        t = pd.crosstab(df[by], df.verdict).reindex(index=order, columns=VERDICTS, fill_value=0)
        t["합계"] = t.sum(axis=1)
        t["지지 비율"] = (t["지지"] / t["합계"]).round(3)
        return {k: {c: (float(v) if c == "지지 비율" else int(v)) for c, v in row.items()} for k, row in t.iterrows()}

    S = {
        "n": len(df),
        "by_verdict": {v: int((df.verdict == v).sum()) for v in VERDICTS},
        "by_rq": table("rq", RQ_ORDER),
        "by_group": table("group", ["실측", "AI 응답", "가상·봇"]),
        "by_chapter": table("chapter", sorted(df.chapter.unique())),
        "human_data": 0,  # 03~09장 어느 가설도 실제 사람 평가를 쓰지 않았다
    }
    S["support_rate"] = round(S["by_verdict"]["지지"] / len(df), 3)
    nd = df[df.verdict != "지지"].fillna({"cause": ""})
    assert (nd.cause != "").all() and (df[df.verdict == "지지"].cause.fillna("") == "").all()
    S["by_cause"] = nd.cause.value_counts().to_dict()
    S["cause_by_chapter"] = {c: g.cause.value_counts().to_dict() for c, g in nd.groupby("chapter")}
    if a.pages:
        S["page_check_missing"] = check_pages(df, a.pages)
    df.to_csv(run_dir / "hypotheses_grouped.csv", index=False, encoding="utf-8")
    finish_run(run_dir, S)
    print(json.dumps(S, ensure_ascii=False, indent=1))
    print(run_dir.name)


if __name__ == "__main__":
    main()
