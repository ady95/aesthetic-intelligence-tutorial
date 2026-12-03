"""실험 실행 기록.

책의 [검증] 배지에는 실험 일자, 데이터 규모, 모델 ID가 들어간다.
실험을 시작할 때 start_run()으로 기록 폴더를 만들고, 끝나면 finish_run()으로 결과를 남긴다.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .config import REPO_ROOT, RESULTS_DIR


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def start_run(experiment: str, *, models: dict, data: dict, params: dict | None = None) -> Path:
    """results/<날짜>_<실험명>_<시각>/run.json을 만들고 폴더 경로를 돌려준다.

    models 예: {"vlm": "<모델 ID>"}
    data 예: {"dataset": "synthetic_v1", "faces": 30, "candidates": 12}
    """
    now = datetime.now()
    run_dir = RESULTS_DIR / f"{now:%Y-%m-%d}_{experiment}_{now:%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=False)
    record = {
        "experiment": experiment,
        "started": now.isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(terse=True),
        "models": models,
        "data": data,
        "params": params or {},
    }
    (run_dir / "run.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return run_dir


def finish_run(run_dir: Path, summary: dict) -> None:
    """집계 결과(표본 수, 신뢰구간, 제외 건수 등)를 run.json에 추가한다."""
    path = run_dir / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["finished"] = datetime.now().isoformat(timespec="seconds")
    record["summary"] = summary
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
