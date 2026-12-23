"""04-5·07-4 문장·화질 단서 효과의 얼굴별 점검 (사후 분석, API 호출 없음).

    uv run python experiments/ch04_vlm/04_5_face_check.py

두 실험은 이미지 48장(얼굴 4명 × 12조건)의 짝지은 차이를 이미지 단위로 재표집해 95% 구간을 구했다.
같은 얼굴의 조건끼리는 독립이 아니므로, 얼굴 평균 차이 4개로 같은 효과를 다시 본다.
- face_boot: 얼굴 4명을 복원 추출하는 모든 경우(4^4 = 256)의 평균 분포 2.5~97.5 백분위
- t3: 얼굴 평균 4개의 t 구간(자유도 3). 얼굴이 4명뿐일 때 백분위 구간이 좁게 나오는 점을 보완한다
- leave_one_out: 얼굴을 한 명씩 뺀 평균
미리 정한 판정 기준(이미지 단위 구간)과 판정은 바꾸지 않는다.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel.config import RESULTS_DIR
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import bootstrap_ci


def latest(pattern: str) -> Path:
    runs = sorted(p for p in RESULTS_DIR.glob(pattern) if (p / "ratings.csv").exists())
    if not runs:
        raise SystemExit(f"{pattern} 실행 결과가 없습니다. 해당 실험을 먼저 실행하세요.")
    return runs[-1]


def face_summary(diff: pd.Series) -> dict:
    """diff: (face, condition) 색인의 이미지별 차이."""
    diff = diff.dropna()
    by_face = diff.groupby(level="face").mean()
    v = by_face.to_numpy()
    boot = [np.mean(c) for c in itertools.product(v, repeat=len(v))]
    t = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
    return {"diff": float(diff.mean()), "n_images": len(diff), "n_faces": len(v),
            "image_boot": list(bootstrap_ci(np.mean, diff.to_numpy())),
            "by_face": {k: float(x) for k, x in by_face.items()},
            "face_boot": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "t3": [float(x) for x in t],
            "leave_one_out": {k: float(by_face.drop(k).mean()) for k in by_face.index}}


def cells(a: pd.DataFrame, model: str, **cond: str) -> pd.Series:
    d = a[a.model == model]
    for col, val in cond.items():
        d = d[d[col] == val]
    return d.groupby(["face", "condition"]).fit.mean()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    src = {"04-5": latest("*_04_5_bias_probe_*"), "04-5 보완": latest("*_04_5_cross_vendor_*"),
           "07-4": latest("*_07_4_vlm_grounding_*")}
    out: dict = {}
    for name in ("04-5", "04-5 보완"):
        a = pd.read_csv(src[name] / "ratings.csv")
        for m in sorted(a.model.unique()):
            base = cells(a, m, probe="base")
            out[f"{name}|{m}"] = {
                "label_real - label_ai": face_summary(cells(a, m, probe="label_real") - cells(a, m, probe="label_ai")),
                "client_like - client_dislike": face_summary(
                    cells(a, m, probe="client_like") - cells(a, m, probe="client_dislike")),
                **{f"{p} - base": face_summary(cells(a, m, probe=p) - base)
                   for p in ("img_jpeg", "img_blur", "img_small")}}
    a = pd.read_csv(src["07-4"] / "ratings.csv")
    for m in sorted(a.model.unique()):
        def drop(v: str, m: str = m) -> pd.Series:
            return cells(a, m, variant=v) - cells(a, m, variant=f"{v}_dislike")
        out[f"07-4|{m}"] = {"drop(base) - drop(onto_full)": face_summary(drop("base") - drop("onto_full"))}

    run_dir = start_run("04_5_face_check", models={}, params={"post_hoc": True},
                        data={k: v.name for k, v in src.items()})
    finish_run(run_dir, out)
    for k, d in out.items():
        for c, s in d.items():
            faces = " ".join(f"{f}={x:+.2f}" for f, x in s["by_face"].items())
            print(f"{k:26}{c:30}{s['diff']:+.3f} 이미지 {np.round(s['image_boot'], 2)} "
                  f"얼굴 {np.round(s['face_boot'], 2)} t {np.round(s['t3'], 2)} | {faces}")
    print(json.dumps({"결과": run_dir.name}, ensure_ascii=False))


if __name__ == "__main__":
    main()
