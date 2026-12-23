"""09-3 보완(사후 분석): 눈썹·헤어 변경 영역이 크게 겹친 얼굴을 빼면 요인 효과가 달라지는가. API 호출 없음.

    uv run python experiments/ch09_transfer/09_3_overlap_check.py [--px 5000]

합성할 때 겹친 픽셀은 눈썹 렌더가 덮으므로, 앞머리 일부가 원래 머리색으로 남는다. 이 흔적이 눈썹 × 헤어 상호작용으로
잡힐 수 있어 전체, 겹침이 큰 얼굴 제외, 겹침이 전혀 없는 얼굴만의 세 집합을 나란히 계산한다.
결과를 본 뒤에 추가한 분석이라 09-3의 가설 판정은 바꾸지 않는다.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from aesthetic_intel import domain_eval as de
from aesthetic_intel import engine as en
from aesthetic_intel.config import DATA_DIR
from aesthetic_intel.records import finish_run, start_run

_spec = importlib.util.spec_from_file_location("m093", Path(__file__).with_name("09_3_harmony.py"))
m093 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m093)
INTER = ("BL", "BH", "LH", "BLH")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--px", type=int, default=5000)
    a = ap.parse_args()
    base = en.latest("*_09_3_harmony_*")
    meta = json.loads((base / "run.json").read_text(encoding="utf-8"))
    info = json.loads((DATA_DIR / "renders" / meta["data"]["compose_dir"] / "manifest.json").read_text(encoding="utf-8"))
    px = pd.Series({f: x["max_overlap_px"]["BH"] for f, x in info["faces"].items()})
    sets = {"all": list(px.index), "small": list(px[px < a.px].index), "none": list(px[px == 0].index)}
    v = pd.read_csv(base / "ratings.csv")
    run_dir = start_run("09_3_overlap_check", models={"vlm": de.MODELS}, data={"base_run": base.name},
                        params={"px": a.px, "status": "사후 분석 (가설 없음)"})
    out = {"n_faces": {k: len(f) for k, f in sets.items()}, "sets": {}}
    for name, faces in sets.items():
        res, cells_all = {}, []
        for m in de.MODELS:
            vm = v[(v.model == m) & v.face.isin(faces)]
            cells = m093.cell_table(vm, "harmony").xs(m, level="model")
            cells_all.append(cells)
            e = m093.effects(cells)
            ss = (e.mean() ** 2)
            res[m] = {"effects": {k: [round(x, 4) for x in (float(e[k].mean()), *m093.boot_ci(e[k].to_numpy()))]
                                  for k in m093.EFFECTS},
                      "interaction_share": round(float(ss[list(INTER)].sum() / ss.sum()), 4),
                      "top_hhh": round(m093.top_share(cells), 4), "quality": round(float(vm.image_quality.mean()), 4)}
        res["top_hhh_both"] = round(m093.top_share(pd.concat(cells_all).groupby(level=0).mean()), 4)
        out["sets"][name] = res
    finish_run(run_dir, summary=out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
