"""08-5 보조: CV 측정 단계(03-2 특성 추출)에서 시간이 어디에 쓰이는지 cProfile로 나눈다.

    uv sync --extra features --extra ml
    uv run python experiments/ch08_engine/08_5_profile_cv.py

08-5 본 실험과 같은 이미지(합성 인물 3명 × 12장 = 36장)를 GPU로 처리하면서 함수별 누적 시간을 잰다.
cProfile 자체의 부담 때문에 전체 시간은 08-5 본 실험보다 길게 나온다. 비율만 본다.
"""

from __future__ import annotations

import cProfile
import json
import pstats
import sys
import time

from aesthetic_intel import engine as en
from aesthetic_intel.records import finish_run, start_run

TIME_FACES = ("F01", "F07", "M05")
# (파일 이름 끝, 함수 이름) → 표시 이름
GROUPS = {
    ("colorconv.py", "rgb2lab"): "Lab 색 변환 (skimage rgb2lab)",
    ("brow_seg.py", "parse"): "얼굴 분할 (SegFormer 전처리·추론)",
    ("landmarks.py", "detect"): "랜드마크 (MediaPipe)",
    ("landmarks.py", "load_rgb"): "이미지 읽기",
}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import torch

    from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
    from aesthetic_intel.features.brow_seg import FaceParser
    from aesthetic_intel.features.seg_shape import shape_color_features

    run_dir = start_run("08_5_profile_cv", models={"engine": en.VERSION},
                        data={"render_batch": en.RENDER_BATCH.name, "time_faces": TIME_FACES}, params={"device": "cuda"})
    t0 = time.time()
    paths = [en.RENDER_BATCH / f"{c}.png" for f in TIME_FACES
             for c in en.plan([f]).candidate_id if not c.endswith("_before")] + \
        [en.RENDER_BATCH / f"{f}_before.png" for f in TIME_FACES]
    parser = FaceParser(device="cuda")
    with LandmarkDetector() as det:
        rgb = load_rgb(paths[0])
        extract(rgb, det, parser)  # 예열
        shape = list(rgb.shape)
        prof = cProfile.Profile()
        prof.enable()
        for p in paths:
            rgb = load_rgb(p)
            feats, lm, labels = extract(rgb, det, parser)
            if lm is not None:
                shape_color_features(rgb, lm, labels, feats)
        torch.cuda.synchronize()
        prof.disable()
    st = pstats.Stats(prof).stats
    total = sum(v[2] for v in st.values())  # 자체 시간(tottime)의 합 = 측정 구간 전체
    groups = {}
    for (fname, _, func), (_, ncalls, _, ct, _) in st.items():
        for (suffix, name), label in GROUPS.items():
            if fname.replace("\\", "/").endswith(suffix) and func == name:
                g = groups.setdefault(label, {"calls": 0, "s": 0.0})
                g["calls"] += ncalls
                g["s"] += ct
    for g in groups.values():
        g["share"] = g["s"] / total
        g["calls_per_image"] = g["calls"] / len(paths)
    summary = {"images": len(paths), "image_shape": shape, "profiled_total_s": total,
               "per_image_s": total / len(paths), "groups": groups, "elapsed_min": round((time.time() - t0) / 60, 1)}
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
