"""03-4 디자인 파라미터 렌더 배치 (기존 시술 시뮬레이션 플랫폼 호출).

플랫폼 개발 서버(또는 NEXT_PUBLIC_E2E=1 빌드)를 띄운 뒤 실행한다. 플랫폼 코드는 수정하지 않고,
화면 조작과 테스트용 상태 훅(window.__browSim, window.__browEval)만 사용한다.

    uv run python experiments/ch03_features/03_4_render_batch.py --base http://localhost:3101 \
        --platform-dir <플랫폼 저장소 경로>

설계: 기준 디자인에서 파라미터 하나만 낮음/높음으로 바꾸는 한 번에 한 요인(OFAT) 설계.
얼굴 4명 × (기준 1 + 5개 파라미터 × 2수준) = 44장.

산출물: data/renders/<batch_id>/
- <face>_<condition>.png   렌더 결과 (원본 크기, 플랫폼 재합성 후)
- <face>_before.png        같은 해상도의 원본
- manifest.json            조건·디자인·의도 윤곽(다각형)·품질 지표·지연시간·플랫폼 커밋
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from aesthetic_intel.config import DATA_DIR, SYNTHETIC_DIR, load_settings

FACES = ["F01", "F11", "M04", "M13"]
BASE_DESIGN = {
    "technique": "powder", "pigment": "dark_brown", "existingHair": "clean",
    "symmetric": True, "seed": 7,
    "params": {"shape": "soft_arch", "thickness": 0.5, "length": 0.5, "archHeight": 0.5,
               "angle": 0.0, "density": 0.5},
}
LEVELS = {"thickness": (0.2, 0.8), "length": (0.2, 0.8), "archHeight": (0.2, 0.8),
          "angle": (-8.0, 8.0), "density": (0.2, 0.8)}


def conditions() -> list[tuple[str, dict]]:
    out = [("base", {})]
    for k, (lo, hi) in LEVELS.items():
        out += [(f"{k}_low", {k: lo}), (f"{k}_high", {k: hi})]
    return out


def _git(platform: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=platform, capture_output=True, text=True,
                          check=False).stdout.strip()


def platform_info(platform: Path) -> dict:
    prompt = platform / "treatments" / "eyebrow" / "prompt.ts"
    return {
        "commit": _git(platform, "rev-parse", "--short", "HEAD"),
        "dirty": bool(_git(platform, "status", "--porcelain")),
        "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest()[:16],
    }


def wait_step(page: Page, steps: list[str], timeout: int = 60_000) -> None:
    page.wait_for_function(
        """(st) => { const s = window.__browSim.getState();
                     return st.includes(s.step) || s.render?.status === "error"; }""",
        arg=steps, timeout=timeout)


SET_DESIGN = """([base, patch]) => {
  const s = window.__browSim.getState();
  const d = structuredClone(s.design);
  Object.assign(d, {technique: base.technique, pigment: base.pigment,
                    existingHair: base.existingHair, symmetric: base.symmetric, seed: base.seed});
  for (const side of ["left", "right"]) d.params[side] = {...d.params[side], ...base.params, ...patch};
  s.loadDesign(d);
  return window.__browSim.getState().design;
}"""

COLLECT = """async () => {
  const w = window, s = w.__browSim.getState(), E = w.__browEval;
  const g = s.analysis.geometry, unit = g.eyeWidth;
  const cand = s.candidates.find((c) => c.id === s.activeCandidateId);
  const poly = (side) => E.buildBrow(s.anchors[side], unit, s.design.params[side]).polygon;
  const toPng = async (src, w_, h_) => {
    const c = document.createElement("canvas"); c.width = w_; c.height = h_;
    c.getContext("2d").drawImage(src, 0, 0); return c.toDataURL("image/png");
  };
  const img = new Image(); img.src = cand.url; await img.decode();
  return {
    id: cand.id, quality: cand.quality, latencyMs: cand.latencyMs, design: cand.design,
    roiRect: cand.roiRect, eyeWidth: unit,
    polygons: {left: poly("left"), right: poly("right")},
    existing: {left: E.browPolygon(g.left), right: E.browPolygon(g.right)},
    imageSize: {width: img.naturalWidth, height: img.naturalHeight},
    after: await toPng(img, img.naturalWidth, img.naturalHeight),
    before: await toPng(s.photo.canvas, s.photo.canvas.width, s.photo.canvas.height),
  };
}"""


def save_png(path: Path, data_url: str) -> None:
    path.write_bytes(base64.b64decode(data_url.split(",", 1)[1]))


def render_face(page: Page, base_url: str, face: str, out: Path, rows: list, retries: int,
                only: set[str] | None = None) -> None:
    page.goto(base_url, wait_until="networkidle")
    page.get_by_test_id("consent").check()
    page.get_by_test_id("start").click()
    page.get_by_test_id("file-input").set_input_files(str(SYNTHETIC_DIR / f"{face}.png"))
    wait_step(page, ["analysis"])
    rejected = page.evaluate("""() => { const s = window.__browSim.getState();
        return !!s.rejection || !!s.analysis?.quality?.some((q) => q.status === "fail"); }""")
    if rejected:
        rows.append({"face": face, "ok": False, "reason": "analysis_rejected"})
        return
    page.get_by_test_id("to-studio").click()

    first = True
    for cond, patch in conditions():
        if only and cond not in only:
            continue
        for attempt in range(1, retries + 2):
            if not first:  # "새 디자인" 버튼과 같은 동작 (후보를 지우면 버튼이 사라지므로 직접 호출)
                page.evaluate("() => window.__browSim.getState().go('studio')")
                wait_step(page, ["studio"])
            first = False
            design = page.evaluate(SET_DESIGN, [BASE_DESIGN, patch])
            page.get_by_test_id("to-render").click()
            wait_step(page, ["result"], timeout=300_000)
            st = page.evaluate("() => window.__browSim.getState().render")
            if st.get("status") == "error":
                rows.append({"face": face, "condition": cond, "attempt": attempt, "ok": False,
                             "reason": st.get("message", "")[:200]})
                page.get_by_test_id("render-cancel").click(timeout=5_000)
                continue
            m = page.evaluate(COLLECT)
            save_png(out / f"{face}_{cond}.png", m.pop("after"))
            before = m.pop("before")
            if not (out / f"{face}_before.png").exists():
                save_png(out / f"{face}_before.png", before)
            rows.append({"face": face, "condition": cond, "attempt": attempt, "ok": True,
                         "patch": patch, "requested_design": design, **m})
            page.evaluate("(id) => window.__browSim.getState().removeCandidate(id)", m["id"])
            q = m["quality"]
            print(f"{face} {cond} {m['latencyMs'] / 1000:.1f}s warn={q.get('warn')} "
                  f"pres={q.get('preservationPct')}% editΔE={q.get('editDeltaE')}", flush=True)
            break


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:3101")
    ap.add_argument("--platform-dir", type=Path, required=True)
    ap.add_argument("--faces", nargs="*", default=FACES)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None, help="실행할 조건 이름 (시험용)")
    args = ap.parse_args()
    only = set(args.only) if args.only else None

    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = DATA_DIR / "renders" / f"03_4_{batch_id}"
    out.mkdir(parents=True)
    manifest = {
        "batch_id": batch_id, "experiment": "03-4 parameter sweep (OFAT)",
        "platform": platform_info(args.platform_dir),
        "image_model": load_settings().image_model,
        "base_design": BASE_DESIGN, "levels": LEVELS, "faces": args.faces,
        "started": datetime.now().isoformat(timespec="seconds"), "rows": [],
    }
    t0 = time.time()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for face in args.faces:
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            try:
                render_face(page, args.base, face, out, manifest["rows"], args.retries, only)
            except Exception as e:  # noqa: BLE001 — 한 얼굴 실패가 배치 전체를 멈추지 않게
                manifest["rows"].append({"face": face, "ok": False, "reason": str(e)[:300]})
                print(face, "ERROR", str(e)[:200], flush=True)
            finally:
                page.close()
                (out / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        browser.close()
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    manifest["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "manifest.json").write_text(json.dumps(copy.deepcopy(manifest), ensure_ascii=False,
                                                  indent=1), encoding="utf-8")
    ok = sum(r.get("ok", False) for r in manifest["rows"])
    print(f"완료: 성공 {ok} / 시도 {len(manifest['rows'])}, {manifest['minutes']}분 → {out}")


if __name__ == "__main__":
    main()
