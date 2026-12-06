"""09-1·09-2 입술·헤어 후보 렌더 배치 (기존 시술 시뮬레이션 플랫폼 호출).

플랫폼 개발 서버를 띄운 뒤 실행한다. 플랫폼 코드는 수정하지 않고, 개발용 상태 훅(window.__browSim)과
분야 렌더 훅(window.__beautyDev.lip / .hair)만 사용한다.

    uv run python experiments/ch09_transfer/09_render_batch.py --domain lip --base http://localhost:3101 \
        --platform-dir <플랫폼 저장소 경로> [--faces F01 M01] [--resume data/renders/09_lip_...]

후보: domains.lip_plan / hair_plan (seed 0). 원본은 렌더하지 않고 플랫폼 입력 해상도로 저장한다.
주의: 계획의 난수는 --faces 목록 안의 순번으로 정해진다. --faces로 일부를 먼저 돌리고 --resume으로 넓히면
먼저 돌린 얼굴은 그 일부 목록 기준 계획을 따른다. 실제 렌더 사양은 manifest의 spec이 기준이다(domain_eval.batch_specs).
이 책의 헤어 배치는 --faces F01 M01로 시작해 --resume으로 넓혔다(experiments/ch09_transfer/README.md).

사전 규칙 (실행 전에 고정, manifest.json의 rules에 기록)
- Gate: 플랫폼 분야 플러그인의 Quality Gate 판정(gate.pass)을 그대로 쓴다
  (입술: 원본 보존 100%, 비시술 SSIM ≥ 0.97, 시술 ΔE ≥ 1.5 / 헤어: 비시술 SSIM ≥ 0.97, ΔE ≥ 1, 얼굴 보호 SSIM ≥ 0.90)
- 채택: Gate를 처음 통과한 시도. 통과한 렌더끼리 외관으로 고르지 않는다
- 시도 수: ai-edit(헤어 스타일) 최대 3회, local(입술·헤어 컬러)은 결정적 계산이므로 1회
- 렌더 중 예외(모발 미검출 등)는 2회까지 다시 시도한 뒤 제외한다. 다른 디자인으로 대체하지 않는다
- 플랫폼이 얼굴 분석 단계에서 사진을 거절하면 그 얼굴 전체를 제외한다
- 렌더 순서는 얼굴 안에서 무작위(seed 0), 작업자 2개(플랫폼 동시 렌더 상한 2)
- 전체 이미지는 플랫폼과 같은 방식(브라우저 캔버스에 원본 → ROI 결과를 roiRect에 그림)으로 페이지 안에서 합성한다

산출물: data/renders/09_<domain>_<batch_id>/
- <candidate_id>.png, <candidate_id>_fail<n>.png, <face>_before.png, manifest.json
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from playwright.sync_api import Page, sync_playwright

from aesthetic_intel import domains as dm
from aesthetic_intel.config import DATA_DIR, SYNTHETIC_DIR
from aesthetic_intel.synthetic import load_faces

WORKERS = 2
EXC_RETRIES = 2
REPEAT = {"lip": "L1", "hair": "HS1"}
RULES = {
    "gate": "platform plugin gate.pass (lip: preservation 100, outsideSsim >= 0.97, editDeltaE >= 1.5; "
            "hair: outsideSsim >= 0.97, editDeltaE >= 1, protectSsim >= 0.90)",
    "accept": "first attempt passing the gate (no visual selection)",
    "max_attempts": {"ai-edit": 3, "local": 1}, "exceptions": f"{EXC_RETRIES} retries, then excluded (not replaced)",
    "analysis_rejected": "whole face excluded", "order": "shuffled within face, seed 0",
    "repeat": REPEAT, "workers": WORKERS, "compose": "in-page canvas: photo + ROI result drawn at roiRect (platform composeFull)",
}

RENDER = """async ([domain, spec]) => {
  const r = await window.__beautyDev[domain].render(spec);
  const photo = window.__browSim.getState().photo.canvas;
  const img = new Image(); img.src = "data:image/png;base64," + r.image; await img.decode();
  const c = document.createElement("canvas"); c.width = photo.width; c.height = photo.height;
  const ctx = c.getContext("2d"); ctx.drawImage(photo, 0, 0);
  ctx.drawImage(img, r.roiRect.x, r.roiRect.y, r.roiRect.width, r.roiRect.height);
  return {roiRect: r.roiRect, quality: r.quality, gate: r.gate, mode: r.mode, engine: r.engine, model: r.model,
          clientMs: r.clientMs, roiSize: [img.naturalWidth, img.naturalHeight], mask: r.mask,
          full: c.toDataURL("image/png")};
}"""
BEFORE = """() => { const c = window.__browSim.getState().photo.canvas; return c.toDataURL("image/png"); }"""


def save_data_url(path: Path, url: str) -> None:
    path.write_bytes(base64.b64decode(url.split(",", 1)[1]))


def plan(domain: str, faces: list[str]) -> dict[str, list[dict]]:
    g = {f.face_id: f.gender for f in load_faces()}
    p = dm.lip_plan(faces) if domain == "lip" else dm.hair_plan(faces, g)
    p = p[p.kind != "before"]
    rng = np.random.default_rng(0)
    out = {}
    for f in faces:
        rows = p[p.face_id == f].to_dict("records")
        rep = next(r for r in rows if r["slot"] == REPEAT[domain])
        rows.append({**rep, "slot": f"{REPEAT[domain]}r", "candidate_id": f"{f}_{REPEAT[domain]}r"})
        out[f] = [rows[i] for i in rng.permutation(len(rows))]
    return out


def open_face(page: Page, base: str, face: str) -> bool:
    page.goto(base, wait_until="networkidle")
    page.get_by_test_id("consent").check()
    page.get_by_test_id("start").click()
    page.get_by_test_id("file-input").set_input_files(str(SYNTHETIC_DIR / f"{face}.png"))
    page.wait_for_function("() => ['analysis', 'studio'].includes(window.__browSim.getState().step) || "
                           "!!window.__browSim.getState().rejection", timeout=90_000)
    return not page.evaluate("""() => { const s = window.__browSim.getState();
        return !!s.rejection || !!s.analysis?.quality?.some((q) => q.status === "fail"); }""")


class Batch:
    def __init__(self, out: Path, manifest: dict):
        self.out, self.manifest, self.lock = out, manifest, threading.Lock()

    def add(self, row: dict) -> None:
        with self.lock:
            self.manifest["rows"].append(row)
            (self.out / "manifest.json").write_text(json.dumps(self.manifest, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")

    def tries(self, cid: str) -> tuple[int, int, bool]:
        """(Gate 판정까지 간 시도, 예외, 채택 여부)."""
        with self.lock:
            rs = [r for r in self.manifest["rows"] if r.get("candidate_id") == cid]
            return (sum(bool(r.get("ok")) for r in rs), sum(not r.get("ok") for r in rs),
                    any(r.get("accepted") for r in rs))


def render_face(page: Page, base: str, domain: str, face: str, todo: list[dict], b: Batch) -> None:
    if not open_face(page, base, face):
        b.add({"face": face, "ok": False, "reason": "analysis_rejected"})
        print(face, "analysis_rejected", flush=True)
        return
    if not (b.out / f"{face}_before.png").exists():
        save_data_url(b.out / f"{face}_before.png", page.evaluate(BEFORE))
    for row in todo:
        cid = row["candidate_id"]
        dom, spec = dm.platform_spec(row)
        while True:
            n_ok, n_exc, acc = b.tries(cid)
            limit = 3 if row["kind"] == "hair_style" else 1
            if acc or n_ok >= limit or n_exc > EXC_RETRIES:
                break
            t0 = time.time()
            try:
                m = page.evaluate(RENDER, [dom, spec])
            except Exception as e:  # noqa: BLE001 — 기록하고 페이지를 다시 연다
                b.add({"face": face, "candidate_id": cid, "slot": row["slot"], "ok": False, "accepted": False,
                       "reason": "exception:" + str(e)[:300], "spec": spec})
                print(cid, "EXC", str(e)[:120], flush=True)
                time.sleep(5 * (n_exc + 1))
                if not open_face(page, base, face):
                    return
                continue
            attempt = n_ok + 1
            ok = bool(m["gate"]["pass"])
            name = f"{cid}.png" if ok else f"{cid}_fail{attempt}.png"
            save_data_url(b.out / name, m.pop("full"))
            (b.out / "masks").mkdir(exist_ok=True)
            (b.out / "masks" / f"{cid}_{attempt}.png").write_bytes(base64.b64decode(m.pop("mask")))
            b.add({"face": face, "candidate_id": cid, "slot": row["slot"], "kind": row["kind"], "ok": True,
                   "accepted": ok, "attempt": attempt, "file": name, "spec": spec, "wall_s": round(time.time() - t0, 2),
                   **m})
            print(cid, "pass" if ok else "GATE FAIL", m["quality"].get("outsideSsim"), m["quality"].get("editDeltaE"),
                  f"{m['clientMs']} ms", flush=True)


def worker(base: str, domain: str, faces: list[str], jobs: dict, b: Batch) -> None:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        for f in faces:
            render_face(page, base, domain, f, jobs[f], b)
        browser.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["lip", "hair"], required=True)
    ap.add_argument("--base", default="http://localhost:3101")
    ap.add_argument("--platform-dir", type=Path, required=True)
    ap.add_argument("--faces", nargs="*")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--skip-kind", nargs="*", default=[], help="이 종류는 렌더하지 않는다 (규칙 변경, manifest에 기록)")
    ap.add_argument("--note", default="", help="--skip-kind 사유 (manifest deviations에 기록)")
    a = ap.parse_args()
    faces = a.faces or [f.face_id for f in load_faces()]
    if a.resume:
        out = a.resume
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        manifest["faces"] = list(dict.fromkeys(manifest["faces"] + faces))
    else:
        bid = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = DATA_DIR / "renders" / f"09_{a.domain}{a.out_tag}_{bid}"
        out.mkdir(parents=True)
        commit = subprocess.check_output(["git", "-C", str(a.platform_dir), "rev-parse", "--short=7", "HEAD"],
                                         text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(a.platform_dir), "status", "--porcelain"], text=True).strip())
        manifest = {"batch": out.name, "domain": a.domain, "started": datetime.now().isoformat(timespec="seconds"),
                    "platform_commit": commit, "platform_dirty": dirty, "library": dm.LIBRARY_VERSION,
                    "faces": faces, "rules": RULES, "rows": []}
    if a.skip_kind:
        manifest.setdefault("deviations", []).append(
            {"at": datetime.now().isoformat(timespec="seconds"), "skip_kind": a.skip_kind, "note": a.note})
    b = Batch(out, manifest)
    jobs = {f: [r for r in rows if r["kind"] not in a.skip_kind] for f, rows in plan(a.domain, faces).items()}
    t0 = time.time()
    groups = [faces[i::WORKERS] for i in range(WORKERS)]
    ths = [threading.Thread(target=worker, args=(a.base, a.domain, g, jobs, b)) for g in groups if g]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    manifest["minutes"] = round((time.time() - t0) / 60, 1) + manifest.get("minutes", 0)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [r for r in manifest["rows"] if r.get("candidate_id")]
    acc = {r["candidate_id"] for r in rows if r.get("accepted")}
    print(out.name, f"accepted {len(acc)} / {sum(len(v) for v in jobs.values())}", f"{manifest['minutes']} min")


if __name__ == "__main__":
    main()
