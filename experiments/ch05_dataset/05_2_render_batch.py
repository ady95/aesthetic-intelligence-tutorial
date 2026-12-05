"""05-2 PAFD 후보 이미지 렌더 배치 (기존 시술 시뮬레이션 플랫폼 호출).

플랫폼 개발 서버를 띄운 뒤 실행한다. 플랫폼 코드는 수정하지 않고, 03-4와 같은 화면 조작과
테스트용 상태 훅(window.__browSim, window.__browEval)만 사용한다.

    uv run python experiments/ch05_dataset/05_2_render_batch.py --base http://localhost:3101 \
        --platform-dir <플랫폼 저장소 경로> [--faces F01 F02] [--resume data/renders/05_2_...]

후보: 05-1 계획(pafd.candidate_plan, seed 0)의 얼굴 30명 × 디자인 11종(A1~A6, S1~S5) = 330장
     + 렌더 잡음 측정용 A1 재렌더(A1r) 30장. 원본(before)은 렌더하지 않고 플랫폼 입력 해상도로 저장한다.

사전 규칙 (실행 전에 고정, manifest.json의 rules에 기록)
- Gate: 플랫폼 눈썹 플러그인 qualityGate()와 같은 기준. 원본 보존 100%, 비시술 영역 SSIM ≥ 0.97,
  시술 영역 ΔE ≥ 3. 플랫폼 경고(주변 ΔE > 8, 편집 영역 < 0.5%)는 통과로 두고 표시만 한다
- 후보당 최대 3회 시도. Gate를 처음 통과한 시도를 채택한다. 통과한 렌더끼리 외관으로 고르지 않는다
- 3회 모두 실패하면 제외하고 다른 디자인으로 대체하지 않는다
- 얼굴 분석 단계에서 플랫폼이 사진을 거절하면 그 얼굴 전체를 제외한다
- 렌더 순서는 얼굴 안에서 무작위(seed 0). 시간에 따른 생성 모델 변화가 디자인과 겹치지 않게 한다
- 플랫폼 동시 렌더 상한(2)에 맞춰 작업자 2개로 얼굴을 나눠 처리한다

산출물: data/renders/05_2_<batch_id>/
- <candidate_id>.png        채택된 렌더 (원본 크기, 플랫폼 재합성 후)
- <candidate_id>_fail<n>.png Gate 실패 시도
- <face>_before.png          같은 해상도의 원본
- manifest.json              규칙·플랫폼 커밋·이미지 모델·시도별 품질 지표·지연시간
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from playwright.sync_api import Page, sync_playwright

from aesthetic_intel import pafd
from aesthetic_intel.config import DATA_DIR, SYNTHETIC_DIR, load_settings
from aesthetic_intel.synthetic import load_faces

_spec = importlib.util.spec_from_file_location(
    "render34", Path(__file__).parents[1] / "ch03_features" / "03_4_render_batch.py")
r34 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r34)

GATE = {"preservation_min": 100, "outside_ssim_min": 0.97, "edit_delta_e_min": 3.0}
MAX_ATTEMPTS = 3  # Gate 판정까지 간 렌더 시도 수
INFRA_RETRIES = 3  # API·네트워크 오류는 Gate 시도에 넣지 않고 따로 센다 (후보당, 실행당)
INFRA_ABORT = 6  # 작업자 하나에서 인프라 오류가 연속 이만큼 나면 그 작업자를 멈춘다 (재개 가능)
WORKERS = 2
REPEAT_SLOT = "A1"  # 같은 디자인을 한 번 더 렌더해 렌더 잡음을 잰다
RULES = {
    "gate": GATE, "gate_source": "platform eyebrow plugin qualityGate() + evaluateGate()",
    "warnings": "ring ΔE > 8 or edited area < 0.5% → kept, flagged",
    "max_attempts": MAX_ATTEMPTS, "accept": "first attempt passing the gate (no visual selection)",
    "exhausted": "excluded, not replaced", "analysis_rejected": "whole face excluded",
    "infra_errors": f"API/network errors do not count as attempts; {INFRA_RETRIES} retries per candidate "
                    f"with backoff, candidate left pending (resumable), worker stops after {INFRA_ABORT} in a row",
    "order": "shuffled within face, seed 0", "repeat": f"{REPEAT_SLOT} rendered twice ({REPEAT_SLOT}r)",
    "workers": WORKERS,
}


def gate(q: dict) -> tuple[bool, list[str]]:
    fails = []
    if q.get("preservationPct", 0) < GATE["preservation_min"]:
        fails.append("preservation")
    if q.get("outsideSsim", 0) < GATE["outside_ssim_min"]:
        fails.append("outside_ssim")
    if q.get("editDeltaE", 0) < GATE["edit_delta_e_min"]:
        fails.append("edit_delta_e")
    return not fails, fails


def to_platform_design(row: dict) -> dict:
    """candidates.csv 한 행 → 03-4 SET_DESIGN이 받는 디자인 (좌우 같은 파라미터)."""
    return {
        "technique": row["technique"], "pigment": row["pigment"], "existingHair": row["existingHair"],
        "symmetric": True, "seed": int(row["seed"]),
        "params": {"shape": row["shape"], **{k: float(row[k]) for k in
                                             ("thickness", "length", "archHeight", "angle", "density")}},
    }


def jobs(face_ids: list[str]) -> dict[str, list[dict]]:
    plan = pafd.candidate_plan(face_ids, seed=0)
    plan = plan[plan.kind != "before"]
    rng = np.random.default_rng(0)
    out = {}
    for f in face_ids:
        rows = plan[plan.face_id == f].to_dict("records")
        rep = next(r for r in rows if r["slot"] == REPEAT_SLOT)
        rows.append({**rep, "slot": f"{REPEAT_SLOT}r", "candidate_id": f"{f}_{REPEAT_SLOT}r", "kind": "repeat"})
        out[f] = [rows[i] for i in rng.permutation(len(rows))]
    return out


def open_face(page: Page, base_url: str, face: str) -> bool:
    page.goto(base_url, wait_until="networkidle")
    page.get_by_test_id("consent").check()
    page.get_by_test_id("start").click()
    page.get_by_test_id("file-input").set_input_files(str(SYNTHETIC_DIR / f"{face}.png"))
    r34.wait_step(page, ["analysis"])
    rejected = page.evaluate("""() => { const s = window.__browSim.getState();
        return !!s.rejection || !!s.analysis?.quality?.some((q) => q.status === "fail"); }""")
    if rejected:
        return False
    page.get_by_test_id("to-studio").click()
    r34.wait_step(page, ["studio"])
    return True


class Batch:
    def __init__(self, out: Path, manifest: dict):
        self.out, self.manifest, self.lock = out, manifest, threading.Lock()

    def add(self, row: dict) -> None:
        with self.lock:
            self.manifest["rows"].append(row)
            self.save()

    def save(self) -> None:
        (self.out / "manifest.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    def done(self) -> set[str]:
        """이미 채택됐거나 Gate 시도를 다 쓴 후보 (재개용). 인프라 오류만 난 후보는 남는다."""
        with self.lock:
            tries: dict[str, int] = {}
            ok = set()
            for r in self.manifest["rows"]:
                cid = r.get("candidate_id")
                if cid is None or not r.get("ok"):
                    continue
                tries[cid] = tries.get(cid, 0) + 1
                if r.get("accepted"):
                    ok.add(cid)
            return ok | {c for c, n in tries.items() if n >= MAX_ATTEMPTS}

    def attempts(self, cid: str) -> int:
        """Gate 판정까지 간 시도 수."""
        with self.lock:
            return sum(r.get("candidate_id") == cid and bool(r.get("ok")) for r in self.manifest["rows"])


class InfraDown(RuntimeError):
    pass


def render_face(page: Page, base_url: str, face: str, todo: list[dict], b: Batch) -> None:
    if not open_face(page, base_url, face):
        b.add({"face": face, "ok": False, "reason": "analysis_rejected"})
        print(face, "analysis_rejected", flush=True)
        return
    fresh, streak = True, 0
    for row in todo:
        cid = row["candidate_id"]
        design = to_platform_design(row)
        infra = 0
        while (attempt := b.attempts(cid) + 1) <= MAX_ATTEMPTS:
            if infra > INFRA_RETRIES:
                print(cid, "pending (infra errors)", flush=True)
                break
            if streak >= INFRA_ABORT:
                raise InfraDown(f"{streak} infra errors in a row")
            if infra:
                time.sleep(30 * infra)
            try:
                if not fresh:  # "새 디자인" 버튼과 같은 동작
                    page.evaluate("() => window.__browSim.getState().go('studio')")
                    r34.wait_step(page, ["studio"])
                fresh = False
                applied = page.evaluate(r34.SET_DESIGN, [design, {}])
                page.get_by_test_id("to-render").click()
                r34.wait_step(page, ["result"], timeout=300_000)
                st = page.evaluate("() => window.__browSim.getState().render")
                if st.get("status") == "error":
                    b.add({"face": face, "candidate_id": cid, "ok": False, "accepted": False,
                           "reason": "render_error:" + st.get("message", "")[:200]})
                    print(cid, "render_error", flush=True)
                    infra, streak = infra + 1, streak + 1
                    continue
                m = page.evaluate(r34.COLLECT)
            except Exception as e:  # noqa: BLE001 — 페이지를 다시 열고 같은 후보를 이어서 시도
                b.add({"face": face, "candidate_id": cid, "ok": False, "accepted": False,
                       "reason": "exception:" + str(e)[:200]})
                print(cid, "EXC", str(e)[:120], flush=True)
                infra, streak = infra + 1, streak + 1
                if not open_face(page, base_url, face):
                    return
                fresh = True
                continue
            streak = 0
            passed, fails = gate(m["quality"])
            after, before = m.pop("after"), m.pop("before")
            if not (b.out / f"{face}_before.png").exists():
                r34.save_png(b.out / f"{face}_before.png", before)
            r34.save_png(b.out / (f"{cid}.png" if passed else f"{cid}_fail{attempt}.png"), after)
            b.add({"face": face, "candidate_id": cid, "slot": row["slot"], "kind": row["kind"],
                   "attempt": attempt, "ok": True, "accepted": passed, "gate_fails": fails,
                   "requested_design": design, "applied_design": applied, **m})
            page.evaluate("(id) => window.__browSim.getState().removeCandidate(id)", m["id"])
            q = m["quality"]
            print(f"{cid:8s} t{attempt} {m['latencyMs'] / 1000:5.1f}s gate={'pass' if passed else 'FAIL'}"
                  f"{fails or ''} warn={q.get('warn')} ssim={q.get('outsideSsim')} ΔE={q.get('editDeltaE')}",
                  flush=True)
            if passed:
                break


def worker(base_url: str, faces: list[str], plan: dict[str, list[dict]], b: Batch) -> None:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for face in faces:
            done = b.done()
            todo = [r for r in plan[face] if r["candidate_id"] not in done]
            if not todo:
                continue
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            try:
                render_face(page, base_url, face, todo, b)
            except InfraDown as e:
                b.add({"face": face, "ok": False, "reason": "infra_down:" + str(e)})
                print(face, "INFRA DOWN — 작업자 중단 (--resume으로 재개)", flush=True)
                break
            except Exception as e:  # noqa: BLE001 — 한 얼굴 실패가 배치 전체를 멈추지 않게
                b.add({"face": face, "ok": False, "reason": "face_exception:" + str(e)[:300]})
                print(face, "ERROR", str(e)[:200], flush=True)
            finally:
                page.close()
        browser.close()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:3101")
    ap.add_argument("--platform-dir", type=Path, required=True)
    ap.add_argument("--faces", nargs="*", default=None, help="일부 얼굴만 (시험용)")
    ap.add_argument("--slots", nargs="*", default=None, help="일부 슬롯만 (시험용)")
    ap.add_argument("--resume", type=Path, default=None, help="중단된 배치 폴더")
    args = ap.parse_args()

    all_faces = [f.face_id for f in load_faces()]
    faces = args.faces or all_faces
    plan = jobs(all_faces)  # 무작위 순서는 전체 계획 기준으로 고정
    if args.slots:
        plan = {f: [r for r in rows if r["slot"] in args.slots] for f, rows in plan.items()}

    if args.resume:
        out = args.resume
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        manifest.setdefault("resumed", []).append(datetime.now().isoformat(timespec="seconds"))
    else:
        batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = DATA_DIR / "renders" / f"05_2_{batch_id}"
        out.mkdir(parents=True)
        manifest = {
            "batch_id": batch_id, "experiment": "05-2 PAFD candidate renders",
            "schema_version": pafd.SCHEMA_VERSION, "plan_seed": 0,
            "platform": r34.platform_info(args.platform_dir),
            "image_model": load_settings().image_model, "rules": RULES,
            "faces": faces, "slots": args.slots,
            "started": datetime.now().isoformat(timespec="seconds"), "rows": [],
        }
    b = Batch(out, manifest)
    b.save()
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(args.base, faces[i::WORKERS], plan, b))
               for i in range(WORKERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with b.lock:
        manifest["finished"] = datetime.now().isoformat(timespec="seconds")
        manifest["minutes"] = round(manifest.get("minutes", 0) + (time.time() - t0) / 60, 1)
        b.save()
    rows = [r for r in manifest["rows"] if "candidate_id" in r]
    acc = sum(r.get("accepted", False) for r in rows)
    print(f"완료: 채택 {acc} / 시도 {len(rows)}, {manifest['minutes']}분 → {out}")


if __name__ == "__main__":
    main()
