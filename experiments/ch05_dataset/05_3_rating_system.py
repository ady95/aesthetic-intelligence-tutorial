"""05-3 전문가 블라인드 평가 시스템 검증: 답을 아는 모의 평가자(봇)가 실제 화면을 끝까지 조작한다.

    uv sync --extra app --extra render --extra features
    uv run python experiments/ch05_dataset/05_3_rating_system.py [--batch data/renders/05_2_...]

사람 평가를 받기 전에, 평가 시스템이 데이터를 바꾸거나 흘리지 않는지 확인한다.
- 연구: 05-1 계획의 전문가 5명 × 얼굴 30명(360장) + 재평가 3블록, 05-2 렌더 이미지
- 봇: 헤드리스 Chrome으로 평가 화면을 연다. 이미지를 받아 해시로 어떤 후보인지 알아낸 뒤(화면에는
  후보 정보가 없으므로 실험 하네스만 아는 대응표를 쓴다) 미리 정한 잠재 모형으로 답을 만들고 버튼을 누른다.
  봇이 누른 값·본 위치·기다린 시간을 따로 기록해 DB 내보내기와 대조한다
- E02는 세 번째 블록 중간에 창을 닫고 다시 들어온다 (중단·재개)
- E03은 블록의 첫 이미지에 +0.6점(잠재 척도)을 더 준다 (심어 둔 위치 편향)

가설 (실행 전에 고정)
- H3-1 기록 무결성: 봇 입력과 저장값 불일치 0, 누락 0, 중복 0 (중단·재개 포함), 내보내기가 PAFD 검사 통과
- H3-2 블라인드: 화면·API 응답에 후보 ID·슬롯·디자인 이름·파일명 노출 0건.
  평가 이미지 360장이 같은 크기·같은 JPEG 양자화 표이고 메타데이터가 없다
- H3-3 제시 순서: 저장된 제시 위치 = 봇이 본 위치 (100%). 슬롯 × 위치 독립(χ² p ≥ 0.05).
  재평가 블록은 모두 본 평가와 순서가 다르고 같은 이미지 바이트를 쓴다
- H3-4 위치 편향 검출: E03의 첫 위치 효과 95% CI가 0을 제외하고, 나머지 4명은 0을 포함한다
- H3-5 응답 시간: 저장된 응답 시간이 봇이 기다린 시간 이상이고, 초과분 중앙값 < 100 ms
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from playwright.sync_api import Page, sync_playwright
from scipy.stats import chi2_contingency

from aesthetic_intel import pafd
from aesthetic_intel.config import DATA_DIR
from aesthetic_intel.rating.app import create_app
from aesthetic_intel.rating.store import RUBRIC_VERSION, SD_SLOTS, Store, rubric_sha256
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

N_EXPERT, EXPERT_RETEST = 5, 3  # 05-1과 같다
PORT = 8766
RESUME_RATER, RESUME_BLOCK, RESUME_AFTER = "E02", 3, 5
BIAS_RATER, BIAS = "E03", 0.6
# 봇 잠재 모형 (어울림 1~7): 4 + 얼굴 + 디자인 + 얼굴×디자인 + 평가자 경향 + 잡음, 반올림 후 1~7로 자른다
SD_FACE, SD_DESIGN, SD_INTER, SD_RATER, SD_NOISE = 0.5, 0.7, 0.4, 0.3, 0.6
DELAY_MS = (80, 300)  # 봇이 이미지를 본 뒤 기다리는 시간
LEAK_WORDS = [*pafd.SHAPES, *pafd.TECHNIQUES, *pafd.PIGMENTS, ".png", "before", "candidate", "slot"]


def build(batch: Path, out: Path) -> tuple[Store, pd.DataFrame, pd.DataFrame]:
    faces = [f.face_id for f in load_faces()]
    plan = pafd.candidate_plan(faces, seed=0)
    images = {r.candidate_id: batch / (f"{r.face_id}_before.png" if r.slot == "before" else f"{r.candidate_id}.png")
              for r in plan.itertuples()}
    experts = [f"E{i + 1:02d}" for i in range(N_EXPERT)]
    raters = pd.DataFrame({"rater_id": experts, "role": "expert"})
    assign = pafd.add_retest(pafd.full_assignment(experts, faces), EXPERT_RETEST, seed=1)  # 05-1과 같은 배정
    store = Store.create(out / "study.sqlite", plan[["candidate_id", "face_id", "slot", "kind"]], images, raters,
                         assign, seed=SEED, retest_gap_days=0, study="05-3 simulated experts")
    return store, plan, assign


class Truth:
    """봇 잠재 모형. 후보의 참값은 모든 봇이 공유하고, 평가자 경향과 잡음은 봇마다 다르다."""

    def __init__(self, plan: pd.DataFrame, seed: int = SEED):
        rng = np.random.default_rng(seed)
        faces, slots = sorted(plan.face_id.unique()), sorted(plan.slot.unique())
        f = dict(zip(faces, rng.normal(0, SD_FACE, len(faces)), strict=True))
        d = dict(zip(slots, rng.normal(0, SD_DESIGN, len(slots)), strict=True))
        self.mu = {r.candidate_id: f[r.face_id] + d[r.slot] + rng.normal(0, SD_INTER) for r in plan.itertuples()}
        self.slot = dict(zip(plan.candidate_id, plan.slot, strict=True))

    def answers(self, cid: str, rater_bias: float, extra: float, rng: np.random.Generator) -> dict[str, int]:
        clip = lambda v, lo, hi: int(min(hi, max(lo, round(v))))
        a = {"fit": clip(4 + self.mu[cid] + rater_bias + extra + rng.normal(0, SD_NOISE), 1, 7),
             "image_quality": clip(4 + rng.normal(0, 0.7), 1, 5),
             "feasibility": clip(3 + rng.normal(0, 0.8), 1, 5)}
        if self.slot[cid] in SD_SLOTS:
            a.update({k: clip(4 + rng.normal(0, 1), 1, 7) for k in pafd.SD_SCALES})
        return a


HASH_JS = """async (src) => {
  const b = await (await fetch(src)).arrayBuffer();
  const h = await crypto.subtle.digest("SHA-256", b);
  return [...new Uint8Array(h)].map((x) => x.toString(16).padStart(2, "0")).join("");
}"""
WAIT_IMG = """() => { const i = document.querySelector('[data-testid=image]');
  return i && i.complete && i.naturalWidth > 0; }"""
WAIT_NEXT = """(old) => { const p = document.querySelector('[data-testid=progress]');
  const i = document.querySelector('[data-testid=image]');
  return p.dataset.type && (p.dataset.type !== 'rate' || (i && !i.src.endsWith(old))); }"""
WAIT_BLOCK = """(old) => { const p = document.querySelector('[data-testid=progress]');
  return p.dataset.type && (p.dataset.type !== 'choose' || p.textContent !== old); }"""


class Bot:
    def __init__(self, rid: str, key: str, base: str, truth: Truth, sha2cid: dict[str, str], n_s1: int,
                 seed: int, log: list, texts: list, lock: threading.Lock):
        self.rid, self.key, self.base, self.truth, self.sha2cid, self.n_s1 = rid, key, base, truth, sha2cid, n_s1
        self.rng = np.random.default_rng(seed)
        self.bias = float(self.rng.normal(0, SD_RATER))
        self.log, self.texts, self.lock = log, texts, lock
        self.tok2cid: dict[str, str] = {}
        self.pos = 0
        self.block = 0

    def open(self, browser) -> Page:
        page = browser.new_page(viewport={"width": 1440, "height": 960})

        def grab(resp):  # 이미지가 아닌 모든 응답 본문을 모아 노출 검사에 쓴다
            if "/img/" not in resp.url:
                try:
                    body = resp.text()
                except Exception:  # noqa: BLE001
                    return
                with self.lock:
                    self.texts.append(body)

        page.on("response", grab)
        page.goto(f"{self.base}/?k={self.key}", wait_until="networkidle")
        page.get_by_test_id("start").click()
        page.wait_for_function("() => document.querySelector('[data-testid=progress]').dataset.type")
        return page

    def run(self, browser, shots: Path | None = None) -> None:
        page = self.open(browser)
        resumed = False
        while True:
            kind = page.get_by_test_id("progress").get_attribute("data-type")
            if kind in ("done", "wait"):
                break
            m = re.search(r"얼굴 (\d+) / (\d+)", page.get_by_test_id("progress").inner_text())
            block = int(m.group(1))
            if block != self.block:
                self.block, self.pos = block, 0
            session = 1 if block <= self.n_s1 else 2
            if kind == "rate":
                if (self.rid == RESUME_RATER and not resumed and block == RESUME_BLOCK
                        and self.pos == RESUME_AFTER):
                    page.close()  # 중단 → 새 창으로 다시 접속
                    page = self.open(browser)
                    resumed = True
                    continue
                page.wait_for_function(WAIT_IMG)
                src = page.get_by_test_id("image").get_attribute("src")
                token = src.rsplit("/", 1)[1]
                cid = self.sha2cid[page.evaluate(HASH_JS, src)]
                self.tok2cid[token] = cid
                self.pos += 1
                extra = BIAS if (self.rid == BIAS_RATER and self.pos == 1) else 0.0
                ans = self.truth.answers(cid, self.bias, extra, self.rng)
                delay = int(self.rng.integers(*DELAY_MS))
                time.sleep(delay / 1000)
                for k, v in ans.items():
                    page.get_by_test_id(f"opt-{k}-{v}").click()
                if shots and self.rid == "E01" and block == 1 and self.pos == 2:
                    page.screenshot(path=shots / "ui_rate.png")
                page.get_by_test_id("submit").click()
                page.wait_for_function(WAIT_NEXT, arg=token)
                self.log.append({"kind": "rate", "rater_id": self.rid, "session": session, "candidate_id": cid,
                                 "bot_pos": self.pos, "delay_ms": delay, "resumed_block": resumed and
                                 block == RESUME_BLOCK and self.rid == RESUME_RATER, **ans})
            else:  # choose
                thumbs = page.locator("[data-testid^=thumb-] img")
                toks = [thumbs.nth(i).get_attribute("src").rsplit("/", 1)[1] for i in range(thumbs.count())]
                score = {t: self.truth.mu[self.tok2cid[t]] + self.rng.normal(0, SD_NOISE) for t in toks}
                ranked = sorted(toks, key=score.get, reverse=True)
                best, worst = ranked[:3], ranked[-3:]
                for t in best + worst:
                    page.get_by_test_id(f"thumb-{toks.index(t) + 1}").click()
                if shots and self.rid == "E01" and block == 1:
                    page.screenshot(path=shots / "ui_choose.png")
                old = page.get_by_test_id("progress").inner_text()
                page.get_by_test_id("choose-submit").click()
                page.wait_for_function(WAIT_BLOCK, arg=old)
                self.log.append({"kind": "choose", "rater_id": self.rid, "session": session,
                                 "best": [self.tok2cid[t] for t in best], "worst": [self.tok2cid[t] for t in worst],
                                 "face_id": self.tok2cid[toks[0]].split("_")[0]})
        page.close()


def serve(store: Store, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(create_app(store), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return server


def run_bots(store: Store, plan: pd.DataFrame, assign: pd.DataFrame,
             shots: Path) -> tuple[pd.DataFrame, list, float]:
    truth = Truth(plan)
    cand = pd.read_sql_query("SELECT candidate_id, image_sha256 FROM candidates", store.con)
    sha2cid = dict(zip(cand.image_sha256, cand.candidate_id, strict=True))
    keys = store.access_keys()
    log, texts, lock = [], [], threading.Lock()
    server = serve(store, PORT)
    t0 = time.time()

    def work(rid: str, i: int) -> None:
        n_s1 = int(((assign.rater_id == rid) & (assign.session == 1)).sum())
        bot = Bot(rid, keys[rid], f"http://127.0.0.1:{PORT}", truth, sha2cid, n_s1, SEED + 100 + i, log, texts, lock)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            bot.run(browser, shots)
            browser.close()

    threads = [threading.Thread(target=work, args=(rid, i)) for i, rid in enumerate(keys)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    minutes = (time.time() - t0) / 60
    server.should_exit = True
    return pd.DataFrame(log), texts, minutes


# ---------------------------------------------------------------- 검사
def integrity(log: pd.DataFrame, out: dict[str, pd.DataFrame], assign: pd.DataFrame, plan: pd.DataFrame) -> dict:
    rl = log[log.kind == "rate"]
    st = out["ratings"]
    keys = ["rater_id", "session", "candidate_id"]
    m = rl.merge(st, on=keys, how="outer", suffixes=("_bot", ""), indicator=True)
    fields = ["fit", "image_quality", "feasibility", *pafd.SD_SCALES]
    mism = {f: int((m[f"{f}_bot"].fillna(-1) != m[f].fillna(-1)).sum()) for f in fields}
    per_rater = plan.groupby("face_id").size()
    expected = int(sum(per_rater[f] for f in assign.face_id))
    cl = log[log.kind == "choose"]
    ch = out["choices"].merge(cl, on=["rater_id", "session", "face_id"], how="outer", suffixes=("", "_bot"),
                              indicator=True)
    ch_mism = int(sum(sorted(json.loads(a)) != sorted(b) for a, b in zip(ch.best, ch.best_bot, strict=True)) +
                  sum(sorted(json.loads(a)) != sorted(b) for a, b in zip(ch.worst, ch.worst_bot, strict=True)))
    return {
        "expected_ratings": expected, "stored_ratings": len(st), "bot_ratings": len(rl),
        "only_bot": int((m._merge == "left_only").sum()), "only_stored": int((m._merge == "right_only").sum()),
        "duplicates": int(st.duplicated(keys).sum()), "value_mismatch": mism,
        "value_mismatch_total": int(sum(mism.values())),
        "pos_mismatch": int((m.bot_pos != m.shown_pos).sum()),
        "resumed_block_ratings": int(rl.resumed_block.sum()),
        "choices_expected": len(assign), "choices_stored": len(out["choices"]),
        "choice_mismatch": ch_mism, "choices_unmatched": int((ch._merge != "both").sum()),
        "validate": {t: pafd.validate(t, out[t]) for t in ("raters", "assignments", "ratings", "choices")},
    }


def blindness(texts: list[str], plan: pd.DataFrame, img_dir: Path) -> dict:
    blob = "\n".join(texts)
    hits = {"candidate_id": sum(blob.count(c) for c in plan.candidate_id),
            "face_id": sum(len(re.findall(rf"\b{f}\b", blob)) for f in plan.face_id.unique()),
            "slot": len(re.findall(r"\b(A[1-6]|S[1-5])\b", blob)),
            **{w: blob.count(w) for w in LEAK_WORDS}}
    from PIL import Image

    files = sorted(img_dir.glob("*.jpg"))
    imgs = [Image.open(f) for f in files]
    return {"responses": len(texts), "bytes": len(blob), "hits": hits, "hits_total": int(sum(hits.values())),
            "images": len(files), "sizes": sorted({im.size for im in imgs}),
            "quant_tables": len({json.dumps(im.quantization, sort_keys=True) for im in imgs}),
            "with_metadata": int(sum(bool({"exif", "icc_profile", "comment"} & set(im.info)) for im in imgs))}


def order_checks(out: dict[str, pd.DataFrame], store: Store) -> dict:
    r = out["ratings"]
    slot = r.candidate_id.str.split("_").str[1]
    s1 = r[r.session == 1]
    tab = pd.crosstab(slot[r.session == 1], s1.shown_pos)
    chi = chi2_contingency(tab)
    items = pd.read_sql_query("SELECT a.rater_id, a.face_id, a.session, i.pos, i.candidate_id, c.image_sha256 "
                              "FROM items i JOIN assignments a USING (assignment_id) JOIN candidates c "
                              "USING (candidate_id)", store.con)
    re_rows = []
    for (rid, f), g in items.groupby(["rater_id", "face_id"]):
        if g.session.nunique() < 2:
            continue
        o1 = g[g.session == 1].sort_values("pos").candidate_id.tolist()
        o2 = g[g.session == 2].sort_values("pos").candidate_id.tolist()
        img1, img2 = (set(zip(h.candidate_id, h.image_sha256, strict=True)) for _, h in g.groupby("session"))
        same_img = img1 == img2
        re_rows.append({"rater_id": rid, "face_id": f, "same_order": o1 == o2, "same_images": bool(same_img),
                        "same_first": o1[0] == o2[0]})
    re_df = pd.DataFrame(re_rows)
    return {"chi2": float(chi.statistic), "dof": int(chi.dof), "p": float(chi.pvalue), "n": int(tab.to_numpy().sum()),
            "cell_min": int(tab.to_numpy().min()), "cell_max": int(tab.to_numpy().max()),
            "retest_blocks": len(re_df), "retest_same_order": int(re_df.same_order.sum()),
            "retest_same_images": int(re_df.same_images.sum()), "retest_same_first": int(re_df.same_first.sum())}


def position_effect(out: dict[str, pd.DataFrame], n_boot: int = 2000) -> pd.DataFrame:
    """평가자별 첫 위치 효과: 어울림에서 같은 후보에 대한 다른 평가자 평균을 뺀 잔차의 (첫 위치 − 나머지)."""
    r = out["ratings"][out["ratings"].session == 1].copy()
    tot = r.groupby("candidate_id").fit.agg(["sum", "count"])
    r["resid"] = r.fit - (r.candidate_id.map(tot["sum"]) - r.fit) / (r.candidate_id.map(tot["count"]) - 1)
    rng = np.random.default_rng(SEED)
    rows = []
    for rid, g in r.groupby("rater_id"):
        blocks = [b for _, b in g.groupby("assignment_id")]

        def eff(bs):
            d = pd.concat(bs)
            return d[d.shown_pos == 1].resid.mean() - d[d.shown_pos > 1].resid.mean()

        boots = [eff([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]) for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"rater_id": rid, "planted": BIAS if rid == BIAS_RATER else 0.0, "effect": float(eff(blocks)),
                     "ci_low": float(lo), "ci_high": float(hi), "blocks": len(blocks)})
    return pd.DataFrame(rows)


def timing(log: pd.DataFrame, out: dict[str, pd.DataFrame]) -> dict:
    m = log[log.kind == "rate"].merge(out["ratings"], on=["rater_id", "session", "candidate_id"])
    m["slot_"] = m.candidate_id.str.split("_").str[1]
    over = m.rt_ms - m.delay_ms
    srv = m.rt_server_ms - m.rt_ms
    # 봇은 기다린 뒤 문항 수만큼 버튼을 누른다 (3문항 또는 의미 변별 포함 10문항). 초과분 = a + b × 클릭 수
    clicks = np.where(m.slot_.isin(SD_SLOTS), 3 + len(pafd.SD_SCALES), 3)
    b, a = np.polyfit(clicks, over, 1)
    by = pd.Series(over.to_numpy()).groupby(clicks)
    return {"n": len(m), "below_delay": int((over < 0).sum()), "overhead_median_ms": float(over.median()),
            "overhead_p95_ms": float(over.quantile(.95)), "server_minus_client_median_ms": float(srv.median()),
            "rt_missing": int(m.rt_ms.isna().sum()), "overhead_intercept_ms": float(a),
            "overhead_per_click_ms": float(b),
            "overhead_by_clicks": {int(k): {"n": int(g.size), "median": float(g.median()),
                                            "iqr": float(g.quantile(.75) - g.quantile(.25))} for k, g in by}}


def workload(store: Store) -> dict:
    """전문가 1명이 실제로 눌러야 하는 입력 수 (사람 응답 시간은 05-4 예비 평가에서 잰다)."""
    n_items = 3
    blocks = pd.read_sql_query("SELECT session, COUNT(*) n FROM assignments WHERE rater_id = 'E01' GROUP BY session",
                               store.con).set_index("session").n.to_dict()
    per_block = 12 * n_items + len(SD_SLOTS) * len(pafd.SD_SCALES) + 12 + 2 * 3 + 1
    return {"blocks": blocks, "inputs_per_block": per_block, "inputs_total": per_block * sum(blocks.values()),
            "ratings_per_expert": 12 * sum(blocks.values())}


HYP = {"H3-1": "봇 입력과 저장값 불일치·누락·중복 0 (중단·재개 포함), PAFD 검사 통과",
       "H3-2": "응답 노출 0건, 이미지 같은 크기·같은 양자화 표·메타데이터 없음",
       "H3-3": "제시 위치 100% 일치, 슬롯×위치 χ² p ≥ 0.05, 재평가는 다른 순서·같은 이미지",
       "H3-4": "심은 위치 편향만 95% CI가 0 제외",
       "H3-5": "응답 시간 ≥ 봇 대기, 초과분 중앙값 < 100 ms"}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path, default=None)
    args = ap.parse_args()
    batch = args.batch or max((DATA_DIR / "renders").glob("05_2_*"))
    run_dir = start_run("05_3_rating_system",
                        models={"render_batch": batch.name, "rubric_version": RUBRIC_VERSION,
                                "rubric_sha256": rubric_sha256()},
                        data={"experts": N_EXPERT, "retest_blocks": EXPERT_RETEST},
                        params={"latent": {"face": SD_FACE, "design": SD_DESIGN, "inter": SD_INTER,
                                           "rater": SD_RATER, "noise": SD_NOISE},
                                "bias": {BIAS_RATER: BIAS}, "resume": [RESUME_RATER, RESUME_BLOCK, RESUME_AFTER],
                                "delay_ms": DELAY_MS, "hypotheses": HYP, "seed": SEED})
    study = DATA_DIR / "rating" / run_dir.name  # 평가 DB는 data/ (git 미추적)
    if study.exists():
        shutil.rmtree(study)
    store, plan, assign = build(batch, study)
    log, texts, minutes = run_bots(store, plan, assign, run_dir)
    out = store.export()
    log.to_json(run_dir / "bot_log.jsonl", orient="records", lines=True, force_ascii=False)
    for t, df in out.items():
        df.to_csv(run_dir / f"{t}.csv", index=False, encoding="utf-8-sig")

    integ = integrity(log, out, assign, plan)
    blind = blindness(texts, plan, store.img_dir)
    order = order_checks(out, store)
    pos = position_effect(out)
    pos.to_csv(run_dir / "position_effect.csv", index=False, encoding="utf-8-sig")
    tim = timing(log, out)
    work = workload(store)
    others = pos[pos.rater_id != BIAS_RATER]
    planted = pos[pos.rater_id == BIAS_RATER].iloc[0]
    verdict = {
        "H3-1": integ["only_bot"] == integ["only_stored"] == integ["duplicates"] == integ["value_mismatch_total"] == 0
        and integ["stored_ratings"] == integ["expected_ratings"] and integ["choice_mismatch"] == 0
        and integ["choices_stored"] == integ["choices_expected"] and not any(integ["validate"].values()),
        "H3-2": blind["hits_total"] == 0 and len(blind["sizes"]) == 1 and blind["quant_tables"] == 1
        and blind["with_metadata"] == 0,
        "H3-3": integ["pos_mismatch"] == 0 and order["p"] >= 0.05 and order["retest_same_order"] == 0
        and order["retest_same_images"] == order["retest_blocks"],
        "H3-4": bool(planted.ci_low > 0 and ((others.ci_low <= 0) & (others.ci_high >= 0)).all()),
        "H3-5": tim["below_delay"] == 0 and tim["overhead_median_ms"] < 100,
    }
    verdict = {k: bool(v) for k, v in verdict.items()}
    finish_run(run_dir, {"minutes": round(minutes, 2), "integrity": integ, "blindness": blind, "order": order,
                         "position_effect": pos.round(4).to_dict(orient="records"), "timing": tim,
                         "workload": work, "verdict": verdict, "study_dir": study.name})

    print(f"봇 5명 완료 {minutes:.1f}분, 평가 {integ['stored_ratings']}건, 선택 {integ['choices_stored']}건")
    print("무결성:", json.dumps(integ, ensure_ascii=False))
    print("블라인드:", json.dumps(blind, ensure_ascii=False, default=str))
    print("순서:", json.dumps(order, ensure_ascii=False))
    print(pos.round(3).to_string(index=False))
    print("시간:", json.dumps(tim, ensure_ascii=False))
    print("분량:", json.dumps(work, ensure_ascii=False))
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
