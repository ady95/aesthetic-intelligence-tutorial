"""05-4 일반인·고객 취향 데이터 수집: 쌍 비교 설계, 무성의 응답 선별, 수집 시스템 검증.

    uv sync --extra app --extra render --extra features
    uv run python experiments/ch05_dataset/05_4_collection.py [--batch data/renders/05_2_...]

사람 데이터는 아직 없다 (A단계 합성 인물에는 '고객 본인'이 없고, 실제 고객은 B단계에서 IRB 승인 뒤 받는다).
이 실험은 수집 도구와 규칙을 사람을 받기 전에 확정한다.
1) 가상 시나리오: 고객 한 명에게 쌍을 몇 개, 어떻게 물어야 후보 순위를 되찾는가 (균형 vs 무작위 설계)
2) 가상 시나리오: 일반 평가자 무성의 응답 선별 규칙이 심어 둔 무성의 응답자를 잡고 정직한 평가자는 놔두는가
3) 실제 화면: 일반 평가자 30명(05-1 순환 배정, 무성의 봇 3명 포함) + 가상 고객 30명(얼굴마다 1명)이
   헤드리스 Chrome으로 평가 → 최선·최악 → (고객) 쌍 비교를 끝까지 한다. 05-3 봇 하네스를 재사용한다

가설 (실행 전에 고정)
- H4-1 수집 무결성: 봇 입력과 저장값 불일치·누락·중복 0 (평가·최선최악·쌍), 쌍 저장 수 = 일정,
  API 응답의 후보 정보 노출 0건, PAFD 검사 통과
- H4-2 쌍 일정: 고객마다 후보별 비교 횟수 = k, 좌우 횟수 차 ≤ 1, 같은 후보 연속 0, 재질문은 모두 좌우 반대.
  쌍 단위 학습·검증 분할에서 누출 0 (재질문 포함)
- H4-3 균형 설계: 쌍 36개 이하(k ≤ 6)에서 세 시나리오 모두 균형 설계의 순위 복원(Kendall τ)이
  무작위 설계보다 높다 (같은 고객 짝지은 차이의 95% 구간 > 0)
- H4-4 선별 규칙(가상 시나리오): ICC 0.2/0.4/0.6 모두 한 값 응답자 검출 100%, 무작위 응답자 검출 ≥ 90%,
  정직한 평가자 오검출 ≤ 5%. 후반 무성의 응답자와 판단이 흔들리는 정직 평가자는 기준 없이 보고
- H4-5 선별 규칙(실제 화면): 내보낸 데이터에서 한 값·무작위 봇을 잡고, 정직 봇 27명 중 오검출 ≤ 1명

쌍 수 결정 규칙 (가설 아님, 실행 전에 고정): 중간 시나리오(β = 2)에서 균형 설계 τ 평균이 전수 66쌍 τ의
90% 이상인 최소 k. 단 고객 1명 쌍은 48개(k = 8)를 넘기지 않는다. 재질문 6쌍은 따로 더한다.
선별 규칙 (실행 전에 고정): Q1 본 평가 5블록 중 3블록 이상에서 어울림을 한 값으로만 답함,
Q2 자기 일관성(최선 3 × 최악 3 = 9쌍 중 자기 점수가 최선 > 최악인 비율, 같으면 0.5)의 블록 평균이
무작위 응답자 분포의 상위 5% 경계 이하. 둘 중 하나면 표시. 재평가 블록은 선별에 쓰지 않는다 (05-5 신뢰도용).
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import queue
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright

from aesthetic_intel import pafd
from aesthetic_intel.config import DATA_DIR
from aesthetic_intel.rating.store import (
    CLIENT_RUBRIC_VERSION,
    RUBRIC_VERSION,
    SD_SLOTS,
    Store,
    rubric_sha256,
)
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

HERE = Path(__file__).parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sim = _load("sim54", "05_4_sim.py")
r53 = _load("r53", "05_3_rating_system.py")  # 봇 하네스(해시 JS, 대기 조건, 서버) 재사용

N_GENERAL, GENERAL_RETEST = 30, 1  # 05-1과 같다
N_REPEAT = 6
MAX_PAIRS = 48
N_REP_DESIGN, N_REP_SCREEN = 2000, 300
PORT = 8767
WORKERS = 6
CARELESS_BOTS = {"G07": "straight", "G16": "random", "G25": "late"}
SHOT_FACE = "F01"
# 봇 잠재 모형 (05-3과 같은 후보 참값). 평가자 고유 취향은 점수와 선택에 함께 작용한다
SD_PERSIST, SD_MOMENT = 0.4, 0.45
SD_CLIENT_DEV = 0.8  # 고객 개인 취향 (집단 참값에서 벗어나는 정도, 점수 단위)
BETA_CLIENT = 1.5  # 쌍 선택 로지스틱 기울기 (점수 단위)
PAIR_DELAY_MS = (50, 150)
LEAK_WORDS = r53.LEAK_WORDS


# ---------------------------------------------------------------- 1·2) 가상 시나리오
def choose_k(design: pd.DataFrame) -> tuple[int, dict]:
    mid = design[design.scenario == "mid"]
    full = float(mid[mid.design == "full"].tau_mean.iloc[0])
    bal = mid[mid.design == "balanced"].set_index("k").tau_mean
    ok = [k for k in sorted(bal.index) if bal[k] >= 0.9 * full and 6 * k <= MAX_PAIRS]
    k = ok[0] if ok else MAX_PAIRS // 6
    return k, {"full_tau_mid": full, "target": 0.9 * full, "met": bool(ok), "tau_at_k": float(bal[k])}


# ---------------------------------------------------------------- 3) 연구 만들기
def build(batch: Path, out: Path, k: int) -> tuple[Store, pd.DataFrame, pd.DataFrame, dict]:
    faces = [f.face_id for f in load_faces()]
    plan = pafd.candidate_plan(faces, seed=0)
    images = {r.candidate_id: batch / (f"{r.face_id}_before.png" if r.slot == "before" else f"{r.candidate_id}.png")
              for r in plan.itertuples()}
    general = [f"G{i + 1:02d}" for i in range(N_GENERAL)]
    clients = {f"C{i + 1:02d}": f for i, f in enumerate(faces)}  # 가상 고객: 얼굴마다 1명
    raters = pd.DataFrame({"rater_id": general + list(clients),
                           "role": ["general"] * len(general) + ["client"] * len(clients)})
    a_gen = pafd.add_retest(pafd.cyclic_assignment(general, faces), GENERAL_RETEST, seed=2)  # 05-1과 같은 배정
    a_cli = pd.DataFrame({"rater_id": list(clients), "face_id": list(clients.values()), "session": 1})
    assign = pd.concat([a_gen, a_cli], ignore_index=True)
    by_face = plan.groupby("face_id").candidate_id.apply(list).to_dict()
    pairs = {c: pafd.pair_schedule(by_face[f], k=k, n_repeat=N_REPEAT, seed=SEED + i)
             for i, (c, f) in enumerate(clients.items())}
    store = Store.create(out / "study.sqlite", plan[["candidate_id", "face_id", "slot", "kind"]], images, raters,
                         assign, seed=SEED, retest_gap_days=0, study="05-4 simulated general raters and clients",
                         pairs=pairs)
    return store, plan, assign, pairs


# ---------------------------------------------------------------- 봇
WAIT_PAIR = """(old) => { const p = document.querySelector('[data-testid=progress]');
  if (!p.dataset.type) return false;
  if (p.dataset.type !== 'pair') return true;
  const l = document.querySelector('[data-testid=pair-img-left]');
  const r = document.querySelector('[data-testid=pair-img-right]');
  return p.dataset.pos !== old && l && r && l.complete && r.complete && l.naturalWidth > 0 && r.naturalWidth > 0; }"""


class Bot(r53.Bot):
    """05-3 봇에 역할별 응답 방식과 쌍 비교를 더했다.
    kind: honest | straight | random | late (일반) / client (고객)"""

    def __init__(self, rid: str, kind: str, *a, **kw):
        super().__init__(rid, *a, **kw)
        self.kind = kind
        self.persist: dict[str, float] = {}
        self.dev: dict[str, float] = {}
        self.blocks_s1 = 0

    def _p(self, cid: str) -> float:
        if cid not in self.persist:
            sd = SD_CLIENT_DEV if self.kind == "client" else SD_PERSIST
            self.persist[cid] = float(self.rng.normal(0, sd))
        return self.persist[cid]

    def mode(self, session: int) -> str:
        if self.kind == "late":
            return "honest" if session == 1 and self.block <= 2 else "random"
        return self.kind

    def util(self, cid: str) -> float:
        return self.truth.mu[cid] + self.bias + self._p(cid)

    def rate_answers(self, cid: str, mode: str) -> dict[str, int]:
        items = ["fit", "image_quality"]  # 일반·고객 모두 실현 가능성은 묻지 않는다
        sd = list(pafd.SD_SCALES) if self.truth.slot[cid] in SD_SLOTS else []
        clip = lambda v, lo, hi: int(min(hi, max(lo, round(v))))
        if mode == "straight":
            return {"fit": 4, "image_quality": 3, **{k: 4 for k in sd}}
        if mode == "random":
            return {"fit": int(self.rng.integers(1, 8)), "image_quality": int(self.rng.integers(1, 6)),
                    **{k: int(self.rng.integers(1, 8)) for k in sd}}
        a = {"fit": clip(4 + self.util(cid) + self.rng.normal(0, SD_MOMENT), 1, 7),
             "image_quality": clip(4 + self.rng.normal(0, 0.7), 1, 5)}
        a.update({k: clip(4 + self.rng.normal(0, 1), 1, 7) for k in sd})
        assert list(a) == items + sd
        return a

    def run(self, browser, shots: Path | None = None) -> None:
        page = self.open(browser)
        while True:
            prog = page.get_by_test_id("progress")
            kind = prog.get_attribute("data-type")
            if kind in ("done", "wait"):
                break
            m = re.search(r"얼굴 (\d+) / (\d+)", prog.inner_text())
            block = int(m.group(1))
            if block != self.block:
                self.block, self.pos = block, 0
            session = 1 if block <= self.n_s1 else 2
            mode = self.mode(session)
            if kind == "rate":
                page.wait_for_function(r53.WAIT_IMG)
                src = page.get_by_test_id("image").get_attribute("src")
                token = src.rsplit("/", 1)[1]
                cid = self.sha2cid[page.evaluate(r53.HASH_JS, src)]
                self.tok2cid[token] = cid
                self.pos += 1
                ans = self.rate_answers(cid, mode)
                delay = int(self.rng.integers(*r53.DELAY_MS))
                time.sleep(delay / 1000)
                for k, v in ans.items():
                    page.get_by_test_id(f"opt-{k}-{v}").click()
                page.get_by_test_id("submit").click()
                page.wait_for_function(r53.WAIT_NEXT, arg=token)
                self.log.append({"kind": "rate", "rater_id": self.rid, "session": session, "candidate_id": cid,
                                 "bot_pos": self.pos, "mode": mode, **ans})
            elif kind == "choose":
                thumbs = page.locator("[data-testid^=thumb-] img")
                toks = [thumbs.nth(i).get_attribute("src").rsplit("/", 1)[1] for i in range(thumbs.count())]
                if mode == "straight":
                    best, worst = toks[:3], toks[3:6]
                elif mode == "random":
                    pick = list(self.rng.permutation(toks))
                    best, worst = pick[:3], pick[3:6]
                else:
                    score = {t: self.util(self.tok2cid[t]) + self.rng.normal(0, SD_MOMENT) for t in toks}
                    ranked = sorted(toks, key=score.get, reverse=True)
                    best, worst = ranked[:3], ranked[-3:]
                for t in best + worst:
                    page.get_by_test_id(f"thumb-{toks.index(t) + 1}").click()
                old = prog.inner_text()
                page.get_by_test_id("choose-submit").click()
                page.wait_for_function(r53.WAIT_BLOCK, arg=old)
                if self.kind == "client":
                    page.wait_for_function(WAIT_PAIR, arg="")
                self.log.append({"kind": "choose", "rater_id": self.rid, "session": session, "mode": mode,
                                 "best": [self.tok2cid[t] for t in best], "worst": [self.tok2cid[t] for t in worst],
                                 "face_id": self.tok2cid[toks[0]].split("_")[0]})
            else:  # pair
                seq = int(prog.get_attribute("data-pos"))
                srcs = [page.get_by_test_id(f"pair-img-{s}").get_attribute("src") for s in ("left", "right")]
                lc, rc = (self.sha2cid[page.evaluate(r53.HASH_JS, s)] for s in srcs)
                p_left = 1 / (1 + np.exp(-BETA_CLIENT * (self.util(lc) - self.util(rc))))
                choice = "left" if self.rng.random() < p_left else "right"
                time.sleep(int(self.rng.integers(*PAIR_DELAY_MS)) / 1000)
                if shots and self.truth_face(lc) == SHOT_FACE and seq == 2:
                    page.screenshot(path=shots / "ui_pair.png")
                page.get_by_test_id(f"pick-{choice}").click()
                page.wait_for_function(WAIT_PAIR, arg=str(seq))
                self.log.append({"kind": "pair", "rater_id": self.rid, "session": session, "seq": seq,
                                 "left": lc, "right": rc, "choice": choice, "p_left": float(p_left)})
        page.close()

    @staticmethod
    def truth_face(cid: str) -> str:
        return cid.split("_")[0]


def run_bots(store: Store, plan: pd.DataFrame, assign: pd.DataFrame, shots: Path,
             only: list[str] | None = None) -> tuple[pd.DataFrame, list, float, list]:
    truth = r53.Truth(plan)
    cand = pd.read_sql_query("SELECT candidate_id, image_sha256 FROM candidates", store.con)
    sha2cid = dict(zip(cand.image_sha256, cand.candidate_id, strict=True))
    keys = store.access_keys()
    roles = pd.read_sql_query("SELECT rater_id, role FROM raters", store.con).set_index("rater_id").role
    log, texts, lock = [], [], threading.Lock()
    server = r53.serve(store, PORT)
    todo: queue.Queue = queue.Queue()
    for i, rid in enumerate(keys):
        if only is None or rid in only:
            todo.put((i, rid))
    errors: list[str] = []
    t0 = time.time()

    def work() -> None:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            while True:
                try:
                    i, rid = todo.get_nowait()
                except queue.Empty:
                    break
                kind = "client" if roles[rid] == "client" else CARELESS_BOTS.get(rid, "honest")
                n_s1 = int(((assign.rater_id == rid) & (assign.session == 1)).sum())
                bot = Bot(rid, kind, keys[rid], f"http://127.0.0.1:{PORT}", truth, sha2cid, n_s1, SEED + 200 + i,
                          log, texts, lock)
                try:
                    bot.run(browser, shots)
                except Exception as e:  # noqa: BLE001  (기록하고 다음 평가자로. 무결성 검사에서 드러난다)
                    errors.append(f"{rid}: {e!r}"[:300])
            browser.close()

    threads = [threading.Thread(target=work) for _ in range(WORKERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    minutes = (time.time() - t0) / 60
    server.should_exit = True
    if errors:
        print("봇 오류:", *errors, sep="\n  ")
    return pd.DataFrame(log), texts, minutes, errors


# ---------------------------------------------------------------- 검사
def integrity(log: pd.DataFrame, out: dict[str, pd.DataFrame], assign: pd.DataFrame, plan: pd.DataFrame,
              pairs: dict[str, pd.DataFrame]) -> dict:
    rl = log[log.kind == "rate"]
    st = out["ratings"]
    keys = ["rater_id", "session", "candidate_id"]
    m = rl.merge(st, on=keys, how="outer", suffixes=("_bot", ""), indicator=True)
    fields = ["fit", "image_quality", *pafd.SD_SCALES]
    mism = {f: int((m[f"{f}_bot"].fillna(-1) != m[f].fillna(-1)).sum()) for f in fields}
    per_face = plan.groupby("face_id").size()
    expected = int(sum(per_face[f] for f in assign.face_id))
    ch = out["choices"]
    bw = ch[ch.kind == "best_worst"].merge(log[log.kind == "choose"], on=["rater_id", "session", "face_id"],
                                           how="outer", suffixes=("", "_bot"), indicator=True)
    bw_mism = int(sum(sorted(json.loads(a)) != sorted(b) for a, b in zip(bw.best, bw.best_bot, strict=True)) +
                  sum(sorted(json.loads(a)) != sorted(b) for a, b in zip(bw.worst, bw.worst_bot, strict=True)))
    pl = log[log.kind == "pair"]
    pm = ch[ch.kind == "pair"].merge(pl, on=["rater_id", "session", "seq"], how="outer", suffixes=("", "_bot"),
                                     indicator=True)
    pair_mism = int(((pm.left != pm.left_bot) | (pm.right != pm.right_bot) | (pm.choice != pm.choice_bot)).sum())
    return {
        "expected_ratings": expected, "stored_ratings": len(st), "bot_ratings": len(rl),
        "only_bot": int((m._merge == "left_only").sum()), "only_stored": int((m._merge == "right_only").sum()),
        "duplicates": int(st.duplicated(keys).sum()), "value_mismatch": mism,
        "value_mismatch_total": int(sum(mism.values())), "pos_mismatch": int((m.bot_pos != m.shown_pos).sum()),
        "feasibility_stored": int(st.feasibility.notna().sum()),
        "best_worst_expected": len(assign), "best_worst_stored": int((ch.kind == "best_worst").sum()),
        "best_worst_mismatch": bw_mism, "best_worst_unmatched": int((bw._merge != "both").sum()),
        "pairs_expected": int(sum(len(p) for p in pairs.values())), "pairs_stored": int((ch.kind == "pair").sum()),
        "pairs_bot": len(pl), "pair_mismatch": pair_mism, "pairs_unmatched": int((pm._merge != "both").sum()),
        "validate": {t: pafd.validate(t, out[t]) for t in ("raters", "assignments", "ratings", "choices")},
    }


def schedule_checks(out: dict[str, pd.DataFrame], k: int) -> dict:
    p = out["choices"][out["choices"].kind == "pair"].sort_values(["rater_id", "seq"])
    rows = []
    for rid, g in p.groupby("rater_id"):
        main = g[g.repeat_of.isna()]
        cids = sorted(set(main.left) | set(main.right))
        lc = main.left.value_counts().reindex(cids, fill_value=0)
        rc = main.right.value_counts().reindex(cids, fill_value=0)
        seq = g[["left", "right"]].to_numpy().tolist()
        rep = g[g.repeat_of.notna()]
        orig = g.set_index("seq")
        reversed_ok = all((orig.loc[int(r.repeat_of)].left, orig.loc[int(r.repeat_of)].right) == (r.right, r.left)
                          for r in rep.itertuples())
        agree = [orig.loc[int(r.repeat_of)].choice != r.choice for r in rep.itertuples()]  # 좌우가 바뀌었으니 다른 쪽 = 같은 후보
        rows.append({"rater_id": rid, "candidates": len(cids), "count_min": int((lc + rc).min()),
                     "count_max": int((lc + rc).max()), "lr_diff_max": int((lc - rc).abs().max()),
                     "consecutive": int(sum(bool(set(a) & set(b)) for a, b in itertools.pairwise(seq))),
                     "repeats": len(rep), "repeats_reversed": bool(reversed_ok), "repeat_agree": int(sum(agree)),
                     "connected": pafd._connected(len(cids), [(cids.index(a), cids.index(b))
                                                              for a, b in main[["left", "right"]].to_numpy()])})
    df = pd.DataFrame(rows)
    side = pafd.pair_split(p, val_frac=0.2, seed=SEED)
    leak = pafd.leakage(p[side == "train"], p[side == "val"])
    naive = np.random.default_rng(SEED).random(len(p)) < 0.2
    naive_leak = pafd.leakage(p[~naive], p[naive])
    return {"clients": len(df), "k": k, "count_ok": bool(((df.count_min == k) & (df.count_max == k)).all()),
            "lr_diff_max": int(df.lr_diff_max.max()), "consecutive": int(df.consecutive.sum()),
            "repeats_total": int(df.repeats.sum()), "repeats_reversed_all": bool(df.repeats_reversed.all()),
            "connected_all": bool(df.connected.all()), "split_val_rows": int((side == "val").sum()),
            "split_leaks": leak.pairs_in_both, "naive_split_leaks": naive_leak.pairs_in_both,
            "repeat_agree": int(df.repeat_agree.sum())}, df


def client_choices(log: pd.DataFrame, out: dict[str, pd.DataFrame], n_boot: int = 2000) -> dict:
    """고객 쌍 선택: 왼쪽 선택률(봇은 위치 편향 없음)과 재질문 일치율(봇의 선택 확률로 기대값 계산)."""
    p = out["choices"][out["choices"].kind == "pair"].merge(
        log[log.kind == "pair"][["rater_id", "seq", "p_left"]], on=["rater_id", "seq"])
    left = (p.choice == "left").to_numpy()
    by = p.groupby("rater_id")
    rng = np.random.default_rng(SEED)
    ids = list(by.groups)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        boots.append(np.concatenate([left[by.indices[i]] for i in pick]).mean())
    rep = p[p.repeat_of.notna()]
    orig = p.set_index(["rater_id", "seq"])
    pl = np.array([orig.loc[(r.rater_id, int(r.repeat_of))].p_left for r in rep.itertuples()])
    agree = np.array([orig.loc[(r.rater_id, int(r.repeat_of))].choice != r.choice for r in rep.itertuples()])
    return {"pairs": len(p), "left_rate": float(left.mean()), "left_ci": [float(x) for x in
                                                                       np.percentile(boots, [2.5, 97.5])],
            "repeats": len(rep), "repeat_agree": float(agree.mean()),
            "repeat_agree_expected": float((pl**2 + (1 - pl) ** 2).mean())}


def screen_system(out: dict[str, pd.DataFrame], threshold: float) -> pd.DataFrame:
    r = out["ratings"]
    roles = out["raters"].set_index("rater_id").role
    r = r[(r.session == 1) & (r.rater_id.map(roles) == "general")]
    c = out["choices"]
    c = c[(c.kind == "best_worst") & (c.session == 1)].copy()
    c["best"], c["worst"] = c.best.map(json.loads), c.worst.map(json.loads)
    sc = sim.screen(r[["rater_id", "assignment_id", "candidate_id", "fit"]], c, threshold)
    sc["kind"] = sc.rater_id.map(lambda x: CARELESS_BOTS.get(x, "honest"))
    return sc


def blindness(texts: list[str], plan: pd.DataFrame) -> dict:
    blob = "\n".join(texts)
    hits = {"candidate_id": sum(blob.count(c) for c in plan.candidate_id),
            "face_id": sum(len(re.findall(rf"\b{f}\b", blob)) for f in plan.face_id.unique()),
            "slot": len(re.findall(r"\b(A[1-6]|S[1-5])\b", blob)), **{w: blob.count(w) for w in LEAK_WORDS}}
    return {"responses": len(texts), "hits": hits, "hits_total": int(sum(hits.values())),
            "pair_responses": int(sum('"type":"pair"' in t.replace(" ", "") for t in texts))}


def workload(k: int) -> dict:
    """입력 수 (클릭). 일반: 블록당 평가 12 × 2문항 + 의미 변별 7 × 7 + 선택 6 + 제출 12 + 1.
    고객: 일반 블록 하나 + 쌍 비교(이미지 클릭 1번)."""
    per_block = 12 * 2 + len(SD_SLOTS) * len(pafd.SD_SCALES) + 12 + 6 + 1
    return {"general_inputs_per_block": per_block, "general_blocks": 6, "general_inputs": per_block * 6,
            "client_pairs": 6 * k + N_REPEAT, "client_inputs": per_block + 6 * k + N_REPEAT}


HYP = {"H4-1": "봇 입력과 저장값 불일치·누락·중복 0 (평가·최선최악·쌍), 쌍 저장 수 = 일정, 노출 0건, PAFD 검사 통과",
       "H4-2": "후보별 비교 횟수 = k, 좌우 차 ≤ 1, 같은 후보 연속 0, 재질문 좌우 반대, 쌍 분할 누출 0",
       "H4-3": "쌍 36개 이하에서 세 시나리오 모두 균형 설계 τ > 무작위 설계 τ (짝지은 차이 95% 구간 > 0)",
       "H4-4": "가상 시나리오: 한 값 응답자 100%, 무작위 응답자 ≥ 90% 검출, 정직 평가자 오검출 ≤ 5%",
       "H4-5": "실제 화면 데이터: 한 값·무작위 봇 검출, 정직 봇 27명 중 오검출 ≤ 1명"}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="개발용: 반복 수를 줄이고 봇 4명만 (결과로 쓰지 않는다)")
    args = ap.parse_args()
    reps_d, reps_s = (20, 4) if args.quick else (N_REP_DESIGN, N_REP_SCREEN)
    only = ["G01", "G07", "G16", "C01"] if args.quick else None
    batch = args.batch or max((DATA_DIR / "renders").glob("05_2_*"))
    run_dir = start_run("05_4_collection",
                        models={"render_batch": batch.name, "rubric_version": RUBRIC_VERSION,
                                "rubric_sha256": rubric_sha256(), "client_rubric_version": CLIENT_RUBRIC_VERSION},
                        data={"general": N_GENERAL, "clients": "얼굴마다 1명 (가상)", "careless_bots": CARELESS_BOTS},
                        params={"design": {"betas": sim.BETAS, "ks": sim.KS, "reps": N_REP_DESIGN,
                                           "max_pairs": MAX_PAIRS, "repeats": N_REPEAT},
                                "screen": {"icc": sim.ICC_SCEN, "reps": N_REP_SCREEN, "noise_var": sim.NOISE_VAR,
                                           "persist": sim.PERSIST, "rater_var": sim.RATER_VAR,
                                           "noisy_scale": sim.NOISY_SCALE, "straight_blocks": sim.STRAIGHT_BLOCKS},
                                "bots": {"persist": SD_PERSIST, "moment": SD_MOMENT, "client_dev": SD_CLIENT_DEV,
                                         "beta": BETA_CLIENT, "workers": WORKERS},
                                "hypotheses": HYP, "seed": SEED, "quick": args.quick})
    t0 = time.time()
    # 1) 쌍 비교 설계
    raw = sim.pair_design(reps_d, SEED)
    design = sim.summarize_design(raw, SEED)
    design.to_csv(run_dir / "pair_design.csv", index=False, encoding="utf-8-sig")
    agree = {s: sim.implied_repeat_agreement(b, np.random.default_rng(SEED)) for s, b in sim.BETAS.items()}
    k, krule = choose_k(design)
    print(f"쌍 설계 {time.time() - t0:.0f}초, k = {k} (쌍 {6 * k}개)", krule)
    # 2) 선별 규칙
    threshold = sim.null_threshold(5, SEED)
    faces = [f.face_id for f in load_faces()]
    plan = pafd.candidate_plan(faces, seed=0)
    a_gen = pafd.add_retest(pafd.cyclic_assignment([f"G{i + 1:02d}" for i in range(N_GENERAL)], faces),
                            GENERAL_RETEST, seed=2)
    per_rater, per_rep = sim.screening(a_gen, plan, reps_s, SEED, threshold)
    rate, icc = sim.summarize_screening(per_rater, per_rep)
    rate.to_csv(run_dir / "screen_rates.csv", index=False, encoding="utf-8-sig")
    icc.to_csv(run_dir / "screen_icc.csv", index=False, encoding="utf-8-sig")
    print(f"선별 시뮬레이션 {time.time() - t0:.0f}초, 경계 {threshold:.3f}")
    # 3) 실제 화면
    study = DATA_DIR / "rating" / run_dir.name
    if study.exists():
        shutil.rmtree(study)
    store, plan, assign, pairs = build(batch, study, k)
    log, texts, minutes, errors = run_bots(store, plan, assign, run_dir, only)
    out = store.export()
    log.to_json(run_dir / "bot_log.jsonl", orient="records", lines=True, force_ascii=False)
    for t, df in out.items():
        df.to_csv(run_dir / f"{t}.csv", index=False, encoding="utf-8-sig")
    integ = integrity(log, out, assign, plan, pairs)
    sched, sched_df = schedule_checks(out, k)
    sched_df.to_csv(run_dir / "pair_schedule_checks.csv", index=False, encoding="utf-8-sig")
    cli = client_choices(log, out)
    sc = screen_system(out, threshold)
    sc.to_csv(run_dir / "screen_system.csv", index=False, encoding="utf-8-sig")
    blind = blindness(texts, plan)

    small = design[(design.k <= 6) & (design.design == "balanced")]
    r = rate.set_index(["scenario", "kind"]).flagged
    honest_sys = sc[sc.kind == "honest"]
    verdict = {
        "H4-1": not errors and integ["only_bot"] == integ["only_stored"] == integ["duplicates"] == 0
        and integ["value_mismatch_total"] == integ["pos_mismatch"] == 0
        and integ["stored_ratings"] == integ["expected_ratings"] and integ["best_worst_mismatch"] == 0
        and integ["best_worst_stored"] == integ["best_worst_expected"] and integ["pair_mismatch"] == 0
        and integ["pairs_stored"] == integ["pairs_expected"] == integ["pairs_bot"]
        and blind["hits_total"] == 0 and not any(integ["validate"].values()),
        "H4-2": sched["count_ok"] and sched["lr_diff_max"] <= 1 and sched["consecutive"] == 0
        and sched["repeats_reversed_all"] and sched["split_leaks"] == 0,
        "H4-3": bool((small.diff_lo > 0).all()),
        "H4-4": all(r[(s, "straight")] == 1 and r[(s, "random")] >= 0.9 and r[(s, "honest")] <= 0.05
                    for s in sim.ICC_SCEN),
        "H4-5": bool(sc.set_index("rater_id").flag[["G07", "G16"]].all()) and int(honest_sys.flag.sum()) <= 1,
    }
    verdict = {h: bool(v) for h, v in verdict.items()}
    finish_run(run_dir, {"k": k, "k_rule": krule, "implied_repeat_agreement": agree, "threshold": threshold,
                         "design": design.round(4).to_dict(orient="records"),
                         "screen_rates": rate.round(4).to_dict(orient="records"),
                         "screen_icc": icc.round(4).to_dict(orient="records"),
                         "minutes": round(minutes, 2), "bot_errors": errors, "integrity": integ, "schedule": sched,
                         "client_choices": cli, "screen_system": sc.round(4).to_dict(orient="records"),
                         "blindness": blind, "workload": workload(k), "verdict": verdict, "study_dir": study.name})

    print(design.round(3).to_string(index=False))
    print("재질문 일치 기대값:", {s: round(v, 3) for s, v in agree.items()})
    print(rate.round(3).to_string(index=False))
    print(icc.round(3).to_string(index=False))
    print(f"봇 {len(store.access_keys())}명 {minutes:.1f}분")
    print("무결성:", json.dumps(integ, ensure_ascii=False))
    print("일정:", json.dumps(sched, ensure_ascii=False))
    print("고객 선택:", json.dumps(cli, ensure_ascii=False))
    print(sc.round(3).to_string(index=False))
    print("블라인드:", json.dumps(blind, ensure_ascii=False))
    print("분량:", json.dumps(workload(k), ensure_ascii=False))
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
