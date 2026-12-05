"""블라인드 평가 연구의 저장 계층 (SQLite). 05-3 전문가 평가, 05-4 일반인·고객 평가에서 같이 쓴다.

고객(client)은 자기 얼굴 블록 하나를 평가하고, 최선·최악 선택 뒤에 쌍 비교를 한다 (05-4).
쌍 일정(pafd.pair_schedule)은 연구를 만들 때 DB에 고정한다.

원칙
- 화면과 API는 후보 ID·슬롯·파일명·디자인 정보를 내보내지 않는다. 이미지는 배정마다 새로 만든
  무작위 토큰으로만 요청한다. 토큰 → 후보 대응은 이 DB 안에만 있다.
- 원본과 렌더를 같은 파이프라인으로 다시 인코딩한다(같은 크기, 같은 JPEG 설정, 메타데이터 없음).
  파일 형식이나 압축 차이가 "이건 원본"이라는 단서가 되지 않게 한다 (04-5: 문장 단서가 판단을 바꿨다).
- 재평가(session 2)는 같은 이미지 바이트를 다른 순서로 보여 준다. 다시 렌더하지 않는다 (05-2: 렌더 잡음).
- 평가자는 가명 ID와 무작위 접속 키로만 식별한다. 이름·연락처는 이 DB에 두지 않는다.
- 제시 순서는 배정을 만들 때 정해 DB에 고정한다(order_seed 기록). 재접속해도 같은 순서로 이어진다.
"""

from __future__ import annotations

import hashlib
import io
import json
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aesthetic_intel import pafd

STORE_VERSION = "rating_v2"  # v2: 고객 쌍 비교 (pair_plan 표, choices.seq)
JPEG_QUALITY = 92
IMAGE_SIZE = (768, 1152)  # 05-2 렌더(1024×1536)와 같은 2:3 비율
SD_SLOTS = ("before", "A1", "A2", "A3", "A4", "A5", "A6")  # 05-1: 의미 변별 척도는 원본과 공통 디자인만
N_BEST_WORST = 3

# 평가 기준표. 화면에 그대로 보여 주고, 버전과 해시를 DB에 남긴다.
RUBRIC_VERSION = "rubric_v1"
RUBRIC = {
    "intro": [
        "한 사람의 얼굴에 여러 눈썹 스타일을 적용한 이미지를 한 장씩 보여 드립니다.",
        "판단하는 것은 '이 눈썹 스타일이 이 사람에게 어울리는가'입니다. 사람의 외모 자체는 평가하지 않습니다.",
        "이미지가 시뮬레이션인지 원본인지는 알려 드리지 않습니다. 보이는 그대로 판단해 주세요.",
        "이미지가 부자연스러워도 어울림은 스타일만 보고 답해 주세요. 부자연스러움은 따로 묻습니다.",
        "정답은 없습니다. 망설여지면 첫인상으로 답해 주세요.",
    ],
    "items": {
        "fit": {"label": "이 눈썹 스타일이 이 사람에게 얼마나 어울립니까?", "min": 1, "max": 7,
                "anchors": {1: "전혀 어울리지 않는다", 4: "보통이다", 7: "매우 잘 어울린다"}},
        "image_quality": {"label": "이미지가 실제 사진처럼 자연스럽습니까? (스타일 취향과 별개)", "min": 1,
                          "max": 5, "anchors": {1: "합성 흔적이 뚜렷하다", 3: "약간 어색한 부분이 있다",
                                                5: "실제 사진과 구분되지 않는다"}},
        "feasibility": {"label": "이 디자인을 실제 시술로 이 사람에게 구현할 수 있습니까?", "min": 1, "max": 5,
                        "anchors": {1: "구현할 수 없다", 3: "조정하면 가능하다", 5: "그대로 구현할 수 있다"},
                        "roles": ["expert"]},
    },
    "sd": {k: {"left": a, "right": b} for k, (a, b) in pafd.SD_SCALES.items()},
    "choose": f"이 사람에게 가장 어울리는 이미지 {N_BEST_WORST}장과 가장 덜 어울리는 이미지 {N_BEST_WORST}장을 골라 주세요.",
}


# 고객 본인용 기준표 (05-4). 전문가·일반인 기준표(RUBRIC)는 바꾸지 않고 따로 둔다.
CLIENT_RUBRIC_VERSION = "client_rubric_v1"
CLIENT_RUBRIC = {
    "intro": [
        "본인 얼굴에 여러 눈썹 스타일을 적용한 이미지를 한 장씩 보여 드립니다.",
        "판단하는 것은 '이 눈썹 스타일이 나에게 어울리는가, 내가 하고 싶은가'입니다.",
        "이미지가 시뮬레이션인지 원본인지는 알려 드리지 않습니다. 보이는 그대로 판단해 주세요.",
        "이미지가 부자연스러워도 어울림은 스타일만 보고 답해 주세요. 부자연스러움은 따로 묻습니다.",
        "마지막에 두 이미지를 나란히 보여 드립니다. 비슷해 보여도 한쪽을 골라 주세요.",
    ],
    "items": {
        "fit": {**RUBRIC["items"]["fit"], "label": "이 눈썹 스타일이 나에게 얼마나 어울립니까?"},
        "image_quality": RUBRIC["items"]["image_quality"],
    },
    "sd": RUBRIC["sd"],
    "choose": f"나에게 가장 어울리는 이미지 {N_BEST_WORST}장과 가장 덜 어울리는 이미지 {N_BEST_WORST}장을 골라 주세요.",
    "pair": "두 이미지 중 실제로 시술받고 싶은 눈썹은 어느 쪽입니까?",
}


def _sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def rubric_sha256() -> str:
    return _sha(RUBRIC)


def rubric_for(role: str) -> dict:
    """역할별 기준표 (그 역할에 해당하는 문항만)."""
    base = CLIENT_RUBRIC if role == "client" else RUBRIC
    return {**base, "items": {n: v for n, v in base["items"].items() if role in v.get("roles", [role])}}


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def encode_image(src: Path) -> bytes:
    """원본·렌더 공통 인코딩: RGB, 고정 크기, JPEG 품질 고정, EXIF·ICC 등 메타데이터 없음."""
    img = Image.open(src).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY, optimize=False, progressive=False)
    return buf.getvalue()


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS candidates (
  candidate_id TEXT PRIMARY KEY, face_id TEXT, slot TEXT, kind TEXT, image_file TEXT, image_sha256 TEXT);
CREATE TABLE IF NOT EXISTS raters (
  rater_id TEXT PRIMARY KEY, role TEXT, access_key TEXT UNIQUE, experience_band TEXT, consent_version TEXT);
CREATE TABLE IF NOT EXISTS assignments (
  assignment_id INTEGER PRIMARY KEY, rater_id TEXT, face_id TEXT, session INTEGER, order_seed INTEGER,
  block_no INTEGER, UNIQUE (rater_id, face_id, session));
CREATE TABLE IF NOT EXISTS items (
  assignment_id INTEGER, pos INTEGER, candidate_id TEXT, token TEXT UNIQUE, served_at TEXT,
  PRIMARY KEY (assignment_id, pos));
CREATE TABLE IF NOT EXISTS ratings (
  assignment_id INTEGER, rater_id TEXT, candidate_id TEXT, session INTEGER,
  fit INTEGER, image_quality INTEGER, feasibility INTEGER,
  sd_soft INTEGER, sd_intense INTEGER, sd_natural INTEGER, sd_balanced INTEGER, sd_refined INTEGER,
  sd_elegant INTEGER, sd_distinct INTEGER,
  shown_pos INTEGER, rt_ms INTEGER, rt_server_ms INTEGER, created_at TEXT,
  UNIQUE (assignment_id, candidate_id));
CREATE TABLE IF NOT EXISTS choices (
  assignment_id INTEGER, rater_id TEXT, face_id TEXT, session INTEGER, kind TEXT,
  best TEXT, worst TEXT, left TEXT, right TEXT, choice TEXT, rt_ms INTEGER, created_at TEXT,
  seq INTEGER DEFAULT 0, repeat_of INTEGER,
  UNIQUE (assignment_id, kind, seq));
CREATE TABLE IF NOT EXISTS pair_plan (
  assignment_id INTEGER, seq INTEGER, left TEXT, right TEXT, repeat_of INTEGER, token TEXT UNIQUE,
  PRIMARY KEY (assignment_id, seq));
CREATE TABLE IF NOT EXISTS events (ts TEXT, rater_id TEXT, kind TEXT, detail TEXT);
"""


class Rejected(ValueError):
    """잘못된 요청 (다른 평가자의 토큰, 범위 밖 값, 이미 끝난 항목 등)."""


@dataclass
class Task:
    kind: str  # rate | choose | wait | done
    payload: dict


class Store:
    def __init__(self, db: Path):
        self.db = Path(db)
        self.img_dir = self.db.parent / "img"
        # 연결 하나를 여러 요청 스레드가 같이 쓰므로 모든 조회·쓰기를 이 잠금 안에서 한다 (재진입 가능)
        self.lock = threading.RLock()
        self.con = sqlite3.connect(self.db, check_same_thread=False, isolation_level=None)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)

    # ------------------------------------------------------------ 연구 만들기
    @classmethod
    def create(cls, db: Path, candidates: pd.DataFrame, images: dict[str, Path], raters: pd.DataFrame,
               assignments: pd.DataFrame, seed: int = 0, retest_gap_days: float = 7.0,
               study: str = "", pairs: dict[str, pd.DataFrame] | None = None) -> Store:
        """candidates: candidate_id, face_id, slot, kind / images: candidate_id → 원본 파일
        raters: rater_id, role (+ experience_band, consent_version) / assignments: rater_id, face_id, session
        pairs: 고객 rater_id → pafd.pair_schedule() 결과 (seq, left, right, repeat_of). 본 평가 블록에 붙인다"""
        pairs = pairs or {}
        db = Path(db)
        if db.exists():
            raise FileExistsError(db)
        db.parent.mkdir(parents=True, exist_ok=True)
        s = cls(db)
        s.img_dir.mkdir(exist_ok=True)
        rng = np.random.default_rng(seed)
        with s.lock:
            s.con.execute("BEGIN")
            meta = {"store_version": STORE_VERSION, "schema_version": pafd.SCHEMA_VERSION, "study": study,
                    "rubric_version": RUBRIC_VERSION, "rubric_sha256": rubric_sha256(),
                    "client_rubric_version": CLIENT_RUBRIC_VERSION, "client_rubric_sha256": _sha(CLIENT_RUBRIC),
                    "seed": str(seed),
                    "retest_gap_days": str(retest_gap_days), "jpeg_quality": str(JPEG_QUALITY),
                    "image_size": json.dumps(IMAGE_SIZE), "created_at": now()}
            s.con.executemany("INSERT INTO meta VALUES (?, ?)", meta.items())
            seen: dict[str, str] = {}
            for r in candidates.itertuples():
                data = encode_image(images[r.candidate_id])
                sha = hashlib.sha256(data).hexdigest()
                if sha in seen:
                    raise ValueError(f"같은 이미지: {r.candidate_id} = {seen[sha]}")
                seen[sha] = r.candidate_id
                (s.img_dir / f"{sha}.jpg").write_bytes(data)
                s.con.execute("INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)",
                              (r.candidate_id, r.face_id, r.slot, r.kind, f"{sha}.jpg", sha))
            for r in raters.itertuples():
                s.con.execute("INSERT INTO raters VALUES (?, ?, ?, ?, ?)",
                              (r.rater_id, r.role, secrets.token_urlsafe(16),
                               getattr(r, "experience_band", None), getattr(r, "consent_version", None)))
            by_face = candidates.groupby("face_id").candidate_id.apply(list).to_dict()
            for rid, a in assignments.groupby("rater_id", sort=False):
                for sess, blocks in a.groupby("session"):
                    faces = blocks.face_id.tolist()
                    for block_no, i in enumerate(rng.permutation(len(faces))):
                        f = faces[i]
                        order_seed = int(rng.integers(1, 2**31))
                        cur = s.con.execute(
                            "INSERT INTO assignments (rater_id, face_id, session, order_seed, block_no) "
                            "VALUES (?, ?, ?, ?, ?)", (rid, f, int(sess), order_seed, block_no))
                        cids = by_face[f]
                        order = np.random.default_rng(order_seed).permutation(len(cids))
                        s.con.executemany(
                            "INSERT INTO items (assignment_id, pos, candidate_id, token) VALUES (?, ?, ?, ?)",
                            [(cur.lastrowid, p + 1, cids[j], secrets.token_urlsafe(12))
                             for p, j in enumerate(order)])
                        if rid in pairs and int(sess) == 1:
                            sched = pairs[rid]
                            if not set(sched.left) | set(sched.right) <= set(cids):
                                raise ValueError(f"{rid}: 쌍 일정에 다른 얼굴의 후보가 있음")
                            s.con.executemany(
                                "INSERT INTO pair_plan VALUES (?, ?, ?, ?, ?, ?)",
                                [(cur.lastrowid, int(q.seq), q.left, q.right,
                                  None if pd.isna(q.repeat_of) else int(q.repeat_of), secrets.token_urlsafe(12))
                                 for q in sched.itertuples()])
            s.con.execute("COMMIT")
        return s

    def meta(self) -> dict[str, str]:
        with self.lock:
            return {r["key"]: r["value"] for r in self.con.execute("SELECT * FROM meta")}

    # ------------------------------------------------------------ 진행
    def rater(self, key: str) -> sqlite3.Row:
        with self.lock:
            r = self.con.execute("SELECT * FROM raters WHERE access_key = ?", (key,)).fetchone()
        if r is None:
            raise Rejected("unknown key")
        return r

    # 끝나지 않은 블록: 평가가 남았거나, 최선·최악 선택이 없거나, 쌍 비교가 남았다
    _OPEN = """(
                 (SELECT COUNT(*) FROM ratings r WHERE r.assignment_id = a.assignment_id)
                   < (SELECT COUNT(*) FROM items i WHERE i.assignment_id = a.assignment_id)
                 OR NOT EXISTS (SELECT 1 FROM choices c WHERE c.assignment_id = a.assignment_id
                                AND c.kind = 'best_worst')
                 OR (SELECT COUNT(*) FROM choices c WHERE c.assignment_id = a.assignment_id AND c.kind = 'pair')
                   < (SELECT COUNT(*) FROM pair_plan p WHERE p.assignment_id = a.assignment_id))"""

    def _current_block(self, rid: str) -> sqlite3.Row | None:
        """아직 끝나지 않은 첫 블록 (본 평가를 모두 마친 뒤에 재평가). 블록 안은 평가 → 최선·최악 → 쌍 비교."""
        return self.con.execute(
            f"SELECT a.* FROM assignments a WHERE a.rater_id = ? AND {self._OPEN} "
            "ORDER BY a.session, a.block_no LIMIT 1", (rid,)).fetchone()

    def _session_done_at(self, rid: str, session: int) -> str | None:
        r = self.con.execute("SELECT MAX(created_at) m FROM choices WHERE rater_id = ? AND session = ?",
                             (rid, session)).fetchone()
        return r["m"]

    def next_task(self, key: str) -> Task:
        with self.lock:
            r = self.rater(key)
            a = self._current_block(r["rater_id"])
            if a is None:
                return Task("done", {})
            if a["session"] > 1:
                done = self._session_done_at(r["rater_id"], a["session"] - 1)
                gap = float(self.meta()["retest_gap_days"])
                if done and (datetime.now(UTC) - datetime.fromisoformat(done)).total_seconds() < gap * 86400:
                    return Task("wait", {"days": gap})
            n_blocks = self.con.execute("SELECT COUNT(*) FROM assignments WHERE rater_id = ?",
                                        (r["rater_id"],)).fetchone()[0]
            n_open = self.con.execute(f"SELECT COUNT(*) FROM assignments a WHERE a.rater_id = ? AND {self._OPEN}",
                                      (r["rater_id"],)).fetchone()[0]
            n_done = n_blocks - n_open
            progress = {"block": n_done + 1, "blocks": n_blocks}
            it = self.con.execute(
                """SELECT i.*, c.slot FROM items i JOIN candidates c USING (candidate_id)
                   WHERE i.assignment_id = ? AND NOT EXISTS (SELECT 1 FROM ratings r
                     WHERE r.assignment_id = i.assignment_id AND r.candidate_id = i.candidate_id)
                   ORDER BY i.pos LIMIT 1""", (a["assignment_id"],)).fetchone()
            if it is not None:
                n = self.con.execute("SELECT COUNT(*) FROM items WHERE assignment_id = ?",
                                     (a["assignment_id"],)).fetchone()[0]
                if it["served_at"] is None:
                    self.con.execute("UPDATE items SET served_at = ? WHERE token = ?", (now(), it["token"]))
                items = list(rubric_for(r["role"])["items"])
                return Task("rate", {"token": it["token"], "pos": it["pos"], "n": n, "items": items,
                                     "sd": list(pafd.SD_SCALES) if it["slot"] in SD_SLOTS else [],
                                     **progress})
            aid = a["assignment_id"]
            if not self.con.execute("SELECT 1 FROM choices WHERE assignment_id = ? AND kind = 'best_worst'",
                                    (aid,)).fetchone():
                toks = [x["token"] for x in self.con.execute(
                    "SELECT token FROM items WHERE assignment_id = ? ORDER BY pos", (aid,))]
                return Task("choose", {"block_token": toks[0], "tokens": toks, "k": N_BEST_WORST, **progress})
            p = self.con.execute(
                """SELECT p.seq, p.token, il.token lt, ir.token rt FROM pair_plan p
                   JOIN items il ON il.assignment_id = p.assignment_id AND il.candidate_id = p.left
                   JOIN items ir ON ir.assignment_id = p.assignment_id AND ir.candidate_id = p.right
                   WHERE p.assignment_id = ? AND NOT EXISTS (SELECT 1 FROM choices c
                     WHERE c.assignment_id = p.assignment_id AND c.kind = 'pair' AND c.seq = p.seq)
                   ORDER BY p.seq LIMIT 1""", (aid,)).fetchone()
            n = self.con.execute("SELECT COUNT(*) FROM pair_plan WHERE assignment_id = ?", (aid,)).fetchone()[0]
            # 이미지는 평가 단계와 같은 토큰(같은 이미지 바이트). 제출은 쌍마다 따로 만든 토큰으로 받는다
            return Task("pair", {"pair_token": p["token"], "left": p["lt"], "right": p["rt"], "pos": p["seq"],
                                 "n": n, **progress})

    def image(self, token: str) -> bytes:
        with self.lock:
            r = self.con.execute("SELECT c.image_file FROM items i JOIN candidates c USING (candidate_id) "
                                 "WHERE i.token = ?", (token,)).fetchone()
        if r is None:
            raise Rejected("unknown image")
        return (self.img_dir / r["image_file"]).read_bytes()

    def _item(self, rid: str, token: str) -> sqlite3.Row:
        it = self.con.execute(
            "SELECT i.*, a.rater_id, a.session, a.face_id, c.slot FROM items i "
            "JOIN assignments a USING (assignment_id) JOIN candidates c USING (candidate_id) WHERE i.token = ?",
            (token,)).fetchone()
        if it is None or it["rater_id"] != rid:
            raise Rejected("token")
        return it

    def rate(self, key: str, token: str, answers: dict, rt_ms: int | None) -> None:
        with self.lock:
            r = self.rater(key)
            it = self._item(r["rater_id"], token)
            cur = self._current_block(r["rater_id"])
            if cur is None or cur["assignment_id"] != it["assignment_id"]:
                raise Rejected("not current block")
            need = [k for k, v in RUBRIC["items"].items() if r["role"] in v.get("roles", [r["role"]])]
            need += list(pafd.SD_SCALES) if it["slot"] in SD_SLOTS else []
            vals = {}
            for k in need:
                lo, hi = pafd.RANGES[k]
                v = answers.get(k)
                if not isinstance(v, int) or not lo <= v <= hi:
                    raise Rejected(f"{k}")
                vals[k] = v
            if set(answers) - set(need):
                raise Rejected("extra fields")
            rt_server = int((datetime.now(UTC) - datetime.fromisoformat(it["served_at"])).total_seconds() * 1000) \
                if it["served_at"] else None
            cols = ["assignment_id", "rater_id", "candidate_id", "session", *vals, "shown_pos", "rt_ms",
                    "rt_server_ms", "created_at"]
            row = [it["assignment_id"], r["rater_id"], it["candidate_id"], it["session"], *vals.values(),
                   it["pos"], rt_ms, rt_server, now()]
            try:
                self.con.execute(f"INSERT INTO ratings ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                                 row)
            except sqlite3.IntegrityError as e:
                raise Rejected("duplicate") from e

    def choose(self, key: str, block_token: str, best: list[str], worst: list[str], rt_ms: int | None) -> None:
        with self.lock:
            r = self.rater(key)
            it = self._item(r["rater_id"], block_token)
            aid = it["assignment_id"]
            toks = {x["token"]: x["candidate_id"] for x in self.con.execute(
                "SELECT token, candidate_id FROM items WHERE assignment_id = ?", (aid,))}
            n_rated = self.con.execute("SELECT COUNT(*) FROM ratings WHERE assignment_id = ?", (aid,)).fetchone()[0]
            if n_rated < len(toks):
                raise Rejected("ratings first")
            if (len(best) != N_BEST_WORST or len(worst) != N_BEST_WORST or len(set(best) | set(worst)) != 2 * N_BEST_WORST
                    or not set(best) | set(worst) <= set(toks)):
                raise Rejected("choice")
            try:
                self.con.execute(
                    "INSERT INTO choices (assignment_id, rater_id, face_id, session, kind, best, worst, rt_ms, "
                    "created_at) VALUES (?, ?, ?, ?, 'best_worst', ?, ?, ?, ?)",
                    (aid, r["rater_id"], it["face_id"], it["session"], json.dumps([toks[t] for t in best]),
                     json.dumps([toks[t] for t in worst]), rt_ms, now()))
            except sqlite3.IntegrityError as e:
                raise Rejected("duplicate") from e

    def pair(self, key: str, pair_token: str, choice: str, rt_ms: int | None) -> None:
        """쌍 비교 한 건. 일정 순서대로만 받는다 (건너뛰거나 같은 쌍을 다시 낼 수 없다)."""
        if choice not in ("left", "right"):
            raise Rejected("choice")
        with self.lock:
            r = self.rater(key)
            p = self.con.execute("SELECT p.*, a.rater_id, a.face_id, a.session FROM pair_plan p "
                                 "JOIN assignments a USING (assignment_id) WHERE p.token = ?",
                                 (pair_token,)).fetchone()
            if p is None or p["rater_id"] != r["rater_id"]:
                raise Rejected("token")
            t = self.next_task(key)
            if t.kind != "pair" or t.payload["pair_token"] != pair_token:
                raise Rejected("not current pair")
            self.con.execute(
                "INSERT INTO choices (assignment_id, rater_id, face_id, session, kind, left, right, choice, "
                "rt_ms, created_at, seq, repeat_of) VALUES (?, ?, ?, ?, 'pair', ?, ?, ?, ?, ?, ?, ?)",
                (p["assignment_id"], r["rater_id"], p["face_id"], p["session"], p["left"], p["right"], choice,
                 rt_ms, now(), p["seq"], p["repeat_of"]))

    def log(self, rid: str | None, kind: str, detail: str = "") -> None:
        with self.lock:
            self.con.execute("INSERT INTO events VALUES (?, ?, ?, ?)", (now(), rid, kind, detail))

    # ------------------------------------------------------------ 내보내기 (PAFD 표 형식)
    def export(self) -> dict[str, pd.DataFrame]:
        def q(sql: str) -> pd.DataFrame:
            with self.lock:
                return pd.read_sql_query(sql, self.con)

        out = {
            "candidates": q("SELECT candidate_id, face_id, slot, kind, image_sha256 FROM candidates"),
            "raters": q("SELECT rater_id, role, experience_band, consent_version FROM raters"),
            "assignments": q("SELECT rater_id, face_id, session, order_seed, block_no FROM assignments"),
            "ratings": q("SELECT * FROM ratings ORDER BY rater_id, session, created_at"),
            "choices": q("SELECT * FROM choices ORDER BY rater_id, session, kind, seq, created_at"),
        }
        for t in ("raters", "assignments", "ratings", "choices"):
            errs = pafd.validate(t, out[t])
            if errs:
                raise ValueError(errs)
        return out

    def access_keys(self) -> dict[str, str]:
        """평가자에게 따로 전달할 접속 키 (연구 담당자만 본다. 저장소에 남기지 않는다)."""
        with self.lock:
            return {r["rater_id"]: r["access_key"] for r in self.con.execute("SELECT * FROM raters")}
