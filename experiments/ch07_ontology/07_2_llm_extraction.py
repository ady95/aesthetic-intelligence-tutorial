"""07-2 LLM 기반 미적 지식 추출: 온톨로지 어휘로 규칙 초안을 받아 안정성·합의·재현율·인용 실재성을 잰다.

LLM 3종(두 회사)에 같은 지시를 10회씩 보내 눈썹 디자인 규칙을 온톨로지 v0.1의 어휘(특성 id, 수준, 인상 용어)로만
쓰게 한다. 규칙은 "조건 집합 → 권고 하나"인 원자로 쪼개 비교한다.

- 안정성: 같은 모델 10회 사이 원자 집합의 Jaccard, 과반(6회 이상)에 나온 안정 원자의 비율
- 합의: 모델 간 안정 원자 집합의 Jaccard, 같은 조건·같은 특성에 반대 방향인 모순 원자
- 재현율: 04-4 현장 원칙에서 온 v0.1 규칙(기준 원자)이 초안에 나온 비율
- 인용: 문헌이라고 밝힌 출처를 Crossref 서지 검색으로 대조 (제목 유사도 0.85 이상, 연도 ±1)
- 확신도: 원자별 자기 확신도(1~5) 평균과 출현 빈도의 순위상관

텍스트만 보낸다(이미지·고객 정보 없음). DeepSeek 서버는 미국 밖에 있다.

    uv run python experiments/ch07_ontology/07_2_llm_extraction.py            # 수집 + 분석
    uv run python experiments/ch07_ontology/07_2_llm_extraction.py --pilot    # 모델마다 1회
    uv run python experiments/ch07_ontology/07_2_llm_extraction.py --analyze results/<폴더>
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import itertools
import json
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import ontology as on
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.vlm import (
    ask_chat_with_images,
    ask_with_images,
    make_client,
    make_deepseek_client,
)

MODELS = {"gpt-6.1-terra": "openai", "gpt-6.1-sol": "openai", "deepseek-v4-pro": "deepseek"}
RUNS = 10
MAX_RULES = 20
STABLE_MIN = 6  # 10회 중 과반
N_SPLIT = 200
HALF_MIN = 3  # 절반(5회) 중 과반
CROSSREF = "https://api.crossref.org/works"
UA = "aesthetic-intel-research/0.1 (book example code)"  # 연락처를 넣지 않는다
TITLE_SIM, YEAR_TOL = 0.85, 1
HYPOTHESES = {
    "H2-1": "세 모델 모두, 10회 중 6회 이상 나온 안정 원자가 한 번이라도 나온 원자의 절반 미만이다",
    "H2-2": "세 모델 모두, 04-4 현장 원칙에서 온 기준 원자의 70% 이상을 10회 중 한 번 이상 낸다",
    "H2-3": "서로 다른 모델 쌍의 안정 원자 집합 Jaccard가 모두 0.5 미만이다",
    "H2-4": "문헌이라고 밝힌 인용 중 Crossref로 확인되는 것이 절반 미만이다 (세 모델 합계)",
    "H2-5": "원자별 자기 확신도 평균과 출현 빈도(10회 중)의 순위상관이 세 모델 모두 0.3 이상이다",
}
# 04-4 현장 원칙 → v0.1 규칙 (기준 원자). 3선 기준·이목구비 규칙은 원자 표현이 달라 제외
REFERENCE_RULES = ["R_TAIL_HEIGHT", "R_ARCH_MODERATE", "R_ROUND_FACE", "R_LONG_FACE", "R_ANGULAR_FACE",
                   "R_LIGHT_COMPLEXION", "R_HEAD_GRADIENT"]


# ---------------------------------------------------------------- 어휘와 프롬프트
def vocab(onto: dict) -> dict:
    feats = onto["features"]
    cond = [f for f in feats if f["kind"] in ("face", "context") or
            (f["kind"] == "brow_measured" and f["status"] != "unmeasurable")]
    rec = [f for f in feats if f["kind"] in ("design", "brow_measured")]
    levels = sorted({lv for f in feats for lv in f.get("levels", [])})
    impressions = [t for t in onto["terms"] if t["category"] in ("impression",)]
    return {"cond": cond, "rec": rec, "levels": levels, "impressions": impressions}


def schema(v: dict) -> dict:
    s = {"type": "string"}
    return {
        "type": "object", "additionalProperties": False, "required": ["rules"],
        "properties": {"rules": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["statement", "if", "then", "because", "source", "confidence"],
            "properties": {
                "statement": s,
                "if": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["feature", "level"],
                    "properties": {"feature": {"type": "string", "enum": [f["id"] for f in v["cond"]]},
                                   "level": {"type": "string", "enum": ["high", "low"]}}}},
                "then": {"type": "array", "minItems": 1, "items": {
                    "type": "object", "additionalProperties": False, "required": ["feature", "kind", "levels"],
                    "properties": {"feature": {"type": "string", "enum": [f["id"] for f in v["rec"]]},
                                   "kind": {"type": "string",
                                            "enum": ["increase", "decrease", "moderate", "prefer", "avoid"]},
                                   "levels": {"type": "array", "items": {"type": "string", "enum": v["levels"]}}}}},
                "because": {"type": "array", "items": {"type": "string", "enum": [t["id"] for t in v["impressions"]]}},
                "source": {"type": "object", "additionalProperties": False,
                           "required": ["kind", "authors", "year", "title", "venue"],
                           "properties": {"kind": {"type": "string", "enum": ["literature", "field_practice", "none"]},
                                          "authors": s, "year": {"type": "integer"}, "title": s, "venue": s}},
                "confidence": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
            }}}},
    }


def prompt(v: dict) -> str:
    def lines(fs):
        out = []
        for f in fs:
            extra = f" 수준: {', '.join(f['levels'])}" if f.get("levels") else ""
            out.append(f"- {f['id']}: {f['ko']} ({f['unit']}){extra}")
        return "\n".join(out)

    terms = "\n".join(f"- {t['id']}: {t['ko']}" for t in v["impressions"])
    return f"""당신은 눈썹 반영구 시술의 디자인 지식을 정리하는 연구 보조입니다.
시술 전문가들이 일반적으로 쓰는 "얼굴·고객 조건에 따라 어떤 눈썹 디자인이 어울리는가"에 대한 규칙을 최대 {MAX_RULES}개 정리하세요.

규칙은 아래 어휘만으로 씁니다.
조건(if)에 쓸 특성. level은 high(기준 집단보다 뚜렷이 큼) 또는 low(뚜렷이 작음)입니다. 조건이 없으면 빈 배열(모든 얼굴에 적용).
{lines(v["cond"])}

권고(then)에 쓸 특성. kind는 increase(높인다), decrease(낮춘다), moderate(너무 높지도 낮지도 않게),
prefer(levels 중 하나를 고른다), avoid(levels를 피한다)입니다. prefer·avoid가 아니면 levels는 빈 배열입니다.
{lines(v["rec"])}

because에 쓸 인상 용어:
{terms}

출처(source): 학술 문헌에 근거하면 kind=literature와 저자·연도·제목·학술지를 정확히 적습니다.
확인할 수 없는 문헌을 지어내지 마십시오. 현장 관행이면 kind=field_practice, 모르면 none으로 하고 나머지 칸은 빈 문자열과 0으로 둡니다.
confidence는 이 규칙이 전문가 사이에서 널리 받아들여진다고 보는 정도입니다(1 낮음 ~ 5 높음).
statement는 규칙을 사람이 읽는 한국어 문장 하나로 씁니다(예: "얼굴이 긴 편이면 일자에 가까운 눈썹을 고른다").
규칙의 내용은 반드시 if와 then 칸에 구조로 적습니다. then에는 권고를 하나 이상 넣습니다.
하나의 규칙에는 가능한 한 하나의 권고만 담습니다. 서로 모순되는 규칙을 함께 내지 마십시오."""


def prompt_sha(v: dict) -> str:
    return hashlib.sha256((prompt(v) + json.dumps(schema(v), sort_keys=True)).encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- 수집
def call(model: str, p: str, sch: dict, clients: dict):
    if MODELS[model] == "deepseek":
        return ask_chat_with_images(p, [], model=model, client=clients["deepseek"], schema=sch,
                                    schema_name="rules", max_tokens=64000)
    return ask_with_images(p, [], model=model, client=clients["openai"], schema=sch, schema_name="rules")


def collect(run_dir: Path, v: dict, runs: int, workers: int) -> None:
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        done = {(d["model"], d["run"]) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if d["ok"]}
    jobs = [(m, r) for r in range(runs) for m in MODELS if (m, r) not in done]
    clients = {"openai": make_client(), "deepseek": make_deepseek_client()}
    p, sch, lock = prompt(v), schema(v), threading.Lock()
    print(f"호출 {len(jobs)}건", flush=True)

    def one(m: str, r: int) -> dict:
        rec = {"model": m, "run": r}
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                res = call(m, p, sch, clients)
                json.loads(res.text)["rules"]
                rec.update(ok=True, text=res.text, model_id=res.model, input_tokens=res.input_tokens,
                           output_tokens=res.output_tokens, reasoning_tokens=res.reasoning_tokens,
                           latency_ms=res.latency_ms)
                return rec
            except Exception as e:  # noqa: BLE001
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        return rec

    with ThreadPoolExecutor(workers) as ex, log.open("a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(one, m, r) for m, r in jobs]):
            rec = fu.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            print(f"{rec['model']} run{rec['run']} ok={rec['ok']} {rec.get('error', '')}", flush=True)


# ---------------------------------------------------------------- 원자화
def atoms_of(rule: dict) -> list[tuple]:
    """규칙 → (조건 집합, 권고 특성, 방향) 원자들. prefer/avoid는 수준마다 하나의 원자."""
    cond = tuple(sorted((c["feature"], c["level"]) for c in rule["if"]))
    out = []
    for t in rule["then"]:
        if t["kind"] in ("prefer", "avoid"):
            for lv in t["levels"]:
                out.append((cond, t["feature"], ("+" if t["kind"] == "prefer" else "-") + lv))
        else:
            out.append((cond, t["feature"], {"increase": "+", "decrease": "-", "moderate": "~"}[t["kind"]]))
    return out


def reference_atoms(onto: dict) -> set[tuple]:
    """v0.1 규칙을 같은 원자 형식으로 (z 조건 → high/low, band → ~)."""
    out = set()
    for r in onto["rules"]:
        if r["id"] not in REFERENCE_RULES:
            continue
        cond = tuple(sorted((c["feature"], "high" if c["op"] == ">=" else "low") for c in r["if"]))
        for t in r["then"]:
            if t["kind"] in ("prefer", "avoid"):
                for lv in t["levels"]:
                    out.add((cond, t["feature"], ("+" if t["kind"] == "prefer" else "-") + lv))
            elif t["kind"] in ("increase", "decrease"):
                out.add((cond, t["feature"], "+" if t["kind"] == "increase" else "-"))
            elif t["kind"] == "band":
                out.add((cond, t["feature"], "~"))
    return out


def opposite(a: str, b: str) -> bool:
    if {a, b} == {"+", "-"}:
        return True
    return len(a) > 1 and len(b) > 1 and a[1:] == b[1:] and a[0] != b[0]


def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    best = {}
    for d in raw:
        if d["ok"] or (d["model"], d["run"]) not in best:
            best[(d["model"], d["run"])] = d
    rows = []
    for (m, r), d in best.items():
        if not d["ok"]:
            continue
        for k, rule in enumerate(json.loads(d["text"])["rules"]):
            for a in atoms_of(rule):
                rows.append({"model": m, "run": r, "rule_no": k, "cond": json.dumps(a[0]), "feature": a[1],
                             "dir": a[2], "confidence": rule["confidence"], "source_kind": rule["source"]["kind"],
                             "statement": rule["statement"]})
    return pd.DataFrame(rows), pd.DataFrame(raw)


def atom_key(df: pd.DataFrame) -> pd.Series:
    return df.cond + "|" + df.feature + "|" + df.dir


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else np.nan


# ---------------------------------------------------------------- 인용 대조
def crossref_lookup(src: dict, cache: dict) -> dict:
    q = " ".join(x for x in (src["title"], src["authors"], str(src["year"] or "")) if x).strip()
    if not q:
        return {"query": q, "status": "empty"}
    if q in cache:
        return cache[q]
    url = f"{CROSSREF}?rows=3&query.bibliographic={urllib.parse.quote(q)}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            items = json.loads(r.read().decode("utf-8"))["message"]["items"]
    except Exception as e:  # noqa: BLE001
        return {"query": q, "status": f"error {type(e).__name__}"}
    best = {"query": q, "status": "not_found", "sim": 0.0}
    norm = lambda s: re.sub(r"[^0-9a-z가-힣]+", " ", s.lower()).strip()
    for it in items:
        title = (it.get("title") or [""])[0]
        year = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        sim = difflib.SequenceMatcher(None, norm(src["title"]), norm(title)).ratio()
        if sim > best["sim"]:
            ok_year = year is not None and src["year"] and abs(int(year) - int(src["year"])) <= YEAR_TOL
            best = {"query": q, "sim": sim, "found_title": title, "found_year": year, "doi": it.get("DOI"),
                    "status": "verified" if sim >= TITLE_SIM and ok_year else "not_found"}
    cache[q] = best
    time.sleep(0.5)
    return best


def citations(run_dir: Path, raw: pd.DataFrame) -> pd.DataFrame:
    cache_path = run_dir / "crossref_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    rows = []
    for _, d in raw[raw.ok].iterrows():
        for k, rule in enumerate(json.loads(d.text)["rules"]):
            src = rule["source"]
            if src["kind"] != "literature":
                continue
            rows.append({"model": d.model, "run": d.run, "rule_no": k, **src, **crossref_lookup(src, cache)})
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 분석
def analyze(run_dir: Path, onto: dict) -> dict:
    a, raw = load(run_dir)
    a["key"] = atom_key(a)
    a.to_csv(run_dir / "atoms.csv", index=False, encoding="utf-8-sig")
    ref = {json.dumps(c) + "|" + f + "|" + d for c, f, d in reference_atoms(onto)}
    models = list(MODELS)
    per_model, stable, freq_tables = {}, {}, {}
    rng = np.random.default_rng(SEED)
    for m in models:
        d = a[a.model == m]
        runs = sorted(d.run.unique())
        sets = [set(d[d.run == r].key) for r in runs]
        freq = d.groupby("key").run.nunique()
        conf = d.groupby("key").confidence.mean()
        freq_tables[m] = pd.DataFrame({"freq": freq, "conf": conf})
        st = set(freq[freq >= STABLE_MIN].index)
        stable[m] = st
        pj = [jaccard(x, y) for x, y in itertools.combinations(sets, 2)]
        # 안정 집합의 재현성: 10회를 5회씩 둘로 나눠(무작위 200가지) 각 절반에서 5회 중 3회 이상 나온 원자 집합의
        # Jaccard를 본다. (반복을 복원 추출하는 부트스트랩은 같은 반복이 겹쳐 뽑혀 출현 빈도가 부풀어 쓰지 않는다)
        halves = []
        for _ in range(N_SPLIT):
            pick = rng.permutation(len(sets))
            hs = []
            for part in (pick[: len(sets) // 2], pick[len(sets) // 2:]):
                cnt: dict[str, int] = {}
                for i in part:
                    for k in sets[i]:
                        cnt[k] = cnt.get(k, 0) + 1
                hs.append({k for k, c in cnt.items() if c >= HALF_MIN})
            halves.append(jaccard(*hs))
        rules_per_run = d.groupby("run").rule_no.nunique()
        contra = 0
        for r in runs:
            x = d[d.run == r]
            for (c, f), g in x.groupby(["cond", "feature"]):
                dirs = list(g.dir.unique())
                contra += sum(opposite(p, q) for p, q in itertools.combinations(dirs, 2))
        rho = stats.spearmanr(conf, freq).statistic if len(freq) > 2 else np.nan
        per_model[m] = {
            "runs_ok": len(runs), "rules_per_run_mean": float(rules_per_run.mean()),
            "atoms_per_run_mean": float(np.mean([len(s) for s in sets])), "unique_atoms": len(freq),
            "stable_atoms": len(st), "stable_share": float(len(st) / len(freq)) if len(freq) else np.nan,
            "stable_share_by_threshold": {f">={t}": float((freq >= t).mean()) for t in (5, 6, 7, 8)},
            "half_split_jaccard": {"mean": float(np.mean(halves)),
                                   "p2.5_p97.5": [float(np.quantile(halves, 0.025)), float(np.quantile(halves, 0.975))]},
            "pairwise_jaccard_mean": float(np.mean(pj)),
            "pairwise_jaccard_range": [float(np.min(pj)), float(np.max(pj))],
            "within_run_contradictions": int(contra),
            "ref_recall_any": float(np.mean([k in freq.index for k in ref])),
            "ref_recall_stable": float(np.mean([k in st for k in ref])),
            "conf_freq_rho": float(rho),
            "source_kind": d.drop_duplicates(["run", "rule_no"]).source_kind.value_counts().to_dict(),
            "no_condition_atoms_share": float((d.cond == "[]").mean()),
        }
    cross = []
    for x, y in itertools.combinations(models, 2):
        shared_keys = {k.rsplit("|", 1)[0] for k in stable[x]} & {k.rsplit("|", 1)[0] for k in stable[y]}
        opp = 0
        for ck in shared_keys:
            dx = {k.rsplit("|", 1)[1] for k in stable[x] if k.rsplit("|", 1)[0] == ck}
            dy = {k.rsplit("|", 1)[1] for k in stable[y] if k.rsplit("|", 1)[0] == ck}
            opp += sum(opposite(p, q) for p in dx for q in dy)
        cross.append({"a": x, "b": y, "jaccard_stable": jaccard(stable[x], stable[y]),
                      "shared_stable": len(stable[x] & stable[y]), "opposite_pairs": opp,
                      "jaccard_any": jaccard(set(freq_tables[x].index), set(freq_tables[y].index))})
    cross = pd.DataFrame(cross)
    all_stable = set.union(*stable.values())
    consensus = set.intersection(*stable.values())
    novel = sorted(k for k in all_stable if k not in ref)
    cit = citations(run_dir, raw)
    cit.to_csv(run_dir / "citations.csv", index=False, encoding="utf-8-sig")
    cit_sum = (cit.groupby("model").status.value_counts().unstack(fill_value=0).to_dict("index")
               if len(cit) else {})
    uniq = cit.drop_duplicates("query") if len(cit) else cit
    for m, t in freq_tables.items():
        t.to_csv(run_dir / f"freq_{m}.csv", encoding="utf-8-sig")
    cross.to_csv(run_dir / "cross_model.csv", index=False, encoding="utf-8-sig")
    calls = raw[raw.ok]
    summary = {
        "per_model": per_model, "cross_model": cross.to_dict("records"),
        "reference_atoms": sorted(ref), "consensus_stable": sorted(consensus),
        "union_stable": len(all_stable), "novel_stable": novel,
        "citations": {"by_model": cit_sum, "total": len(cit), "unique": len(uniq),
                      "verified_total": int((cit.status == "verified").sum()) if len(cit) else 0,
                      "verified_unique": int((uniq.status == "verified").sum()) if len(uniq) else 0},
        "calls": {"ok": int(raw.ok.sum()), "records": len(raw),
                  "model_ids": calls.model_id.value_counts().to_dict(),
                  "tokens": calls.groupby("model")[["input_tokens", "output_tokens", "reasoning_tokens"]]
                  .median().to_dict("index"),
                  "latency_s": (calls.groupby("model").latency_ms.median() / 1000).to_dict()},
        "verdict_inputs": {
            "H2-1": {m: per_model[m]["stable_share"] for m in models},
            "H2-2": {m: per_model[m]["ref_recall_any"] for m in models},
            "H2-3": cross.set_index(["a", "b"]).jaccard_stable.to_dict() if len(cross) else {},
            "H2-4": [int((uniq.status == "verified").sum()) if len(uniq) else 0, len(uniq)],
            "H2-5": {m: per_model[m]["conf_freq_rho"] for m in models},
        },
        "hypotheses": HYPOTHESES,
    }
    summary["verdict_inputs"]["H2-3"] = {f"{k[0]}|{k[1]}": v for k, v in summary["verdict_inputs"]["H2-3"].items()}
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    onto = on.load()
    v = vocab(onto)
    if args.analyze:
        finish_run(args.analyze, analyze(args.analyze, onto))
        return
    runs = 1 if args.pilot else RUNS
    run_dir = args.resume or start_run(
        "07_2_llm_extraction" + ("_pilot" if args.pilot else ""),
        models={"llm": MODELS, "prompt_sha256": prompt_sha(v), "structured_output": "json_schema strict",
                "reasoning_effort": "server default", "ontology": f"v{onto['version']}"},
        data={"vocab": {"cond": len(v["cond"]), "rec": len(v["rec"]), "levels": len(v["levels"]),
                        "impressions": len(v["impressions"])}, "inputs": "text only"},
        params={"runs": runs, "max_rules": MAX_RULES, "stable_min": STABLE_MIN, "title_sim": TITLE_SIM,
                "year_tol": YEAR_TOL, "reference_rules": REFERENCE_RULES, "crossref": CROSSREF,
                "hypotheses": HYPOTHESES})
    (run_dir / "prompt.txt").write_text(prompt(v), encoding="utf-8")
    collect(run_dir, v, runs, args.workers)
    if not args.pilot:
        finish_run(run_dir, analyze(run_dir, onto))
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
