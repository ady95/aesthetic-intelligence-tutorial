"""04-3 절대 평가와 상대 평가 비교: 쌍 비교(Pairwise)·목록 순위(Listwise) vs 점수(Absolute).

같은 얼굴 안의 12조건(03-4 렌더 11장 + 원본)을 대상으로 한다.
- 쌍 비교: 얼굴마다 66쌍 × 제시 순서 2가지(AB, BA) = 264회 / 모델
- 목록 순위: 얼굴마다 12장을 한 번에 보여 주고 순위를 받는다. 제시 순서를 바꿔 3회 / 모델
- 절대 평가: 04-2의 같은 모델 결과(3회)를 그대로 쓴다

    uv run python experiments/ch04_vlm/04_3_relative_eval.py --batch data/renders/03_4_<ID> \
        --measured results/<03-4 분석>/renders.csv --abs results/<04-2 폴더>
    uv run python experiments/ch04_vlm/04_3_relative_eval.py --measured ... --abs ... --analyze results/<04-3 폴더>
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import brow_eval as be
from aesthetic_intel.brow_eval_stats import ATTR_MEASURE
from aesthetic_intel.pairwise import bradley_terry, circular_triads
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import bootstrap_ci
from aesthetic_intel.vlm import ask_with_images, make_client

MODELS = ["gpt-6.1-terra", "gpt-6.1-sol"]
CONDS = ["before", "base", "thickness_low", "thickness_high", "length_low", "length_high",
         "archHeight_low", "archHeight_high", "angle_low", "angle_high", "density_low", "density_high"]
LIST_SHUFFLES = 3
DETAIL = "high"
PRICES = {"gpt-6.1-terra": (1.00, 5.00), "gpt-6.1-sol": (2.00, 10.00)}  # 04-2와 같은 기준(2026-12-03)
SHAPE_PARAMS = ["thickness", "length", "archHeight", "angle"]
PARAM_COMPARE = {"thickness": "thicker", "length": "longer", "archHeight": "higher_arch",
                 "angle": "tail_more_up", "density": "denser"}
LABELS = [chr(65 + i) for i in range(len(CONDS))]


# ---------------------------------------------------------------- 수집
def _faces(batch: Path) -> list[str]:
    return json.loads((batch / "manifest.json").read_text(encoding="utf-8"))["faces"]


def pair_jobs(batch: Path, models: list[str]) -> list[dict]:
    jobs = []
    for m in models:
        for f in _faces(batch):
            for a, b in combinations(CONDS, 2):
                jobs += [{"kind": "pair", "model": m, "face": f, "first": x, "second": y}
                         for x, y in ((a, b), (b, a))]
    return jobs


def list_jobs(batch: Path, models: list[str]) -> list[dict]:
    jobs = []
    for m in models:
        for fi, f in enumerate(_faces(batch)):
            for s in range(LIST_SHUFFLES):
                order = list(np.random.default_rng(1000 * fi + s).permutation(CONDS))
                jobs.append({"kind": "list", "model": m, "face": f, "shuffle": s, "order": order})
    return jobs


def _key(j: dict) -> tuple:
    return (j["kind"], j["model"], j["face"], j.get("first"), j.get("second"), j.get("shuffle"))


def collect(run_dir: Path, batch: Path, models: list[str], workers: int) -> None:
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        done = {_key(d) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines())
                if d["ok"]}
    # 목록(이미지 12장, 오래 걸림)을 먼저 보내고 쌍 비교를 섞어 보낸다
    todo = [j for j in list_jobs(batch, models) + pair_jobs(batch, models) if _key(j) not in done]
    print(f"호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_client(), threading.Lock()
    img = lambda f, c: batch / f"{f}_{c}.png"

    def one(j: dict) -> dict:
        rec = dict(j)
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                if j["kind"] == "pair":
                    r = ask_with_images(be.PAIR_PROMPT, [img(j["face"], j["first"]),
                                                         img(j["face"], j["second"])],
                                        model=j["model"], client=client, detail=DETAIL,
                                        schema=be.PAIR_SCHEMA, schema_name="brow_pair",
                                        labels=["이미지 A", "이미지 B"])
                    be.parse_pair(r.text)
                else:
                    r = ask_with_images(be.list_prompt(LABELS),
                                        [img(j["face"], c) for c in j["order"]],
                                        model=j["model"], client=client, detail=DETAIL,
                                        schema=be.list_schema(LABELS), schema_name="brow_list",
                                        labels=[f"이미지 {x}" for x in LABELS])
                    be.parse_list(r.text, LABELS)
                rec.update(ok=True, text=r.text, model_id=r.model, input_tokens=r.input_tokens,
                           output_tokens=r.output_tokens, reasoning_tokens=r.reasoning_tokens,
                           latency_ms=r.latency_ms)
                return rec
            except Exception as e:  # noqa: BLE001 — 실패도 기록하고 한 번 재시도
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        return rec

    with ThreadPoolExecutor(workers) as ex, log.open("a", encoding="utf-8") as fh:
        futs = [ex.submit(one, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            rec = fu.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if i % 50 == 0 or not rec["ok"]:
                print(f"{i}/{len(todo)} {rec['kind']} {rec['model']} ok={rec['ok']} "
                      f"{rec.get('error', '')}", flush=True)


# ---------------------------------------------------------------- 분석
def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = pd.DataFrame(raw)
    best = {}
    for d in raw:
        if d["ok"] or _key(d) not in best:
            best[_key(d)] = d
    pairs, lists = [], []
    for d in best.values():
        if not d["ok"]:
            continue
        if d["kind"] == "pair":
            p = be.parse_pair(d["text"])
            pick = lambda v: {"A": d["first"], "B": d["second"]}.get(v, "same")  # noqa: B023
            row = {"model": d["model"], "face": d["face"], "first": d["first"], "second": d["second"],
                   "winner": pick(p["better_fit"]), "chose_first": p["better_fit"] == "A",
                   "confidence": p["confidence"]}
            row.update({f"cmp_{k}": pick(v) for k, v in p["compare"].items()})
            pairs.append(row)
        else:
            ranking = be.parse_list(d["text"], LABELS)
            pos = {c: i for i, c in enumerate(d["order"])}
            for rank, lab in enumerate(ranking, 1):
                c = d["order"][LABELS.index(lab)]
                lists.append({"model": d["model"], "face": d["face"], "shuffle": d["shuffle"],
                              "condition": c, "rank": rank, "shown_pos": pos[c] + 1})
    return pd.DataFrame(pairs), pd.DataFrame(lists), calls


def bt_scores(pairs: pd.DataFrame, half: str | None = None) -> pd.DataFrame:
    """얼굴별 Bradley-Terry 로그 강도. half="fwd"|"rev"면 제시 순서 한쪽만 쓴다."""
    idx = {c: i for i, c in enumerate(CONDS)}
    out = []
    for (m, f), g in pairs.groupby(["model", "face"]):
        if half is not None:
            fwd = g.first.map(idx) < g.second.map(idx)
            g = g[fwd] if half == "fwd" else g[~fwd]
        w = np.zeros((len(CONDS), len(CONDS)))
        for r in g.itertuples():
            loser = r.second if r.winner == r.first else r.first
            w[idx[r.winner], idx[loser]] += 1
        for c, s in zip(CONDS, bradley_terry(w), strict=True):
            out.append({"model": m, "face": f, "condition": c, "bt": s})
    return pd.DataFrame(out)


def _within(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] - df.groupby(["model", "face"])[col].transform("mean")


def _pooled_rho(a: np.ndarray, b: np.ndarray) -> dict:
    return {"rho": float(stats.spearmanr(a, b).statistic),
            "ci": bootstrap_ci(lambda x, y: stats.spearmanr(x, y).statistic, a, b), "n": len(a)}


def position_bias(pairs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m, g in pairs.groupby("model"):
        x = g.chose_first.to_numpy().astype(float)
        key = g.apply(lambda r: (r.face, *sorted([r.first, r.second])), axis=1)
        both = g.assign(k=key).groupby("k").winner.agg(list)
        both = both[both.map(len) == 2]
        consistent = both.map(lambda w: w[0] == w[1]).to_numpy().astype(float)
        out.append({"model": m, "n_calls": len(g), "chose_first": x.mean(),
                    "ci": bootstrap_ci(np.mean, x), "n_pairs": len(both),
                    "order_consistent": consistent.mean(), "consistent_ci": bootstrap_ci(np.mean, consistent),
                    "conf_dist": g.confidence.value_counts().sort_index().to_dict()})
    return pd.DataFrame(out)


def attr_position(pairs: pd.DataFrame) -> pd.DataFrame:
    """비교 항목별: same 비율, 첫째 선택 비율(same 제외), 두 순서 일관성."""
    out = []
    for m, g in pairs.groupby("model"):
        for k in be.COMPARE:
            col = g[f"cmp_{k}"]
            nz = col != "same"
            out.append({"model": m, "item": k, "same_pct": float((~nz).mean() * 100),
                        "chose_first_pct": float((col[nz] == g.first[nz]).mean() * 100)})
    return pd.DataFrame(out)


def perception_ofat(pairs: pd.DataFrame) -> pd.DataFrame:
    """파라미터 낮음 vs 높음 쌍에서 해당 속성 비교가 높음 조건을 골랐는가."""
    out = []
    for m, g in pairs.groupby("model"):
        for p, k in PARAM_COMPARE.items():
            lo, hi = f"{p}_low", f"{p}_high"
            sub = g[((g.first == lo) & (g.second == hi)) | ((g.first == hi) & (g.second == lo))]
            ans = sub[f"cmp_{k}"]
            per_face = sub.assign(ok=ans == hi).groupby("face").ok.agg(["sum", "count"])
            out.append({"model": m, "param": p, "calls": len(sub), "correct": int((ans == hi).sum()),
                        "same": int((ans == "same").sum()), "wrong": int((ans == lo).sum()),
                        "faces_both_orders": int((per_face["sum"] == per_face["count"]).sum())})
    return pd.DataFrame(out)


def perception_all(pairs: pd.DataFrame, measured: pd.DataFrame) -> pd.DataFrame:
    """렌더끼리의 모든 쌍: 속성 비교 답과 03-4 측정값 차이 부호의 일치율 (차이 크기 상·하 절반)."""
    m = measured.set_index(["face", "condition"])
    rows = []
    for k, attr in be.COMPARE_ATTR.items():
        if attr not in ATTR_MEASURE:
            continue
        col, sign = ATTR_MEASURE[attr]
        sub = pairs[(pairs.first != "before") & (pairs.second != "before")]
        a = sign * m.loc[list(zip(sub.face, sub.first, strict=True)), col].to_numpy()
        b = sign * m.loc[list(zip(sub.face, sub.second, strict=True)), col].to_numpy()
        diff = a - b  # 양수면 first가 더 큼
        truth = np.where(diff > 0, sub.first, sub.second)
        ans = sub[f"cmp_{k}"].to_numpy()
        big = np.abs(diff) >= np.median(np.abs(diff))
        for mdl in sub.model.unique():
            sel = (sub.model == mdl).to_numpy()
            for name, mask in (("all", sel), ("large_diff", sel & big), ("small_diff", sel & ~big)):
                nz = mask & (ans != "same")
                rows.append({"model": mdl, "item": k, "subset": name, "n": int(mask.sum()),
                             "same_pct": float((ans[mask] == "same").mean() * 100),
                             "acc_non_same": float((ans[nz] == truth[nz]).mean())})
    return pd.DataFrame(rows)


def reliability(pairs: pd.DataFrame, absolute: pd.DataFrame) -> pd.DataFrame:
    """같은 얼굴 안 순위의 재현성: 쌍 비교(정순 vs 역순 BT) vs 절대 평가(1회차 vs 2회차)."""
    fwd, rev = bt_scores(pairs, "fwd"), bt_scores(pairs, "rev")
    j = fwd.merge(rev, on=["model", "face", "condition"], suffixes=("_f", "_r"))
    j["wf"], j["wr"] = _within(j, "bt_f"), _within(j, "bt_r")
    out = []
    for m, g in j.groupby("model"):
        out.append({"model": m, "method": "pairwise (fwd vs rev)",
                    **_pooled_rho(g.wf.to_numpy(), g.wr.to_numpy())})
    a = absolute[absolute.model_key.isin(pairs.model.unique())]
    p = a.pivot_table(index=["model_key", "face", "condition"], columns="rep", values="fit").reset_index()
    p = p.rename(columns={"model_key": "model"})
    for r in (0, 1):
        p[f"w{r}"] = _within(p, r)
    for m, g in p.groupby("model"):
        out.append({"model": m, "method": "absolute (rep0 vs rep1)",
                    **_pooled_rho(g.w0.to_numpy(), g.w1.to_numpy())})
    return pd.DataFrame(out)


def decisiveness(pairs: pd.DataFrame, absolute: pd.DataFrame) -> pd.DataFrame:
    """같은 얼굴 안 조건 쌍(264쌍)을 두 번의 독립 측정이 모두 같은 방향으로 가렸는가.

    절대 평가는 1회차·2회차 점수 비교(동점이면 가리지 못함), 쌍 비교는 정순·역순 선택 비교.
    순위상관은 동점이 많으면 높게 나올 수 있어 이 지표를 함께 본다.
    """
    out = []
    for m in pairs.model.unique():
        g = absolute[absolute.model_key == m].pivot_table(
            index=["face", "condition"], columns="rep", values="fit")
        tot = tie = dec = cons = 0
        for f in g.index.get_level_values(0).unique():
            x = g.loc[f]
            for c1, c2 in combinations(x.index, 2):
                d0 = np.sign(x.loc[c1, 0] - x.loc[c2, 0])
                d1 = np.sign(x.loc[c1, 1] - x.loc[c2, 1])
                tot += 1
                tie += d0 == 0
                if d0 != 0 and d1 != 0:
                    dec += 1
                    cons += d0 == d1
        pp = pairs[pairs.model == m]
        key = pp.apply(lambda r: (r.face, *sorted([r.first, r.second])), axis=1)
        w = pp.assign(k=key).groupby("k").winner.agg(list)
        same = float(w.map(lambda v: v[0] == v[1]).mean())
        out.append({"model": m, "pairs": tot, "abs_single_tie": tie / tot,
                    "abs_both_decided": dec / tot, "abs_consistent_given_decided": cons / max(dec, 1),
                    "abs_decided_and_consistent": cons / tot, "pair_decided_and_consistent": same})
    return pd.DataFrame(out)


def triads(pairs: pd.DataFrame) -> pd.DataFrame:
    idx = {c: i for i, c in enumerate(CONDS)}
    out = []
    for (m, f), g in pairs.groupby(["model", "face"]):
        for half in ("fwd", "rev"):
            fw = g.first.map(idx) < g.second.map(idx)
            h = g[fw] if half == "fwd" else g[~fw]
            pref = np.zeros((len(CONDS), len(CONDS)), dtype=int)
            for r in h.itertuples():
                loser = r.second if r.winner == r.first else r.first
                pref[idx[r.winner], idx[loser]] = 1
            d, dmax, zeta = circular_triads(pref)
            out.append({"model": m, "face": f, "half": half, "triads": d, "max": dmax, "zeta": zeta})
    return pd.DataFrame(out)


def agreements(pairs: pd.DataFrame, lists: pd.DataFrame, absolute: pd.DataFrame) -> dict:
    bt = bt_scores(pairs)
    bt["w"] = _within(bt, "bt")
    res = {}
    # 두 모델 사이 (같은 얼굴 안)
    piv = bt.pivot_table(index=["face", "condition"], columns="model", values="w")
    if len(MODELS) == 2 and all(m in piv for m in MODELS):
        res["models_pairwise"] = _pooled_rho(piv[MODELS[0]].to_numpy(), piv[MODELS[1]].to_numpy())
    a = absolute[absolute.model_key.isin(MODELS)].groupby(["model_key", "face", "condition"]).fit.mean()
    a = a.reset_index().rename(columns={"model_key": "model"})
    a["w"] = _within(a, "fit")
    pa = a.pivot_table(index=["face", "condition"], columns="model", values="w")
    res["models_absolute"] = _pooled_rho(pa[MODELS[0]].to_numpy(), pa[MODELS[1]].to_numpy())
    lm = lists.groupby(["model", "face", "condition"])["rank"].mean().reset_index()
    lm["w"] = -_within(lm, "rank")  # 순위가 작을수록 선호 → 부호 반전
    pl = lm.pivot_table(index=["face", "condition"], columns="model", values="w")
    res["models_listwise"] = _pooled_rho(pl[MODELS[0]].to_numpy(), pl[MODELS[1]].to_numpy())
    # 방식 사이 (모델별)
    for m in MODELS:
        x = bt[bt.model == m].set_index(["face", "condition"]).w
        y = a[a.model == m].set_index(["face", "condition"]).w
        z = lm[lm.model == m].set_index(["face", "condition"]).w
        res[f"{m}:pairwise_vs_absolute"] = _pooled_rho(x.to_numpy(), y.loc[x.index].to_numpy())
        res[f"{m}:pairwise_vs_listwise"] = _pooled_rho(x.to_numpy(), z.loc[x.index].to_numpy())
    return res


def listwise(lists: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, f), g in lists.groupby(["model", "face"]):
        r = g.pivot_table(index="condition", columns="shuffle", values="rank")
        k, n = r.shape[1], r.shape[0]
        s = ((r.sum(axis=1) - k * (n + 1) / 2) ** 2).sum()
        w = 12 * s / (k**2 * (n**3 - n))
        out.append({"model": m, "face": f, "kendall_w": w,
                    "rho_rank_vs_shown_pos": stats.spearmanr(g["rank"], g.shown_pos).statistic})
    return pd.DataFrame(out)


def design_effects(pairs: pd.DataFrame, lists: pd.DataFrame) -> pd.DataFrame:
    """조건별 BT 강도 (얼굴 평균), 원본(before)의 순위."""
    bt = bt_scores(pairs)
    t = bt.pivot_table(index="condition", columns=["model", "face"], values="bt")
    rank = bt.assign(r=bt.groupby(["model", "face"]).bt.rank(ascending=False))
    before = rank[rank.condition == "before"].set_index(["model", "face"]).r
    t.attrs["before_rank"] = before.to_dict()
    return t


def halo_pair(pairs: pd.DataFrame) -> pd.DataFrame:
    """어울림 선택이 '더 자연스러운 쪽'과 같은 비율 (자연스러움에 차이가 있다고 답한 경우)."""
    out = []
    for m, g in pairs.groupby("model"):
        nz = g.cmp_more_natural != "same"
        x = (g.winner[nz] == g.cmp_more_natural[nz]).to_numpy().astype(float)
        bf = g[(g.first == "before") | (g.second == "before")]
        out.append({"model": m, "n": int(nz.sum()), "fit_eq_natural": x.mean(),
                    "ci": bootstrap_ci(np.mean, x),
                    "before_win_rate": float((bf.winner == "before").mean()),
                    "before_more_natural_rate": float((bf.cmp_more_natural == "before").mean())})
    return pd.DataFrame(out)


def costs(calls: pd.DataFrame) -> pd.DataFrame:
    ok = calls[calls.ok]
    out = []
    for (m, kind), g in ok.groupby(["model", "kind"]):
        pin, pout = PRICES[m]
        usd = ((g.input_tokens * pin + g.output_tokens * pout) / 1e6).mean()
        out.append({"model": m, "kind": kind, "calls_ok": len(g),
                    "calls_failed_final": int(((calls.model == m) & (calls.kind == kind) & ~calls.ok).sum()),
                    "in_tok": g.input_tokens.median(), "out_tok": g.output_tokens.median(),
                    "latency_s": g.latency_ms.median() / 1000, "usd_per_call": usd})
    return pd.DataFrame(out)


def analyze(run_dir: Path, measured_csv: Path, abs_dir: Path) -> dict:
    pairs, lists, calls = load(run_dir)
    pairs.to_csv(run_dir / "pairs.csv", index=False, encoding="utf-8-sig")
    lists.to_csv(run_dir / "lists.csv", index=False, encoding="utf-8-sig")
    absolute = pd.read_csv(abs_dir / "ratings.csv")
    measured = pd.read_csv(measured_csv)
    tables = {"position": position_bias(pairs), "attr_position": attr_position(pairs),
              "perception_ofat": perception_ofat(pairs),
              "perception_all": perception_all(pairs, measured),
              "reliability": reliability(pairs, absolute),
              "decisiveness": decisiveness(pairs, absolute), "triads": triads(pairs),
              "listwise": listwise(lists), "halo_pair": halo_pair(pairs), "costs": costs(calls),
              "bt": bt_scores(pairs)}
    de = design_effects(pairs, lists)
    for k, t in tables.items():
        t.to_csv(run_dir / f"{k}.csv", index=False, encoding="utf-8-sig")
    de.to_csv(run_dir / "bt_by_condition.csv", encoding="utf-8-sig")
    ag = agreements(pairs, lists, absolute)
    # 절대 평가 방향 일치 (04-2, 같은 모델) — 비교용
    summary = {"agreements": ag, "before_rank": {f"{k[0]}|{k[1]}": v for k, v in de.attrs["before_rank"].items()},
               "triads_zeta_median": tables["triads"].groupby("model").zeta.median().to_dict(),
               "kendall_w_median": tables["listwise"].groupby("model").kendall_w.median().to_dict()}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for k, t in tables.items():
        if k != "bt":
            print(f"\n== {k}\n{t.round(3).to_string()}")
    print("\n== bt_by_condition (얼굴 평균)\n", de.T.groupby(level="model").mean().T.round(2).to_string())
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--measured", type=Path, required=True)
    ap.add_argument("--abs", type=Path, required=True, help="04-2 결과 폴더 (절대 평가 비교용)")
    ap.add_argument("--analyze", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.analyze:
        finish_run(args.analyze, analyze(args.analyze, args.measured, args.abs))
        return
    manifest = json.loads((args.batch / "manifest.json").read_text(encoding="utf-8"))
    run_dir = args.resume or start_run(
        "04_3_relative_eval",
        models={"vlm": args.models, "pair_version": be.PAIR_VERSION, "list_version": be.LIST_VERSION,
                "prompts_sha256": be.relative_prompts_sha256(), "detail": DETAIL,
                "reasoning_effort": "server default", "render_batch": args.batch.name,
                "platform_commit": manifest["platform"]["commit"], "prices_usd_per_1m": PRICES},
        data={"faces": manifest["faces"], "conditions": CONDS},
        params={"pair_orders": 2, "list_shuffles": LIST_SHUFFLES, "workers": args.workers,
                "retry_on_error": 1})
    collect(run_dir, args.batch, args.models, args.workers)
    finish_run(run_dir, analyze(run_dir, args.measured, args.abs))
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
