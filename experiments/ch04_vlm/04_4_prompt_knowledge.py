"""04-4 평가 프롬프트와 전문가 지식의 효과: 루브릭, 전문가 지식, 눈썹 확대 이미지, 위치 편향 완화 지시.

절대 평가 (같은 응답 스키마, 프롬프트만 바꿈) — 이미지 48장 × 3회 × 모델 2종 × 변형 5가지
- base      : 04-1~04-2와 같은 abs_v1 (같은 시간대 기준선으로 다시 잰다)
- rubric    : + 속성 단계별 시각 기준, 어울림 네 기준과 점수 기준
- knowledge : + 루브릭 + 일반적인 눈썹 디자인 지식(3선 기준, 얼굴형, 색)
- crop      : + 눈썹·눈 부분 확대 이미지 (얼굴마다 같은 상자, 같은 배율)
- all       : 루브릭 + 지식 + 확대 이미지
쌍 비교 — 04-3의 pair_v1에 "제시 순서는 판단과 무관" 지시를 더한 pair_v2 (얼굴마다 66쌍 × 순서 2가지)

    uv run python experiments/ch04_vlm/04_4_prompt_knowledge.py --batch data/renders/03_4_<ID> \
        --measured results/<03-4 분석>/renders.csv --abs results/<04-2 폴더> --rel results/<04-3 폴더>
    uv run python experiments/ch04_vlm/04_4_prompt_knowledge.py --measured ... --abs ... --rel ... \
        --analyze results/<04-4 폴더>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from aesthetic_intel import brow_eval as be
from aesthetic_intel.brow_eval_stats import (
    direction,
    halo,
    perception,
    repeat_consistency,
    variance_split,
)
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import bootstrap_ci
from aesthetic_intel.vlm import ask_with_images, make_client

# 04-3의 쌍 비교 분석 함수를 그대로 쓴다 (파일 이름이 숫자로 시작해 import 문 대신 경로로 불러온다)
_spec = importlib.util.spec_from_file_location("rel", Path(__file__).with_name("04_3_relative_eval.py"))
rel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rel)

MODELS = ["gpt-6.1-terra", "gpt-6.1-sol"]
VARIANTS = list(be.VARIANTS)
REPEATS = 3
DETAIL = "high"
PRICES = {"gpt-6.1-terra": (1.00, 5.00), "gpt-6.1-sol": (2.00, 10.00)}  # 기준일 2026-12-03
SHAPE_PARAMS = ["thickness", "length", "archHeight", "angle"]
CROP_SIZE = (1152, 768)  # 3:2, 긴 변 1152px
# 근거 문장에서 지식·기준 사용을 세는 표현
REASON_TERMS = {"mapping": r"콧방울|연장선|3선|눈썹산 위치",
                "face_shape": r"얼굴형|윤곽|둥근|긴 얼굴|각진",
                "color": r"머리카락|모발|톤|색",
                "eye": r"눈매|눈꼬리|눈 길이|눈의"}
HYPOTHESES = {
    "H4-1": "루브릭(rubric)은 두 모델 모두 어울림 분산의 디자인 몫을 base보다 키운다",
    "H4-2": "확대 이미지(crop)는 두 모델 모두 형태 방향 일치(16쌍)를 base보다 3쌍 이상 늘린다",
    "H4-3": "전문가 지식(knowledge)은 두 모델의 같은 얼굴 안 어울림 일치도를 base보다 높인다 (차이의 95% CI > 0)",
    "H4-4": "루브릭·지식·확대는 어울림 반복 ICC를 base보다 0.1 넘게 떨어뜨리지 않는다",
    "H4-5": "순서 무관 지시(pair_v2)에서 sol의 첫째 선택 비율 95% CI가 0.5를 포함하고, "
            "두 모델 모두 순서 일관성이 pair_v1보다 높다 (차이의 95% CI > 0)",
}


# ---------------------------------------------------------------- 눈썹 확대 이미지
def make_crops(batch: Path, out: Path, conds: list[str]) -> dict:
    """얼굴마다 12조건 전체의 눈썹·눈 랜드마크를 감싸는 상자 하나로 자른다.

    조건마다 상자를 따로 잡으면 확대 배율이 달라져 두께·길이 비교가 흔들리므로 얼굴 단위로 고정한다.
    """
    from aesthetic_intel.features.geometry import BROW, IRIS
    from aesthetic_intel.features.landmarks import LandmarkDetector, load_rgb

    lower_lid = [145, 374]
    idx = [i for s in BROW.values() for k in ("upper", "lower") for i in s[k]] + lower_lid
    out.mkdir(parents=True, exist_ok=True)
    boxes = {}
    with LandmarkDetector() as det:
        for f in rel._faces(batch):
            pts, iod = [], []
            for c in conds:
                lm = det.detect(load_rgb(batch / f"{f}_{c}.png"))
                pts.append(lm.xy[idx])
                iod.append(np.linalg.norm(lm.xy[IRIS["R"]] - lm.xy[IRIS["L"]]))
            p, d = np.vstack(pts), float(np.median(iod))
            x0, x1 = p[:, 0].min() - 0.25 * d, p[:, 0].max() + 0.25 * d
            y0, y1 = p[:, 1].min() - 0.30 * d, p[:, 1].max() + 0.15 * d
            # 3:2로 넓힌다 (중심 유지)
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            w, h = max(w, h * 1.5), max(h, w / 1.5)
            box = tuple(round(float(v)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            boxes[f] = {"box": box, "iod_px": d}
            for c in conds:
                im = Image.open(batch / f"{f}_{c}.png").convert("RGB")
                im.crop(box).resize(CROP_SIZE, Image.Resampling.LANCZOS).save(out / f"{f}_{c}.png")
    (out / "boxes.json").write_text(json.dumps(boxes, indent=1), encoding="utf-8")
    return boxes


# ---------------------------------------------------------------- 수집
def jobs(batch: Path, models: list[str]) -> list[dict]:
    out = []
    for m in models:
        for v in VARIANTS:
            for f in rel._faces(batch):
                for c in rel.CONDS:
                    out += [{"kind": "abs", "model": m, "variant": v, "face": f, "condition": c,
                             "rep": r} for r in range(REPEATS)]
        for f in rel._faces(batch):
            for a, b in combinations(rel.CONDS, 2):
                out += [{"kind": "pair", "model": m, "variant": "pair_v2", "face": f,
                         "first": x, "second": y} for x, y in ((a, b), (b, a))]
    # 시간에 따른 서버 변화가 변형과 겹치지 않게 순서를 섞는다
    order = np.random.default_rng(0).permutation(len(out))
    return [out[i] for i in order]


def _key(j: dict) -> tuple:
    return (j["kind"], j["model"], j["variant"], j["face"], j.get("condition"), j.get("rep"),
            j.get("first"), j.get("second"))


def collect(run_dir: Path, batch: Path, models: list[str], workers: int) -> None:
    crops = run_dir / "crops"
    if not (crops / "boxes.json").exists():
        make_crops(batch, crops, rel.CONDS)
    log = run_dir / "calls.jsonl"
    done = set()
    if log.exists():
        done = {_key(d) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines())
                if d["ok"]}
    todo = [j for j in jobs(batch, models) if _key(j) not in done]
    print(f"호출 {len(todo)}건 (완료 {len(done)}건 건너뜀)", flush=True)
    client, lock = make_client(), threading.Lock()

    def one(j: dict) -> dict:
        rec = dict(j)
        for attempt in (1, 2):
            rec["attempt"] = attempt
            try:
                f = j["face"]
                if j["kind"] == "abs":
                    imgs = [batch / f"{f}_{j['condition']}.png"]
                    if be.VARIANTS[j["variant"]][2]:
                        imgs.append(crops / f"{f}_{j['condition']}.png")
                    r = ask_with_images(be.abs_prompt(j["variant"]), imgs, model=j["model"],
                                        client=client, detail=DETAIL, schema=be.SCHEMA,
                                        schema_name="brow_rating")
                    be.parse(r.text)
                else:
                    r = ask_with_images(be.PAIR_PROMPT_V2, [batch / f"{f}_{j['first']}.png",
                                                            batch / f"{f}_{j['second']}.png"],
                                        model=j["model"], client=client, detail=DETAIL,
                                        schema=be.PAIR_SCHEMA, schema_name="brow_pair",
                                        labels=["이미지 A", "이미지 B"])
                    be.parse_pair(r.text)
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
            if i % 100 == 0 or not rec["ok"]:
                print(f"{i}/{len(todo)} {rec['kind']} {rec['model']} {rec['variant']} ok={rec['ok']} "
                      f"{rec.get('error', '')}", flush=True)


# ---------------------------------------------------------------- 분석
def load(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = pd.DataFrame(raw)
    best = {}
    for d in raw:
        if d["ok"] or _key(d) not in best:
            best[_key(d)] = d
    absolute, pairs = [], []
    for d in best.values():
        if not d["ok"]:
            continue
        if d["kind"] == "abs":
            r = be.parse(d["text"])
            # variant는 brow_eval_stats의 이미지 변형 열("orig")이라 프롬프트 변형은 prompt 열에 둔다
            absolute.append({"model": d["model"], "prompt": d["variant"], "face": d["face"],
                             "condition": d["condition"], "variant": "orig", "rep": d["rep"],
                             **be.flat(r), "reasons": " / ".join(r.reasons)})
        else:
            p = be.parse_pair(d["text"])
            pick = lambda v: {"A": d["first"], "B": d["second"]}.get(v, "same")  # noqa: B023
            row = {"model": d["model"], "face": d["face"], "first": d["first"], "second": d["second"],
                   "winner": pick(p["better_fit"]), "chose_first": p["better_fit"] == "A",
                   "confidence": p["confidence"]}
            row.update({f"cmp_{k}": pick(v) for k, v in p["compare"].items()})
            pairs.append(row)
    return pd.DataFrame(absolute), pd.DataFrame(pairs), calls


def _within(cell: pd.Series) -> pd.Series:
    return cell - cell.groupby(level="face").transform("mean")


def variant_table(a: pd.DataFrame, calls: pd.DataFrame, measured: pd.DataFrame,
                  bt43: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, v), d in a.groupby(["model", "prompt"], sort=False):
        rep = repeat_consistency(d).set_index("var")
        dirn, _ = direction(d)
        dirn = dirn.set_index("param")
        per = perception(d, measured).set_index("attr")
        var = variance_split(d).set_index("var")
        cell = d.groupby(["face", "condition"]).fit.mean()
        w = _within(cell)
        # 04-3 쌍 비교(pair_v1) Bradley-Terry 강도와의 같은 얼굴 안 순위상관
        b = bt43[bt43.model == m].set_index(["face", "condition"]).bt
        b = _within(b.loc[w.index])
        c = calls[(calls.kind == "abs") & (calls.model == m) & (calls.variant == v)]
        ok = c[c.ok]
        pin, pout = PRICES[m]
        rows.append({
            "model": m, "prompt": v, "n": len(d),
            "jobs_failed_final": int((~c.groupby(["face", "condition", "rep"]).ok.max()).sum()),
            "retried_ok": int((ok.attempt == 2).sum()),
            "in_tok": float(ok.input_tokens.median()), "out_tok": float(ok.output_tokens.median()),
            "usd_per_1k": float(((ok.input_tokens * pin + ok.output_tokens * pout) / 1e6).mean() * 1000),
            "fit_icc": rep.loc["fit", "icc"], "fit_icc_lo": rep.loc["fit", "ci_lo"],
            "fit_icc_hi": rep.loc["fit", "ci_hi"], "fit_levels": int(d.fit.nunique()),
            "fit_mean": float(d.fit.mean()), "fit_within_face_sd": float(w.std(ddof=1)),
            "fit_face": var.loc["fit", "face"], "fit_design": var.loc["fit", "design"],
            "fit_inter": var.loc["fit", "interaction"], "fit_repeat": var.loc["fit", "repeat"],
            "shape_dir_16": int(sum(dirn.loc[p, "positive"] for p in SHAPE_PARAMS)),
            "shape_sig_16": int(sum(dirn.loc[p, "sig_faces"] for p in SHAPE_PARAMS)),
            **{f"dir_{p}": int(dirn.loc[p, "positive"]) for p in SHAPE_PARAMS},
            "tail_levels": int(d.tail_angle.nunique()),
            **{f"rho_{k}": per.loc[k, "rho"] for k in ("thickness", "arch", "tail_angle", "length")},
            **{f"rhow_{k}": per.loc[k, "rho_within_face"] for k in ("thickness", "arch", "tail_angle", "length")},
            "halo_rho": halo(d)["rho_fit_quality"],
            "quality_render": float(d[d.condition != "before"].image_quality.mean()),
            "quality_before": float(d[d.condition == "before"].image_quality.mean()),
            "rho_vs_pairwise43": float(stats.spearmanr(w, b).statistic),
            **{f"reason_{k}": float(d.reasons.str.contains(p).mean()) for k, p in REASON_TERMS.items()},
        })
    return pd.DataFrame(rows)


def model_agreement(a: pd.DataFrame) -> pd.DataFrame:
    """변형별 두 모델의 같은 얼굴 안 어울림 일치도와, base 대비 차이의 짝지은 부트스트랩 CI."""
    w = {}
    for v in VARIANTS:
        cell = a[a.prompt == v].groupby(["model", "face", "condition"]).fit.mean().unstack("model")
        w[v] = cell[MODELS] - cell[MODELS].groupby(level="face").transform("mean")
    keys = w["base"].index
    rho = lambda t, ix: stats.spearmanr(t.iloc[ix, 0], t.iloc[ix, 1]).statistic
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(keys), len(keys)) for _ in range(2000)]
    out = []
    for v in VARIANTS:
        t = w[v].loc[keys]
        full = np.arange(len(keys))
        row = {"prompt": v, "n": len(keys), "rho": rho(t, full)}
        bs = np.array([rho(t, ix) for ix in boots])
        row["ci"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
        if v != "base":
            base = w["base"].loc[keys]
            diff = np.array([rho(t, ix) - rho(base, ix) for ix in boots])
            row["diff_vs_base"] = row["rho"] - rho(base, full)
            row["diff_ci"] = [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))]
        out.append(row)
    return pd.DataFrame(out)


def rerun_vs_04_2(a: pd.DataFrame, abs_dir: Path) -> pd.DataFrame:
    """base 변형과 04-2의 같은 모델 결과: 이미지별 평균 어울림 ICC."""
    from aesthetic_intel.reliability import icc_a1

    prev = pd.read_csv(abs_dir / "ratings.csv")
    out = []
    for m in MODELS:
        p = prev[prev.model_key == m].groupby(["face", "condition"]).fit.mean()
        n = a[(a.prompt == "base") & (a.model == m)].groupby(["face", "condition"]).fit.mean()
        j = pd.concat([p, n], axis=1, keys=["prev", "now"]).dropna()
        x, y = j.prev.to_numpy(), j.now.to_numpy()
        out.append({"model": m, "n": len(j), "icc": icc_a1(x, y), "ci": bootstrap_ci(icc_a1, x, y)})
    return pd.DataFrame(out)


def _pair_key(df: pd.DataFrame) -> pd.Series:
    return df.apply(lambda r: (r.face, *sorted([r.first, r.second])), axis=1)


def order_consistency_diff(p1: pd.DataFrame, p2: pd.DataFrame) -> pd.DataFrame:
    """같은 조건 쌍에서 순서 일관성(두 순서의 선택이 같음)의 pair_v1 → pair_v2 변화, 짝지은 부트스트랩."""
    out = []
    for m in MODELS:
        c = {}
        for name, p in (("v1", p1), ("v2", p2)):
            g = p[p.model == m]
            w = g.assign(k=_pair_key(g)).groupby("k").winner.agg(list)
            c[name] = w[w.map(len) == 2].map(lambda v: v[0] == v[1])
        j = pd.concat(c, axis=1).dropna().astype(float)
        d = (j.v2 - j.v1).to_numpy()
        out.append({"model": m, "n_pairs": len(j), "v1": j.v1.mean(), "v2": j.v2.mean(),
                    "diff": d.mean(), "diff_ci": bootstrap_ci(np.mean, d),
                    "flip_v1_to_v2": int(((j.v1 == 0) & (j.v2 == 1)).sum()),
                    "flip_v2_to_v1": int(((j.v1 == 1) & (j.v2 == 0)).sum())})
    return pd.DataFrame(out)


def pair_compare(p1: pd.DataFrame, p2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, p in (("pair_v1", p1), ("pair_v2", p2)):
        pos = rel.position_bias(p).set_index("model")
        ofat = rel.perception_ofat(p)
        hp = rel.halo_pair(p).set_index("model")
        # 정순 66쌍과 역순 66쌍에서 따로 구한 Bradley-Terry 강도의 같은 얼굴 안 순위상관 (04-3과 같은 방법)
        j = rel.bt_scores(p, "fwd").merge(rel.bt_scores(p, "rev"), on=["model", "face", "condition"],
                                          suffixes=("_f", "_r"))
        j["wf"], j["wr"] = rel._within(j, "bt_f"), rel._within(j, "bt_r")
        for m in MODELS:
            o = ofat[(ofat.model == m) & ofat.param.isin(SHAPE_PARAMS)]
            rows.append({"prompt": name, "model": m, "n_calls": int(pos.loc[m, "n_calls"]),
                         "chose_first": pos.loc[m, "chose_first"], "chose_first_ci": pos.loc[m, "ci"],
                         "order_consistent": pos.loc[m, "order_consistent"],
                         "conf_dist": pos.loc[m, "conf_dist"],
                         "shape_both_orders_16": int(o.faces_both_orders.sum()),
                         "fit_eq_natural": hp.loc[m, "fit_eq_natural"],
                         "before_win_rate": hp.loc[m, "before_win_rate"],
                         "bt_fwd_vs_rev_rho": float(stats.spearmanr(j[j.model == m].wf,
                                                                    j[j.model == m].wr).statistic)})
    return pd.DataFrame(rows)


def pair_model_agreement(p1: pd.DataFrame, p2: pd.DataFrame) -> dict:
    out = {}
    for name, p in (("pair_v1", p1), ("pair_v2", p2)):
        bt = rel.bt_scores(p)
        bt["w"] = rel._within(bt, "bt")
        piv = bt.pivot_table(index=["face", "condition"], columns="model", values="w")
        out[name] = rel._pooled_rho(piv[MODELS[0]].to_numpy(), piv[MODELS[1]].to_numpy())
    return out


def pair_costs(calls: pd.DataFrame) -> pd.DataFrame:
    c = calls[calls.kind == "pair"]
    ok = c[c.ok]
    out = []
    for m, g in ok.groupby("model"):
        pin, pout = PRICES[m]
        out.append({"model": m, "calls_ok": len(g), "retried_ok": int((g.attempt == 2).sum()),
                    "in_tok": g.input_tokens.median(), "out_tok": g.output_tokens.median(),
                    "usd_per_call": float(((g.input_tokens * pin + g.output_tokens * pout) / 1e6).mean())})
    return pd.DataFrame(out)


def verdicts(vt: pd.DataFrame, ag: pd.DataFrame, pc: pd.DataFrame, oc: pd.DataFrame) -> dict:
    t = vt.set_index(["model", "prompt"])
    g = lambda m, v, k: t.loc[(m, v), k]
    a = ag.set_index("prompt")
    p = pc.set_index(["prompt", "model"])
    sol = p.loc[("pair_v2", "gpt-6.1-sol"), "chose_first_ci"]
    return {
        "H4-1": {m: [g(m, "base", "fit_design"), g(m, "rubric", "fit_design")] for m in MODELS},
        "H4-2": {m: [int(g(m, "base", "shape_dir_16")), int(g(m, "crop", "shape_dir_16"))] for m in MODELS},
        "H4-3": {"diff": a.loc["knowledge", "diff_vs_base"], "ci": a.loc["knowledge", "diff_ci"]},
        "H4-4": {m: {v: g(m, v, "fit_icc") - g(m, "base", "fit_icc") for v in VARIANTS if v != "base"}
                 for m in MODELS},
        "H4-5": {"sol_chose_first_ci": sol, "sol_ci_contains_half": bool(sol[0] <= 0.5 <= sol[1]),
                 "consistency_diff": {r.model: [r.diff, r.diff_ci] for r in oc.itertuples()}},
    }


def analyze(run_dir: Path, measured_csv: Path, abs_dir: Path, rel_dir: Path) -> dict:
    a, p2, calls = load(run_dir)
    a.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    p2.to_csv(run_dir / "pairs_v2.csv", index=False, encoding="utf-8-sig")
    measured = pd.read_csv(measured_csv)
    p1 = pd.read_csv(rel_dir / "pairs.csv")
    p1 = p1[p1.model.isin(MODELS)]
    bt43 = rel.bt_scores(p1)
    vt = variant_table(a, calls, measured, bt43)
    ag = model_agreement(a)
    rr = rerun_vs_04_2(a, abs_dir)
    pc = pair_compare(p1, p2)
    oc = order_consistency_diff(p1, p2)
    pa = rel.attr_position(p2)
    pcost = pair_costs(calls)
    tables = {"variants": vt, "model_agreement": ag, "rerun_vs_04_2": rr, "pair_compare": pc,
              "order_consistency_diff": oc, "pair_attr_position": pa, "pair_costs": pcost}
    for k, t in tables.items():
        t.to_csv(run_dir / f"{k}.csv", index=False, encoding="utf-8-sig")
    summary = {"verdict_inputs": verdicts(vt, ag, pc, oc),
               "pair_model_agreement": pair_model_agreement(p1, p2),
               "fit_dist": {f"{m}|{v}": d.fit.value_counts().sort_index().to_dict()
                            for (m, v), d in a.groupby(["model", "prompt"])},
               "hypotheses": HYPOTHESES}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print("== variants\n", vt.set_index(["model", "prompt"]).round(3).T.to_string())
    for k, t in tables.items():
        if k != "variants":
            print(f"\n== {k}\n{t.round(3).to_string()}")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--measured", type=Path, required=True)
    ap.add_argument("--abs", type=Path, required=True, help="04-2 결과 폴더 (base 재측정 비교)")
    ap.add_argument("--rel", type=Path, required=True, help="04-3 결과 폴더 (pair_v1 비교)")
    ap.add_argument("--analyze", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.analyze:
        finish_run(args.analyze, analyze(args.analyze, args.measured, args.abs, args.rel))
        return
    manifest = json.loads((args.batch / "manifest.json").read_text(encoding="utf-8"))
    run_dir = args.resume or start_run(
        "04_4_prompt_knowledge",
        models={"vlm": args.models, "abs_prompt_version": be.VARIANT_VERSION,
                "pair_version": be.PAIR_V2_VERSION, "prompts_sha256": be.variants_sha256(),
                "detail": DETAIL, "reasoning_effort": "server default",
                "render_batch": args.batch.name, "platform_commit": manifest["platform"]["commit"],
                "prices_usd_per_1m": PRICES, "price_date": "2026-12-03"},
        data={"faces": manifest["faces"], "conditions": rel.CONDS, "crop_size": CROP_SIZE},
        params={"variants": be.VARIANTS, "repeats": REPEATS, "pair_orders": 2,
                "workers": args.workers, "retry_on_error": 1, "job_order_seed": 0,
                "hypotheses": HYPOTHESES})
    collect(run_dir, args.batch, args.models, args.workers)
    finish_run(run_dir, analyze(run_dir, args.measured, args.abs, args.rel))
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
