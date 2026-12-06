"""07-3 규칙 검토 워크플로와 데이터 검증 검정력 (가상 시나리오).

    uv sync --extra ontology --extra features
    uv run python experiments/ch07_ontology/07_3_review_power.py [--reps 200] [--workers 8]

세 부분으로 되어 있다.
1. 검토 워크플로: review_status 전이표(ontology.TRANSITIONS)로 v0.1 규칙 13개를 draft → hypothesis로 옮기고,
   허용되지 않는 전이가 모두 거부되는지(81개 상태 쌍 전부) 확인한다. 전문가 검토 양식(review_form.csv)을 만든다.
   판단 칸은 비워 둔다 — 이 책은 전문가 검토 결과를 지어내지 않는다.
   07-2 결과가 있으면 LLM이 안정적으로 낸 원자 중 v0.1에 없는 것을 검토 대기열(review_queue_llm.csv)에 올린다.
2. 데이터 검증 검정력: 06장 가상 취향 세계에서 얼굴 기하가 집단 이상점을 옮기는 계수 하나를 고정하고
   ("긴 얼굴(face_aspect)일수록 아치를 낮게 선호" = B[archHeight, face_aspect] = -b),
   고객 N명 × 쌍 48개(재질문 제외)로 규칙을 판정한다.
   모형: 로지스틱 P(왼쪽) = σ(Δx·w + Δx_arch·c·β), c = 조건 (규칙 그대로: 1[z ≥ 0.5] / 연속: z)
   Δx = 후보 특성 차이(06장 design_features 전부 + 연속 특성 제곱). β의 95% 구간(고객 단위 군집 강건 표준오차, t(N-1))이
   0 아래면 data_supported, 위면 data_refuted, 걸치면 needs_evidence.
   b = 0, 0.25, 0.5, 1.0 (규칙 방향이 맞음), -0.5 (규칙 방향이 틀림) / N = 30, 50, 100, 200 / 반복 200회.
   대조 null_all: face_aspect가 네 형태 특성 어느 이상점도 옮기지 않는 세계. b = 0이어도 06장 세계는 얼굴마다 점수를
   표준화하므로 face_aspect가 다른 형태의 이상점을 옮기면 아치 기울기의 척도가 바뀌어 상호작용이 생길 수 있다.
   추가 분석(가설 고정 뒤 추가): 99% 구간(t(N-1)) 기준 판정을 함께 기록한다.
   B의 다른 칸은 06장처럼 N(0, 0.5²)에서 뽑으므로 b = 0.5는 '전형적인 크기(1 SD)'의 효과다.
   고객 N명의 후보 설계는 합성 얼굴 30개의 05-1 계획을 돌려 쓰고, 얼굴 기하는 고객마다 30개 얼굴의 상관 구조를 따르는
   표준 정규분포에서 새로 뽑는다 (반복마다 다시 뽑음).
3. 전문가 패널: 전문가 n명 중 2/3 이상 동의하면 expert_approved라 할 때, 전문가 한 명의 동의 확률 p별 승인 확률 (이항 분포 계산).

가설 (실행 전에 고정)
- H3-1 워크플로: 13개 규칙의 history가 전이표를 통과하고, 허용되지 않은 상태 쌍의 전이 시도는 모두 거부된다
- H3-2 검정력: b = 0.5, N = 50에서 규칙 그대로 검정의 data_supported 비율 < 0.8
- H3-3 거짓 지지: b = 0에서 data_supported 비율 ≤ 0.05 (N마다)
- H3-4 틀린 규칙: b = -0.5(실제는 반대 방향), N = 50에서 data_supported 비율 ≤ 0.05
- H3-5 연속 조건: b = 0.5, N = 50에서 연속(z) 검정의 지지 비율이 규칙 그대로 검정보다 높다 (반복 간 차이의 95% 구간이 0 제외)
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import ontology as on
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.config import REPO_ROOT
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

TARGET = ("archHeight", "face_aspect")  # R_LONG_FACE: face_aspect z ≥ 0.5 → 아치 낮게
THRESH = 0.5
EFFECTS = (0.0, 0.25, 0.5, 1.0, -0.5)  # 규칙 방향(낮게)으로의 효과. 음수 = 실제는 반대
NS = (30, 50, 100, 200)
N_REP = 200
PANEL = (3, 5, 7)
P_AGREE = (0.5, 0.6, 0.7, 0.8, 0.9)
TODAY = "2026-12-06"
HYP = {
    "H3-1": "history 전이표 통과 + 금지 전이 전부 거부",
    "H3-2": "b=0.5, N=50 규칙 그대로 검정 지지 비율 < 0.8",
    "H3-3": "b=0 지지 비율 ≤ 0.05 (N마다)",
    "H3-4": "b=-0.5, N=50 지지 비율 ≤ 0.05",
    "H3-5": "b=0.5, N=50 연속 검정 지지 비율 > 규칙 그대로 (차이 95% 구간 0 제외)",
}


# ---------------------------------------------------------------- 1. 워크플로
def workflow(run_dir) -> dict:
    onto = on.load()
    work = copy.deepcopy(onto)
    for r in work["rules"]:
        if r["review_status"] == "draft":
            on.transition(r, "hypothesis", by="author", date=TODAY, note="07-3 검토 대기열 등록")
    errs = on.history_errors(work)
    # 금지 전이 시도: 모든 상태 쌍
    probe = {"id": "R_PROBE", "review_status": "draft", "history": []}
    allowed = refused = wrong = 0
    rows = []
    for a in on.TRANSITIONS:
        for b in on.TRANSITIONS:
            r = probe | {"review_status": a, "history": []}
            try:
                on.transition(r, b, by="probe", date=TODAY)
                ok = True
            except on.TransitionError:
                ok = False
            expect = b in on.TRANSITIONS[a]
            allowed += ok
            refused += not ok
            wrong += ok != expect
            rows.append({"from": a, "to": b, "allowed": ok})
    pd.DataFrame(rows).pivot(index="from", columns="to", values="allowed").to_csv(
        run_dir / "transitions.csv", encoding="utf-8-sig")
    form = on.review_form(work, {"hypothesis"})
    with open(run_dir / "review_form.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=on.REVIEW_FIELDS)
        wr.writeheader()
        wr.writerows(form)
    usable = {k: sum(r["review_status"] in v for r in work["rules"]) for k, v in on.USABLE.items()}
    (run_dir / "ontology_v0.1_queued.json").write_text(json.dumps(work, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"rules": len(work["rules"]), "history_errors": errs, "pairs": allowed + refused,
            "allowed": allowed, "refused": refused, "mismatch": wrong,
            "status_after": pd.Series([r["review_status"] for r in work["rules"]]).value_counts().to_dict(),
            "usable_rules": usable, "form_rows": len(form), "schema_errors": on.schema_errors(work)}


def llm_queue(run_dir) -> dict:
    """07-2 결과에서 모델별 안정 원자(10회 중 6회 이상) 중 v0.1 원자와 겹치지 않는 것을 대기열에 올린다."""
    runs = sorted(p for p in (REPO_ROOT / "results").glob("*_07_2_llm_extraction_*") if "pilot" not in p.name
                  and (p / "atoms.csv").exists())
    if not runs:
        return {"source": None}
    src = runs[-1]
    a = pd.read_csv(src / "atoms.csv")
    spec = importlib.util.spec_from_file_location("x072", Path(__file__).with_name("07_2_llm_extraction.py"))
    x072 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(x072)
    ref = {json.dumps(c) + "|" + f + "|" + d for c, f, d in x072.reference_atoms(on.load())}
    freq = a.drop_duplicates(["model", "run", "key"]).groupby(["model", "key"]).size().rename("runs").reset_index()
    stable = freq[freq.runs >= x072.STABLE_MIN]
    q = stable[~stable.key.isin(ref)].copy()
    q["n_models"] = q.groupby("key").model.transform("nunique")
    q = q.sort_values(["n_models", "runs"], ascending=False)
    q.to_csv(run_dir / "review_queue_llm.csv", index=False, encoding="utf-8-sig")
    return {"source": src.name, "stable_atoms": len(stable), "new_atoms": int(q.key.nunique()),
            "new_atoms_multi_model": int(q[q.n_models >= 2].key.nunique()),
            "status_on_entry": "draft (source llm_draft)"}


# ---------------------------------------------------------------- 2. 검정력
def clients(n: int, base: pf.Faces, ids: list[str]) -> pf.Faces:
    """고객 n명: 얼굴 30개를 고정된 순서로 돌려 쓴다. 쌍 일정은 고객마다 따로 뽑는다."""
    order = np.random.default_rng(SEED).permutation(len(ids))
    cl = [f"K{c:03d}" for c in range(n)]
    face_of = {c: ids[order[i % len(ids)]] for i, c in enumerate(cl)}
    f = pf.Faces(cl, base.plan, base.X, base.geom.loc[[face_of[c] for c in cl]].set_index(pd.Index(cl)))
    for i, c in enumerate(cl):
        f.cids[c] = base.cids[face_of[c]]
        f.schedule[c] = pafd.pair_schedule(f.cids[c], pf.K_PAIR, pf.N_REPEAT, seed=5000 + i)
    return f


def design_rows(f: pf.Faces, d: pf.Draw) -> tuple:
    """고객별 쌍 → (Δ특성, y, 고객 번호, Δ아치, z, 조건)."""
    data = pf.client_data(f, d)
    ka = 6 + pf.CONT.index(TARGET[0])
    Ds, ys, gs, da, zs = [], [], [], [], []
    for g, c in enumerate(f.face_ids):
        li, ri, y, sp = data[c]
        m = sp != "repeat"
        Xf = f.X.loc[f.cids[c]].to_numpy()
        Xq = np.column_stack([Xf, Xf[:, 6:10] ** 2])
        Ds.append(Xq[li[m]] - Xq[ri[m]])
        da.append(Xf[li[m], ka] - Xf[ri[m], ka])
        ys.append(y[m])
        gs.append(np.full(m.sum(), g))
        zs.append(np.full(m.sum(), f.geom.loc[c, TARGET[1]]))
    return np.vstack(Ds), np.concatenate(ys), np.concatenate(gs), np.concatenate(da), np.concatenate(zs)


def cluster_test(D: np.ndarray, y: np.ndarray, g: np.ndarray, n_cl: int) -> tuple[float, float]:
    """마지막 열 계수의 추정값과 표준오차 (고객 군집 강건, 소표본 보정 G/(G-1))."""
    w, H = pf.logit_map(D, y, prior_prec=1e-2)
    p = pf.sigmoid(D @ w)
    S = (y - p)[:, None] * D
    G = np.zeros((n_cl, D.shape[1]))
    np.add.at(G, g, S)
    Hi = np.linalg.inv(H)
    V = Hi @ (G.T @ G) @ Hi * n_cl / (n_cl - 1)
    return float(w[-1]), float(np.sqrt(V[-1, -1]))


def verdict(lo: float, hi: float) -> str:
    # 규칙 권고 = 아치를 낮게 → 상호작용 계수가 음수면 지지
    return "data_supported" if hi < 0 else "data_refuted" if lo > 0 else "needs_evidence"


_CL: dict[int, pf.Faces] = {}
_CORR = np.eye(len(pf.GEOM))


def _init(ns):
    global _CORR
    ids = [x.face_id for x in load_faces()]
    base = pf.Faces.load(ids)
    _CORR = base.geom.corr().to_numpy()
    for n in ns:
        _CL[n] = clients(n, base, ids)


def one(task: tuple) -> list[dict]:
    n, eff, r = task
    null_all = eff == "null_all"
    b = 0.0 if null_all else float(eff)
    f = _CL[n]
    rng = np.random.default_rng([SEED, 73, n, 3000 if null_all else round(b * 100) + 1000, r])
    # 고객마다 얼굴 기하를 새로 뽑는다: 30개 얼굴의 상관 구조를 따르는 표준 정규분포.
    # (30개를 돌려 쓰면 같은 얼굴 고객끼리 집단 취향 몫이 같아져 고객 단위 군집 오차가 과소추정된다)
    f.geom = pd.DataFrame(rng.multivariate_normal(np.zeros(len(pf.GEOM)), _CORR, n), index=f.face_ids,
                          columns=list(pf.GEOM))
    # null_all: face_aspect가 어떤 형태 이상점도 옮기지 않는 대조 세계 (아치 외 형태를 통한 척도 경로까지 끊음)
    bset = {(k, TARGET[1]): 0.0 for k in pf.CONT} if null_all else {TARGET: -b}
    d = pf.draw(f, pf.World(), rng, B_set=bset)
    D, y, g, da, z = design_rows(f, d)
    out = []
    t95, t99 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.995, n - 1)
    for form, c in (("rule", (z >= THRESH).astype(float)), ("linear", z)):
        est, se = cluster_test(np.column_stack([D, da * c]), y, g, n)
        out.append({"N": n, "effect": str(eff), "b": b, "rep": r, "form": form, "est": est, "se": se,
                    "lo": est - t95 * se, "hi": est + t95 * se,
                    "verdict": verdict(est - t95 * se, est + t95 * se),
                    "verdict99": verdict(est - t99 * se, est + t99 * se),
                    "cond_share": float((z >= THRESH).mean())})
    return out


def power(reps: int, workers: int) -> pd.DataFrame:
    tasks = [(n, b, r) for n in NS for b in (*EFFECTS, "null_all") for r in range(reps)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(NS,)) as ex:
        res = list(ex.map(one, tasks, chunksize=8))
    return pd.DataFrame([x for rr in res for x in rr])


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    z = 1.96
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))


def panel() -> pd.DataFrame:
    rows = []
    for n in PANEL:
        need = int(np.ceil(2 * n / 3))
        for p in P_AGREE:
            pa = sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(need, n + 1))
            pr = sum(comb(n, k) * (1 - p) ** k * p ** (n - k) for k in range(need, n + 1))
            rows.append({"experts": n, "need": need, "p_agree": p, "P_approved": pa, "P_rejected": pr,
                         "P_contested": 1 - pa - pr})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run_dir = start_run("07_3_review_power", models={},
                        data={"faces": "synthetic_v1 30의 후보 계획 + 고객별 기하 재표집", "world": "06 preference.World 기본값"},
                        params={"reps": a.reps, "effects": EFFECTS, "N": NS, "target": TARGET, "threshold": THRESH,
                                "hypotheses": HYP})
    t0 = time.time()
    wf = workflow(run_dir)
    q = llm_queue(run_dir)
    pw = power(a.reps, a.workers)
    pw.to_csv(run_dir / "power_runs.csv", index=False, encoding="utf-8-sig")
    tab = (pw.assign(sup=pw.verdict.eq("data_supported"), ref=pw.verdict.eq("data_refuted"),
                     sup99=pw.verdict99.eq("data_supported"), ref99=pw.verdict99.eq("data_refuted"))
           .groupby(["form", "effect", "N"]).agg(supported=("sup", "mean"), refuted=("ref", "mean"),
                                                supported99=("sup99", "mean"), refuted99=("ref99", "mean"),
                                                k=("sup", "sum"), n=("sup", "size"), est=("est", "mean"),
                                                cond_share=("cond_share", "mean")).reset_index())
    tab[["sup_lo", "sup_hi"]] = [wilson(int(k), int(n)) for k, n in zip(tab.k, tab.n, strict=True)]
    tab.to_csv(run_dir / "power_table.csv", index=False, encoding="utf-8-sig")
    pn = panel()
    pn.to_csv(run_dir / "panel.csv", index=False, encoding="utf-8-sig")

    def cell(form, eff, n):
        return tab[(tab.form == form) & (tab.effect == str(eff)) & (tab.N == n)].iloc[0]

    w = pw[(pw.effect == "0.5") & (pw.N == 50)].pivot(index="rep", columns="form", values="verdict").eq("data_supported")
    dd = (w.linear.astype(float) - w.rule.astype(float)).to_numpy()
    rng = np.random.default_rng(SEED)
    boots = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
    diff = {"mean": float(dd.mean()), "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975))}
    n_needed = {}
    for form in ("rule", "linear"):
        for b in (0.25, 0.5, 1.0):
            ok = [n for n in NS if cell(form, b, n).supported >= 0.8]
            n_needed[f"{form}|b={b}"] = ok[0] if ok else f">{NS[-1]}"
    h = {
        "H3-1": not wf["history_errors"] and wf["mismatch"] == 0,
        "H3-2": bool(cell("rule", 0.5, 50).supported < 0.8),
        "H3-3": bool(all(cell("rule", 0.0, n).supported <= 0.05 and cell("linear", 0.0, n).supported <= 0.05
                         for n in NS)),
        "H3-4": bool(cell("rule", -0.5, 50).supported <= 0.05 and cell("linear", -0.5, 50).supported <= 0.05),
        "H3-5": bool(diff["lo"] > 0),
    }
    summary = {
        "workflow": wf, "llm_queue": q,
        "power": {f"{r.form}|b={r.effect}|N={r.N}": {"supported": round(r.supported, 3), "ci": [round(r.sup_lo, 3),
                  round(r.sup_hi, 3)], "refuted": round(r.refuted, 3), "supported99": round(r.supported99, 3),
                  "refuted99": round(r.refuted99, 3)} for r in tab.itertuples()},
        "null_two_sided": {f"{form}|{eff}": {str(n): round(cell(form, eff, n).supported + cell(form, eff, n).refuted, 3)
                                             for n in NS} for form in ("rule", "linear") for eff in ("0.0", "null_all")},
        "null_two_sided_99": {f"{form}|{eff}": {str(n): round(cell(form, eff, n).supported99
                                                              + cell(form, eff, n).refuted99, 3) for n in NS}
                              for form in ("rule", "linear") for eff in ("0.0", "null_all")},
        "n_for_80pct": n_needed, "linear_minus_rule_b05_N50": diff,
        "cond_share": float(tab.cond_share.mean()),
        "panel_highlights": pn[pn.p_agree.isin([0.6, 0.8])].round(3).to_dict("records"),
        "hypotheses": {k: {"claim": HYP[k], "supported": v} for k, v in h.items()},
        "elapsed_min": round((time.time() - t0) / 60, 1),
    }
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
