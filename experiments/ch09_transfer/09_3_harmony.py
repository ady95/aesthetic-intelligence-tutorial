"""09-3 얼굴 전체 스타일 조화: 분야별로 고른 최선이 합쳐도 최선인가 (가법성), 조합 후보를 얼마나 줄일 수 있는가.

설계 (얼굴마다 2×2×2 요인 설계, 합성 인물 30명 × 8조합 = 240장)
- 분야별 두 수준: 단일 분야 VLM 어울림(두 모델 × 3회 평균)이 가장 높은 렌더 hi, 가장 낮은 렌더 lo
  눈썹 = 08-2 (abs_v1) / 입술 = 09-1 (lip_abs_v1) / 헤어 = 09-2 컬러 렌더만 (hair_abs_v1)
  헤어 스타일 렌더는 얼굴 픽셀까지 바뀌므로 합성하지 않는다
- 합성: 원본에서 렌더별로 바뀐 픽셀만 옮긴다 (헤어 → 입술 → 눈썹 순서, 나중 것이 덮음). 원본은 세 배치에서
  픽셀 단위로 같은지 확인한다. 플랫폼이 세 시술을 한 번에 렌더한 결과가 아니다
- VLM: harmony_v1 (부분별 어울림 3 + 이미지 자연스러움 + 전체 조화 1~7), gpt-6.1-terra·sol × 3회. 합성 인물만 보낸다

    uv run python experiments/ch09_transfer/09_3_harmony.py [--workers 8]
    uv run python experiments/ch09_transfer/09_3_harmony.py --resume results/<폴더>
    uv run python experiments/ch09_transfer/09_3_harmony.py --analyze results/<폴더>

가설 (실행 전에 고정)
- H9-3a 분야별 선택의 일관성: 세 분야 모두 주효과(hi − lo)가 조화 점수에서 양수이고 95% CI가 0을 넘는다 (두 모델)
- H9-3b 가법성: 상호작용 4개(BL·BH·LH·BLH)의 평균 효과 절댓값이 모두 0.2 미만이고,
        체계적 효과 제곱합 중 상호작용 비율이 10% 미만이다 (두 모델)
- H9-3c 조합 선택: (hi, hi, hi)가 8조합 중 조화 1위인 얼굴이 50% 이상이다 (두 모델 평균, 동점은 나눠 셈. 우연 12.5%)
탐색: 부분 간 후광(다른 부분의 수준이 부분별 어울림을 바꾸는가), 후보 축소 시뮬레이션
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aesthetic_intel import domain_eval as de
from aesthetic_intel import domains as dm
from aesthetic_intel import engine as en
from aesthetic_intel.config import DATA_DIR, RESULTS_DIR
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

DOMAINS = ["B", "L", "H"]
EFFECTS = {"B": (1, 0, 0), "L": (0, 1, 0), "H": (0, 0, 1), "BL": (1, 1, 0), "BH": (1, 0, 1), "LH": (0, 1, 1),
           "BLH": (1, 1, 1)}
HYPOTHESES = {
    "H9-3a": "세 분야 주효과(hi − lo) > 0, 95% CI 하한 > 0 (두 모델)",
    "H9-3b": "상호작용 4개의 |평균 효과| < 0.2 그리고 체계적 효과 제곱합 중 상호작용 비율 < 10% (두 모델)",
    "H9-3c": "(hi,hi,hi)가 8조합 중 조화 1위인 얼굴 비율 ≥ 50% (두 모델 평균, 동점 분할)",
}
K_SIM = [1, 2, 3, 5]
N_SIM = 2000


# ---------------------------------------------------------------- 수준 선택과 합성
def single_fits(lip_run: Path, hair_run: Path) -> dict[str, pd.Series]:
    """분야별 렌더 후보의 두 모델 × 3회 평균 어울림 (원본·재렌더 제외). 색인: 후보 id."""
    brow = en.vlm_ratings()
    lip, hair = de.ratings(lip_run, "lip"), de.ratings(hair_run, "hair")
    out = {}
    for k, v, pat in [("B", brow, r"_[AS]\d+$"), ("L", lip, r"_L\d+$"), ("H", hair, r"_HC\d+$")]:
        s = v[v.image.str.contains(pat)].groupby(["model", "image"]).fit.mean().groupby("image").mean()
        out[k] = s
    return out


def levels(fits: dict[str, pd.Series], faces: list[str]) -> pd.DataFrame:
    rows = []
    for f in faces:
        r = {"face": f}
        for d, s in fits.items():
            x = s[s.index.str.startswith(f + "_")].sort_index()
            r[f"{d}_hi"], r[f"{d}_lo"] = x.idxmax(), x.idxmin()
            r[f"{d}_hi_fit"], r[f"{d}_lo_fit"], r[f"{d}_n"] = float(x.max()), float(x.min()), len(x)
        rows.append(r)
    return pd.DataFrame(rows).set_index("face")


def _rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def compose(out: Path, lv: pd.DataFrame, dirs: dict[str, Path]) -> dict:
    out.mkdir(parents=True)
    info = {"faces": {}, "order": ["H", "L", "B"], "dirs": {k: v.name for k, v in dirs.items()}}
    for f, r in lv.iterrows():
        before = _rgb(dirs["B"] / f"{f}_before.png")
        same = {d: bool(np.array_equal(before, _rgb(dirs[d] / f"{f}_before.png"))) for d in ["L", "H"]}
        diffs = {}
        for d in DOMAINS:
            for lvl in ["hi", "lo"]:
                img = _rgb(dirs[d] / f"{r[f'{d}_{lvl}']}.png")
                diffs[(d, lvl)] = (img, np.any(img != before, axis=2))
        overlap = {}
        for b, l_, h in itertools.product([0, 1], repeat=3):
            sel = {"B": "hi" if b else "lo", "L": "hi" if l_ else "lo", "H": "hi" if h else "lo"}
            canvas = before.copy()
            for d in ["H", "L", "B"]:
                img, m = diffs[(d, sel[d])]
                canvas[m] = img[m]
            Image.fromarray(canvas).save(out / f"{f}_B{b}L{l_}H{h}.png")
        for a_, b_ in [("B", "L"), ("B", "H"), ("L", "H")]:
            overlap[a_ + b_] = int(max((diffs[(a_, x)][1] & diffs[(b_, y)][1]).sum()
                                       for x in ["hi", "lo"] for y in ["hi", "lo"]))
        info["faces"][f] = {"before_identical": same, "max_overlap_px": overlap,
                            "changed_px": {f"{d}_{x}": int(diffs[(d, x)][1].sum()) for d in DOMAINS for x in ["hi", "lo"]}}
    (out / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    lv.to_csv(out / "levels.csv", encoding="utf-8-sig")
    return info


# ---------------------------------------------------------------- 분석
def cell_table(v: pd.DataFrame, col: str) -> pd.DataFrame:
    """(model, face) × 조합 8칸의 3회 평균."""
    v = v.assign(cell=v.image.str.split("_").str[1])
    return v.groupby(["model", "face", "cell"])[col].mean().unstack("cell")


def effects(cells: pd.DataFrame) -> pd.DataFrame:
    """얼굴마다 2^3 요인 효과 (±0.5 부호 대비, 주효과 = hi 평균 − lo 평균)."""
    out = {}
    for name, mask in EFFECTS.items():
        sign = []
        for c in cells.columns:
            b, l_, h = int(c[1]), int(c[3]), int(c[5])
            s = 1
            for flag, x in zip(mask, (b, l_, h), strict=True):
                if flag:
                    s *= 1 if x else -1
            sign.append(s)
        out[name] = (cells * np.array(sign)).sum(axis=1) / 4
    return pd.DataFrame(out)


def boot_ci(x: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    bs = [rng.choice(x, len(x)).mean() for _ in range(de.N_BOOT)]
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def top_share(cells: pd.DataFrame, target: str = "B1L1H1") -> float:
    s = 0.0
    for _, r in cells.iterrows():
        top = r[r == r.max()].index
        s += (target in top) / len(top)
    return s / len(cells)


def simulate(lv: pd.DataFrame, fits: dict[str, pd.Series], beta: dict[str, float], sd_int: float) -> list[dict]:
    """분야별 상위 k개만 남겨 k³ 조합을 평가할 때, 전체 조합의 최선을 놓치는 비율과 손실(조화 점수 단위).

    가정: 조화 = Σ β_d × 단일 분야 어울림 + 조합별 상호작용(정규, SD = sd_int). β·sd_int는 요인 실험에서 추정.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for f in lv.index:
        x = [fits[d][fits[d].index.str.startswith(f + "_")].to_numpy() for d in DOMAINS]
        add = (beta["B"] * x[0][:, None, None] + beta["L"] * x[1][None, :, None] + beta["H"] * x[2][None, None, :])
        order = [np.argsort(-xi, kind="stable") for xi in x]
        for _ in range(N_SIM // 20):
            true = add + rng.normal(0, sd_int, add.shape)
            best = true.max()
            for k in K_SIM:
                sub = true[np.ix_(order[0][:k], order[1][:k], order[2][:k])]
                rows.append({"face": f, "k": k, "hit": bool(np.isclose(sub.max(), best)), "regret": float(best - sub.max()),
                             "evaluated": sub.size, "total": true.size})
    d = pd.DataFrame(rows)
    return d.groupby("k").agg(hit=("hit", "mean"), regret=("regret", "mean"), evaluated=("evaluated", "mean"),
                              total=("total", "mean")).reset_index().to_dict("records")


def analyze(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cdir = DATA_DIR / "renders" / meta["data"]["compose_dir"]
    lv = pd.read_csv(cdir / "levels.csv").set_index("face")
    cinfo = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    v = de.ratings(run_dir, "harmony")
    v.to_csv(run_dir / "ratings.csv", index=False, encoding="utf-8-sig")
    raw = de.raw_calls(run_dir)
    res = {"models": {}}
    eff_all = {}
    for m in de.MODELS:
        vm = v[v.model == m]
        cells = cell_table(vm, "harmony").xs(m, level="model")
        e = effects(cells)
        eff_all[m] = e
        mean = e.mean()
        sys_ss = {k: float(mean[k] ** 2) for k in EFFECTS}
        inter = sum(sys_ss[k] for k in ["BL", "BH", "LH", "BLH"])
        part = {}
        for p, col in [("B", "brow_fit"), ("L", "lip_fit"), ("H", "hair_fit")]:
            pe = effects(cell_table(vm, col).xs(m, level="model")).mean()
            part[col] = {k: float(pe[k]) for k in ["B", "L", "H"]}
        rel = de.within_icc(vm.assign(fit=vm.harmony))
        res["models"][m] = {
            "effects": {k: {"mean": float(mean[k]), "ci": boot_ci(e[k].to_numpy())} for k in EFFECTS},
            "interaction_share": inter / sum(sys_ss.values()), "top_hhh": top_share(cells),
            "part_fit_effects": part, "harmony_icc": rel, "quality_mean": float(vm.image_quality.mean()),
            "cells_mean": cells.mean().round(3).to_dict()}
    both = pd.concat([cell_table(v[v.model == m], "harmony").xs(m, level="model") for m in de.MODELS]).groupby(level=0).mean()
    res["top_hhh_both"] = top_share(both)
    # 후보 축소 시뮬레이션: β = 주효과 / (hi − lo 단일 어울림 차), 상호작용 SD = 가법 모형 잔차에서 반복 잡음을 뺀 값
    fits = single_fits(RESULTS_DIR / meta["data"]["lip_run"], RESULTS_DIR / meta["data"]["hair_run"])
    eb = pd.concat(eff_all.values()).groupby(level=0).mean()
    beta = {d: float((eb[d] / (lv[f"{d}_hi_fit"] - lv[f"{d}_lo_fit"])).median()) for d in DOMAINS}
    resid = []
    for m in de.MODELS:
        cells = cell_table(v[v.model == m], "harmony").xs(m, level="model")
        e = eff_all[m]
        for f, r in cells.iterrows():
            pred = r.mean() + sum(e.loc[f, d] / 2 * np.array([1 if c[1 + 2 * i] == "1" else -1 for c in r.index])
                                  for i, d in enumerate(DOMAINS))
            resid += list(r.to_numpy() - pred)
    rep_sd = float(np.mean([res["models"][m]["harmony_icc"]["rep_sd"] for m in de.MODELS]))
    resid_var = float(np.var(resid, ddof=1) * 8 / 4)  # 얼굴당 8칸 중 자유도 4
    sd_int = float(np.sqrt(max(resid_var - rep_sd ** 2 / 3, 0)))
    sim = simulate(lv, fits, beta, max(sd_int, 0.05))
    pd.DataFrame(sim).to_csv(run_dir / "reduction_sim.csv", index=False, encoding="utf-8-sig")
    h = {
        "H9-3a": all(res["models"][m]["effects"][d]["ci"][0] > 0 for m in de.MODELS for d in DOMAINS),
        "H9-3b": all(all(abs(res["models"][m]["effects"][k]["mean"]) < 0.2 for k in ["BL", "BH", "LH", "BLH"])
                     and res["models"][m]["interaction_share"] < 0.1 for m in de.MODELS),
        "H9-3c": res["top_hhh_both"] >= 0.5,
    }
    expected = len(de.MODELS) * len(lv) * 8 * de.REPEATS
    return {"compose": {"dir": cdir.name, "faces": len(lv),
                        "before_identical_all": all(all(x["before_identical"].values()) for x in cinfo["faces"].values()),
                        "max_overlap_px": {k: max(x["max_overlap_px"][k] for x in cinfo["faces"].values())
                                           for k in ["BL", "BH", "LH"]},
                        "level_gap": {d: float((lv[f"{d}_hi_fit"] - lv[f"{d}_lo_fit"]).mean()) for d in DOMAINS},
                        "candidates_per_face": {d: float(lv[f"{d}_n"].mean()) for d in DOMAINS}},
            "n_ratings": len(v), "expected": expected, "failed_calls": int((~raw.ok.astype(bool)).sum()),
            "model_ids": sorted(raw.model_id.dropna().unique().tolist()), **res,
            "sim": {"beta": beta, "sd_interaction": sd_int, "resid_sd": float(np.sqrt(resid_var)), "rep_sd": rep_sd,
                    "rows": sim},
            "cost": de.cost(raw, per_customer=8),
            "hypotheses": {k: {"claim": HYPOTHESES[k], "supported": bool(val)} for k, val in h.items()}}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lip-run", type=Path)
    ap.add_argument("--hair-run", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--resume", type=Path)
    a = ap.parse_args()
    if a.analyze or a.resume:
        run_dir = a.analyze or a.resume
    else:
        lip_run = a.lip_run or en.latest("*_09_1_lip_*")
        hair_run = a.hair_run or en.latest("*_09_2_hair_*")
        lip_b = DATA_DIR / "renders" / json.loads((lip_run / "run.json").read_text(encoding="utf-8"))["data"]["render_batch"]
        hair_b = DATA_DIR / "renders" / json.loads((hair_run / "run.json").read_text(encoding="utf-8"))["data"]["render_batch"]
        fits = single_fits(lip_run, hair_run)
        faces = sorted(set(en.face_ids()) & {c.split("_")[0] for c in fits["L"].index}
                       & {c.split("_")[0] for c in fits["H"].index})
        lv = levels(fits, faces)
        cdir = DATA_DIR / "renders" / f"09_3_compose_{datetime.now():%Y%m%d_%H%M%S}"
        compose(cdir, lv, {"B": en.RENDER_BATCH, "L": lip_b, "H": hair_b})
        run_dir = start_run(
            "09_3_harmony", models={"vlm": de.MODELS},
            data={"compose_dir": cdir.name, "lip_run": lip_run.name, "hair_run": hair_run.name,
                  "brow_run": en.latest("*_08_2_engines_*").name, "faces": len(faces), "images": len(faces) * 8},
            params={"repeats": de.REPEATS, "detail": de.DETAIL, "prompt_version": dm.HARMONY_VERSION,
                    "prompt_sha": dm.harmony_sha256(), "prices_usd_per_1m": de.PRICES, "price_date": de.PRICE_DATE,
                    "hypotheses": HYPOTHESES})
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cdir = DATA_DIR / "renders" / meta["data"]["compose_dir"]
    if not a.analyze:
        imgs = {p.stem: p for p in sorted(cdir.glob("*_B?L?H?.png"))}
        de.collect(run_dir, "harmony", imgs, a.workers)
    summary = analyze(run_dir)
    finish_run(run_dir, summary=summary)
    print(json.dumps(summary["hypotheses"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
