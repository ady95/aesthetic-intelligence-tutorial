"""05-1 PAFD v0.1 A단계 설계: 후보 360장, 평가자 배정, 분할을 만들고 설계 요구사항을 검사한다.

사람 평가는 아직 없다. 평가 정밀도는 가상 시나리오(분산 비율을 가정한 시뮬레이션)로만 확인한다.

    uv run python experiments/ch05_dataset/05_1_pafd_design.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aesthetic_intel import pafd
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.synthetic import load_faces

N_EXPERT, N_GENERAL = 5, 30
EXPERT_RETEST, GENERAL_RETEST = 3, 1  # 재평가 얼굴 블록 수 (평가자당)
SD_SLOTS = ["before", *pafd.ANCHORS]  # 의미 변별 척도를 묻는 후보 (얼굴당 7장)
N_SIM = 500
# 가상 시나리오: 한 평가자 한 번의 어울림 점수 분산 중 "합의된 판단" 몫(ICC(1) 참값).
# 합의된 판단은 얼굴 50%, 디자인 20%, 얼굴×디자인 30%로 나누고, 나머지는 평가자 엄격도 0.1 + 잡음.
SCENARIOS = {"low": 0.2, "mid": 0.4, "high": 0.6}
CONSENSUS_SPLIT = {"face": 0.5, "design": 0.2, "inter": 0.3}
RATER_VAR = 0.1


# ---------------------------------------------------------------- 계획
def build(face_ids: list[str]) -> dict[str, pd.DataFrame]:
    faces = pd.DataFrame({"face_id": face_ids, "stage": "A", "source": "synthetic_v1",
                          "consent_version": ""})
    cand = pafd.candidate_plan(face_ids)
    experts = [f"E{i + 1:02d}" for i in range(N_EXPERT)]
    general = [f"G{i + 1:02d}" for i in range(N_GENERAL)]
    raters = pd.DataFrame({"rater_id": experts + general,
                           "role": ["expert"] * N_EXPERT + ["general"] * N_GENERAL,
                           "consent_version": "rater_v1"})
    a_exp = pafd.add_retest(pafd.full_assignment(experts, face_ids), EXPERT_RETEST, seed=1)
    a_gen = pafd.add_retest(pafd.cyclic_assignment(general, face_ids), GENERAL_RETEST, seed=2)
    assign = pd.concat([a_exp, a_gen], ignore_index=True)
    rng = np.random.default_rng(3)
    assign["order_seed"] = rng.integers(0, 2**31 - 1, len(assign))
    return {"faces": faces, "candidates": cand, "raters": raters, "assignments": assign}


# ---------------------------------------------------------------- 요구사항 검사
def check_design(t: dict[str, pd.DataFrame]) -> dict:
    cand, assign, raters = t["candidates"], t["assignments"], t["raters"]
    role = raters.set_index("rater_id").role
    a1 = assign[assign.session == 1].assign(role=lambda d: d.rater_id.map(role))
    gen = a1[a1.role == "general"]
    per_face = gen.groupby("face_id").rater_id.nunique()
    per_rater = gen.groupby("rater_id").face_id.nunique()
    # 두 일반 평가자가 함께 본 얼굴 수
    sets = gen.groupby("rater_id").face_id.agg(set)
    shared = [len(sets.iloc[i] & sets.iloc[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    anchors = cand[cand.kind == "anchor"]
    anchor_cols = ["slot", "technique", "shape", "thickness", "length", "archHeight", "angle", "pigment"]
    s = cand[cand.kind == "sampled"]
    cont = list(pafd.SAMPLED_RANGES)
    corr = s[cont].corr(method="spearman").to_numpy()
    off = np.abs(corr[~np.eye(len(cont), dtype=bool)])
    return {
        "R1_candidates_per_face": cand.groupby("face_id").size().unique().tolist(),
        "R1_kinds": cand.kind.value_counts().to_dict(),
        "R2_general_raters_per_face": sorted(per_face.unique().tolist()),
        "R2_faces_per_general_rater": sorted(per_rater.unique().tolist()),
        "R2_max_shared_faces_between_raters": int(max(shared)),
        "R2_rater_pairs_sharing_a_face": float(np.mean(np.array(shared) > 0)),
        "R2_connected_general": pafd.is_connected(gen),
        # 1차 수집: 한 명 건너 15명(G01, G03, …)만으로 얼굴마다 평가자가 몇 명 모이는가 (ICC 중간 추정 시점)
        "R2_first_wave_raters_per_face": sorted(
            gen[gen.rater_id.isin(sorted(gen.rater_id.unique())[::2])]
            .groupby("face_id").rater_id.nunique().reindex(sorted(gen.face_id.unique())).fillna(0)
            .astype(int).unique().tolist()),
        "R3_anchor_identical_across_faces": int(anchors[anchor_cols].drop_duplicates().shape[0]) == len(pafd.ANCHORS),
        "R4_sampled_n": len(s), "R4_sampled_unique": int(s[cont + ["shape", "technique", "pigment"]]
                                                         .drop_duplicates().shape[0]),
        "R4_range": {k: [float(s[k].min()), float(s[k].max())] for k in cont},
        "R4_max_abs_param_corr": float(off.max()), "R4_mean_abs_param_corr": float(off.mean()),
        "R4_shape_counts": s["shape"].value_counts().to_dict(),
        "R4_technique_counts": s.technique.value_counts().to_dict(),
        "R4_pigment_counts": s.pigment.value_counts().to_dict(),
        "validate": {k: pafd.validate(k, v) for k, v in t.items()},
    }


def workload(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """역할별 평가 건수. 한 얼굴 블록 = 후보 12장 절대 평가 + 최선·최악 선택 1회."""
    role = t["raters"].set_index("rater_id").role
    a = t["assignments"].assign(role=lambda d: d.rater_id.map(role))
    rows = []
    for (r, sess), g in a.groupby(["role", "session"]):
        blocks = len(g)
        rows.append({"role": r, "session": sess, "raters": g.rater_id.nunique(), "blocks": blocks,
                     "images": blocks * 12, "sd_images": blocks * len(SD_SLOTS) if sess == 1 else 0,
                     "best_worst": blocks, "images_per_rater": blocks * 12 // g.rater_id.nunique()})
    return pd.DataFrame(rows)


def split_checks(t: dict[str, pd.DataFrame]) -> dict:
    """얼굴 단위 분할과 쌍 분할의 누출 검사. 쌍 분할은 B단계 형식의 가상 쌍으로 시험한다."""
    folds = pafd.face_folds(t["faces"].face_id.tolist(), k=5)
    cand = t["candidates"].assign(fold=lambda d: d.face_id.map(folds))
    face_leaks = [pafd.leakage(cand[cand.fold != k], cand[cand.fold == k]).faces_in_both for k in range(5)]
    # 무작위 행 분할 (나쁜 예): 같은 얼굴의 후보가 학습·검증에 흩어진다
    rnd = np.random.default_rng(0).random(len(cand)) < 0.2
    naive_face = pafd.leakage(cand[~rnd], cand[rnd]).faces_in_both
    # 가상 고객 50명 × 쌍 12개, 그중 절반은 좌우를 바꿔 한 번 더 물음 (B단계 고객별 쌍 비교 형식)
    rng = np.random.default_rng(1)
    rows = []
    for c in range(50):
        slots = [f"c{c:02d}_{k}" for k in range(12)]
        for i in range(12):
            a, b = rng.choice(slots, 2, replace=False)
            rows.append({"rater_id": f"C{c:02d}", "left": a, "right": b})
            if i % 2 == 0:
                rows.append({"rater_id": f"C{c:02d}", "left": b, "right": a})
    pairs = pd.DataFrame(rows)
    side = pafd.pair_split(pairs)
    good = pafd.leakage(pairs[side == "train"], pairs[side == "val"]).pairs_in_both
    naive = np.random.default_rng(2).random(len(pairs)) < 0.2
    bad = pafd.leakage(pairs[~naive], pairs[naive]).pairs_in_both
    return {"face_folds_sizes": pd.Series(folds).value_counts().sort_index().tolist(),
            "face_leaks_per_fold": face_leaks, "naive_row_split_face_leaks": naive_face,
            "pair_rows": len(pairs), "pair_split_val_rows": int((side == "val").sum()),
            "pair_split_leaks": good, "naive_pair_split_leaks": bad}


# ---------------------------------------------------------------- 가상 시나리오 시뮬레이션
def _icc1(y: np.ndarray) -> float:
    """이미지 × k 평가 행렬의 ICC(1) (일원 분산분석, 평가자가 이미지마다 다를 때)."""
    n, k = y.shape
    msb = k * y.mean(axis=1).var(ddof=1)
    msw = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def simulate(t: dict[str, pd.DataFrame], icc_true: float, rng: np.random.Generator) -> dict:
    cand = t["candidates"]
    faces = t["faces"].face_id.tolist()
    slots = cand.slot.unique().tolist()
    nf, ns = len(faces), len(slots)
    c = icc_true / (1 - icc_true) * (1.0 + RATER_VAR) if icc_true < 1 else 1.0  # 잡음 분산 1 기준
    face = rng.normal(0, np.sqrt(c * CONSENSUS_SPLIT["face"]), nf)
    design = rng.normal(0, np.sqrt(c * CONSENSUS_SPLIT["design"]), ns)
    inter = rng.normal(0, np.sqrt(c * CONSENSUS_SPLIT["inter"]), (nf, ns))
    truth = face[:, None] + design[None, :] + inter
    role = t["raters"].set_index("rater_id").role
    a = t["assignments"][t["assignments"].session == 1]
    out = {}
    for r in ("general", "expert"):
        g = a[a.rater_id.map(role) == r]
        sev = {rid: rng.normal(0, np.sqrt(RATER_VAR)) for rid in g.rater_id.unique()}
        fi = {f: i for i, f in enumerate(faces)}
        by_face = g.groupby("face_id").rater_id.agg(list)
        y = np.stack([[truth[fi[f], s] + sev[rid] + rng.normal()
                       for rid in by_face[f]] for f in faces for s in range(ns)])
        mean = y.mean(axis=1)
        tr = truth.reshape(-1)
        w = lambda v: (v.reshape(nf, ns) - v.reshape(nf, ns).mean(axis=1, keepdims=True)).reshape(-1)
        out[r] = {"icc1_hat": _icc1(y), "rel_mean": float(np.corrcoef(mean, tr)[0, 1] ** 2),
                  "rho_within": float(stats.spearmanr(w(mean), w(tr)).statistic)}
    return out


def precision(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, icc in SCENARIOS.items():
        rng = np.random.default_rng(10)
        sims = [simulate(t, icc, rng) for _ in range(N_SIM)]
        for r in ("general", "expert"):
            est = np.array([s[r]["icc1_hat"] for s in sims])
            rel = np.array([s[r]["rel_mean"] for s in sims])
            rw = np.array([s[r]["rho_within"] for s in sims])
            k = 5
            rows.append({"scenario": name, "icc_true": icc, "role": r,
                         "icc_hat_mean": est.mean(), "icc_hat_lo": np.percentile(est, 2.5),
                         "icc_hat_hi": np.percentile(est, 97.5),
                         "rel_mean5": rel.mean(), "spearman_brown_5": k * icc / (1 + (k - 1) * icc),
                         "rho_within_median": float(np.median(rw)),
                         "rho_within_lo": float(np.percentile(rw, 2.5))})
    return pd.DataFrame(rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", type=Path, default=None, help="저장된 계획 폴더를 다시 검사")
    args = ap.parse_args()
    face_ids = [f.face_id for f in load_faces()]
    run_dir = args.analyze or start_run(
        "05_1_pafd_design", models={"schema": pafd.SCHEMA_VERSION},
        data={"faces": "synthetic_v1 (NEG_* 제외)", "n_faces": len(face_ids)},
        params={"n_expert": N_EXPERT, "n_general": N_GENERAL, "offsets": pafd.OFFSETS,
                "expert_retest_blocks": EXPERT_RETEST, "general_retest_blocks": GENERAL_RETEST,
                "anchors": pafd.ANCHORS, "sampled_ranges": pafd.SAMPLED_RANGES,
                "n_sampled": pafd.N_SAMPLED, "sd_slots": SD_SLOTS, "n_sim": N_SIM,
                "scenarios": SCENARIOS, "consensus_split": CONSENSUS_SPLIT, "rater_var": RATER_VAR})
    t = build(face_ids)
    plan = run_dir / "pafd_plan"
    plan.mkdir(exist_ok=True)
    for k, v in t.items():
        v.to_csv(plan / f"{k}.csv", index=False, encoding="utf-8-sig")
    (plan / "schema.json").write_text(json.dumps({"version": pafd.SCHEMA_VERSION, "tables": pafd.TABLES,
                                                  "sd_scales": pafd.SD_SCALES, "ranges": pafd.RANGES},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    design = check_design(t)
    wl = workload(t)
    splits = split_checks(t)
    prec = precision(t)
    wl.to_csv(run_dir / "workload.csv", index=False, encoding="utf-8-sig")
    prec.to_csv(run_dir / "precision.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(json.dumps({"design": design, "splits": splits}, ensure_ascii=False, indent=1, default=str))
    print("\n== workload\n", wl.to_string())
    print("\n== precision (가상 시나리오)\n", prec.round(3).to_string())
    finish_run(run_dir, {"design": design, "splits": splits, "workload": wl.to_dict("records"),
                         "precision": prec.round(4).to_dict("records")})
    print(f"\n결과: {run_dir}")


if __name__ == "__main__":
    main()
