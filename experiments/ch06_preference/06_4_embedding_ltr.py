"""06-4 이미지 임베딩과 Learning-to-Rank: 임베딩이 눈썹 디자인을 담는가(실제 렌더) + 순위 학습 비교(가상 시나리오).

    uv sync --extra features --extra ml --extra stats
    uv run python experiments/ch06_preference/06_4_embedding_ltr.py [--reps 100] [--batch data/renders/05_2_...]

1부 (실제 측정, 05-2 렌더 360장)
- CLIP ViT-B/32와 SigLIP B/16(공개 가중치, 커밋 고정)으로 얼굴 전체와 눈썹 주변 정사각형 크롭(원본 사진의 랜드마크로
  잡은 같은 상자를 12후보에 똑같이 적용)을 임베딩한다
- 같은 얼굴의 후보끼리 임베딩을 가운데로 옮겨(얼굴 평균 빼기) 사람 얼굴 차이를 지우고, 디자인 차이만 남긴다
- 디자인 해독: 얼굴별 디자인 S1~S5(150장)의 두께·길이·산 높이·각도를 릿지 회귀로 예측(얼굴 단위 5겹, 교차검증 R²),
  공통 디자인 A1~A5(형태만 다름, 150장)의 형태 5종 분류, A1 vs A6(기법만 다름)의 기법 분류
2부 (가상 시나리오, 06-1·06-2와 같은 세계)
- 신규 고객에게 쓸 공통 순위 모형을 학습용 고객의 어울림 평가(1~7)로 학습하고, 검증 고객의 순위를 맞힌다
  rn_*     : 선형 쌍대 순위 학습(RankNet을 선형 점수로 쓴 것 = 특성 Bradley-Terry). 같은 고객 안에서 평가가 다른 후보 쌍
  lgbm_*   : LightGBM LambdaMART (objective = lambdarank, 나무 200개, 잎 7개, 학습률 0.05, 고정)
  *_design : 디자인 18 + 성분 G·S·E·I (나무는 얼굴 기하 3개 추가)
  *_quad   : 디자인 + 연속 파라미터 제곱 4 + 연속 파라미터 × 얼굴 기하 12 + 성분 (이상점 모형을 표현할 수 있는 선형 모형)
  *_emb    : 임베딩 주성분 16(1부에서 해독 R²가 가장 높은 모델·보기, 라벨 없이 PCA) + 원본 여부 + 성분 (나무는 얼굴 기하 추가)
  pairs_design : 06-2 공통 모형 (쌍 비교로 학습) — 참고
- 지표: NDCG@3·@5, Top-1·Top-3 (참 효용 기준), 검증 쌍 정확도 / π = 0.25·0.5·0.75 / 반복 100회

가설 (실행 전에 고정)
- H4-1 (실제) 눈썹 크롭 임베딩(두 모델 중 해독 R² 평균이 높은 쪽)에서 두께·산 높이의 교차검증 R² ≥ 0.5이고,
  형태 5종 분류 정확도가 우연(0.2)보다 높다 (이항검정 p < 0.01)
- H4-2 (실제) 두 모델 모두 눈썹 크롭의 해독 R²(파라미터 4개 평균)가 얼굴 전체보다 높다
- H4-3 (가상) rn_emb의 NDCG@3이 rn_design보다 0.02 이상 낮지 않다 (평균, 세 시나리오)
- H4-4 (가상) lgbm_design의 NDCG@3이 rn_design보다 높다 (차이 95% 범위가 0 제외, 세 시나리오)
- H4-5 (가상) rn_quad의 NDCG@3이 rn_design보다 높다 (차이 95% 범위가 0 제외, 세 시나리오)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV

from aesthetic_intel import embeddings as emb
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.config import DATA_DIR
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED
from aesthetic_intel.synthetic import load_faces

SCEN = (0.25, 0.5, 0.75)
N_REP, N_FOLD, N_PC = 100, 5, 16
NOP = ("G", "S", "E", "I")
LGB = {"objective": "lambdarank", "n_estimators": 200, "learning_rate": 0.05, "num_leaves": 7,
       "min_child_samples": 10, "deterministic": True, "force_row_wise": True, "verbose": -1}
HYP = {
    "H4-1": "(실제) 눈썹 크롭: 두께·산 높이 R² ≥ 0.5, 형태 5종 분류 > 우연(p < 0.01)",
    "H4-2": "(실제) 두 모델 모두 크롭 R² 평균 > 얼굴 전체",
    "H4-3": "(가상) rn_emb NDCG@3 ≥ rn_design - 0.02 (세 시나리오)",
    "H4-4": "(가상) lgbm_design > rn_design NDCG@3 (세 시나리오)",
    "H4-5": "(가상) rn_quad > rn_design NDCG@3 (세 시나리오)",
}


# ---------------------------------------------------------------- 1부: 임베딩
def image_paths(batch: Path, plan: pd.DataFrame) -> list[Path]:
    return [batch / (f"{r.face_id}_before.png" if r.slot == "before" else f"{r.candidate_id}.png")
            for r in plan.itertuples()]


def embed_all(batch: Path, plan: pd.DataFrame, out: Path) -> dict[str, np.ndarray]:
    """{모델_보기: (360, d)} — 순서는 plan과 같다. data/embeddings에 캐시한다."""
    from aesthetic_intel.features.landmarks import LandmarkDetector, load_rgb

    cache = DATA_DIR / "embeddings" / f"{batch.name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["candidate_id"]) == plan.candidate_id.tolist():
            return {k: z[k] for k in z.files if k != "candidate_id"}
    paths = image_paths(batch, plan)
    boxes = {}
    with LandmarkDetector() as det:
        for fid in plan.face_id.unique():
            lm = det.detect(load_rgb(batch / f"{fid}_before.png"))
            boxes[fid] = emb.brow_box(lm.xy, lm.width, lm.height)
    full = emb.load_images(paths)
    crop = [im.crop(boxes[f]) for im, f in zip(full, plan.face_id, strict=True)]
    crop[0].save(out / "brow_crop_example.png")  # 첫 얼굴(합성 인물) 원본의 크롭 예시
    res = {}
    for key in emb.MODELS:
        with emb.Embedder(key) as e:
            res[f"{key}_full"] = e.embed(full)
            res[f"{key}_brow"] = e.embed(crop)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, candidate_id=plan.candidate_id.to_numpy().astype(str), **res)
    pd.DataFrame([{"face_id": f, "box": b} for f, b in boxes.items()]).to_csv(out / "brow_boxes.csv", index=False)
    return res


def center_within(E: np.ndarray, plan: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    """mask에 해당하는 행만, 같은 얼굴의 평균을 뺀다."""
    out = np.full_like(E, np.nan)
    for fid in plan.face_id.unique():
        m = (plan.face_id == fid).to_numpy() & mask
        out[m] = E[m] - E[m].mean(0)
    return out


def decode(E: np.ndarray, plan: pd.DataFrame, folds: dict[str, int]) -> dict:
    fold = plan.face_id.map(folds).to_numpy()
    render = (plan.slot != "before").to_numpy()
    Ec = center_within(E, plan, render)
    out = {}
    s = (plan.kind == "sampled").to_numpy()
    for k in pf.CONT:
        y = plan[k].astype(float).to_numpy()
        yc = np.full(len(y), np.nan)
        for fid in plan.face_id.unique():  # 표적도 S1~S5 안에서 가운데로
            m = (plan.face_id == fid).to_numpy() & s
            yc[m] = y[m] - y[m].mean()
        pred = np.full(len(y), np.nan)
        for f in range(N_FOLD):
            tr, te = s & (fold != f), s & (fold == f)
            mdl = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Ec[tr], yc[tr])
            pred[te] = mdl.predict(Ec[te])
        out[f"r2_{k}"] = float(1 - np.sum((yc[s] - pred[s]) ** 2) / np.sum(yc[s] ** 2))
    for name, slots, lab in (("shape", ["A1", "A2", "A3", "A4", "A5"], "shape"), ("tech", ["A1", "A6"], "technique")):
        m = plan.slot.isin(slots).to_numpy()
        Ecc = center_within(E, plan, m)
        y = plan[lab].to_numpy()
        hit = []
        for f in range(N_FOLD):
            tr, te = m & (fold != f), m & (fold == f)
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(Ecc[tr], y[tr])
            hit += list(clf.predict(Ecc[te]) == y[te])
        n, c = len(hit), int(np.sum(hit))
        out[f"acc_{name}"] = c / n
        out[f"p_{name}"] = float(binomtest(c, n, 1 / len(slots), alternative="greater").pvalue)
        out[f"n_{name}"] = n
    out["r2_mean"] = float(np.mean([out[f"r2_{k}"] for k in pf.CONT]))
    return out


# ---------------------------------------------------------------- 2부: 순위 학습 (가상)
def build_feats(faces: pf.Faces, d: pf.Draw, fid: str, pcs: np.ndarray) -> dict[str, np.ndarray]:
    X = faces.X.loc[faces.cids[fid]].to_numpy()
    comp = pf.components(d, fid, NOP)
    cont = X[:, 6:10]
    g = np.tile(faces.geom.loc[fid].to_numpy(), (12, 1))
    quad = np.column_stack([cont**2, (cont[:, :, None] * g[:, None, :]).reshape(12, -1)])
    return {"design": np.column_stack([X, comp]), "quad": np.column_stack([X, quad, comp]),
            "emb": np.column_stack([X[:, :1], pcs, comp]),
            "t_design": np.column_stack([X, g, comp]), "t_emb": np.column_stack([X[:, :1], pcs, g, comp])}


def rating_pairs(F: np.ndarray, P: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(12, 1)
    k = P[i] != P[j]
    hi = np.where(P[i] > P[j], i, j)[k]
    lo = np.where(P[i] > P[j], j, i)[k]
    return F[hi] - F[lo]


def one_rep(faces, w, rng, folds, PC, seed) -> list[dict]:
    import lightgbm as lgb

    d = pf.draw(faces, w, rng)
    data = pf.client_data(faces, d)
    feats = {f: build_feats(faces, d, f, PC[f]) for f in faces.face_ids}
    rows = []
    for k in range(N_FOLD):
        tr = [f for f in faces.face_ids if folds[f] != k]
        te_ids = [f for f in faces.face_ids if folds[f] == k]
        wts = {}
        for kind in ("design", "quad", "emb"):
            D = np.vstack([rating_pairs(feats[f][kind], d.P[f]) for f in tr])
            wts[f"rn_{kind}"] = (kind, pf.logit_map(D, np.ones(len(D)), 1.0)[0])
        keep = {f: data[f][3] != "repeat" for f in tr}
        Dp = np.vstack([pf.diff(feats[f]["design"], *data[f][:2])[keep[f]] for f in tr])
        yp = np.concatenate([data[f][2][keep[f]] for f in tr])
        wts["pairs_design"] = ("design", pf.logit_map(Dp, yp, 1.0)[0])
        trees = {}
        for kind in ("t_design", "t_emb"):
            Xt = np.vstack([feats[f][kind] for f in tr])
            yt = np.concatenate([d.P[f] - 1 for f in tr]).astype(int)
            trees["lgbm_" + kind[2:]] = (kind, lgb.LGBMRanker(**LGB, random_state=seed).fit(Xt, yt, group=[12] * len(tr)))
        for fid in te_ids:
            li, ri, yy, sp = data[fid]
            te = sp == "test"
            u = d.u[fid]
            sc = {m: feats[fid][kind] @ wv for m, (kind, wv) in wts.items()}
            sc.update({m: mdl.predict(feats[fid][kind]) for m, (kind, mdl) in trees.items()})
            sc["only_S"] = feats[fid]["design"][:, 19]
            for m, s in sc.items():
                rows.append({"face": fid, "model": m, **pf.ranking_metrics(s, u, li[te], ri[te], yy[te])})
    return rows


def simulate(reps: int, seed: int, faces: pf.Faces, PC: dict) -> pd.DataFrame:
    folds = pafd.face_folds(faces.face_ids, N_FOLD, seed)
    out = []
    for pi in SCEN:
        w = pf.World(personal=pi)
        for r in range(reps):
            rows = one_rep(faces, w, np.random.default_rng([seed, int(pi * 100), r]), folds, PC, seed)
            df = pd.DataFrame(rows).groupby("model").mean(numeric_only=True).reset_index()
            df["scenario"], df["rep"] = pi, r
            out.append(df)
    return pd.concat(out, ignore_index=True)


METRICS = ("acc", "true_acc", "ndcg3", "ndcg5", "top1", "top3")


def summarize(reps: pd.DataFrame):
    rows = []
    for (sc, m), g in reps.groupby(["scenario", "model"]):
        row = {"scenario": sc, "model": m}
        for k in METRICS:
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = pf.ci(g[k])
        rows.append(row)
    pairs = [("rn_emb", "rn_design"), ("lgbm_design", "rn_design"), ("rn_quad", "rn_design"),
             ("lgbm_emb", "lgbm_design"), ("rn_design", "pairs_design"), ("lgbm_design", "rn_quad")]
    drows = []
    for sc, g in reps.groupby("scenario"):
        for metric in ("ndcg3", "top3", "true_acc"):
            p = g.pivot(index="rep", columns="model", values=metric)
            for a, b in pairs:
                m, lo, hi = pf.ci(p[a] - p[b])
                drows.append({"scenario": sc, "metric": metric, "diff": f"{a} - {b}", "mean": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=N_REP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--batch", type=Path, default=None)
    args = ap.parse_args()
    batch = args.batch or max((DATA_DIR / "renders").glob("05_2_*"))
    ids = [f.face_id for f in load_faces()]
    faces = pf.Faces.load(ids)
    run_dir = start_run("06_4_embedding_ltr",
                        models={k: f"{n}@{r[:12]}" for k, (n, r) in emb.MODELS.items()},
                        data={"render_batch": batch.name, "images": len(faces.plan), "clients": 30},
                        params={"world": pf.World().__dict__, "scenarios": SCEN, "reps": args.reps, "pcs": N_PC,
                                "lgbm": LGB, "folds": N_FOLD, "seed": args.seed, "hypotheses": HYP})
    t0 = time.time()
    E = embed_all(batch, faces.plan, run_dir)
    folds = pafd.face_folds(ids, N_FOLD, args.seed)
    dec = {k: decode(v, faces.plan, folds) for k, v in E.items()}
    dec_df = pd.DataFrame(dec).T
    dec_df.to_csv(run_dir / "decode.csv", encoding="utf-8-sig")
    best = max((k for k in dec if k.endswith(("_brow", "_full"))), key=lambda k: dec[k]["r2_mean"])
    all_rows = np.ones(len(faces.plan), bool)
    Ec = center_within(E[best], faces.plan, all_rows)
    pcs = PCA(N_PC, random_state=args.seed).fit(Ec)
    Z = pcs.transform(Ec)
    Z = Z / Z.std(0)
    PC = {f: Z[(faces.plan.face_id == f).to_numpy()] for f in ids}
    minutes_embed = (time.time() - t0) / 60
    reps = simulate(args.reps, args.seed, faces, PC)
    reps.to_csv(run_dir / "reps.csv", index=False, encoding="utf-8-sig")
    summ, diffs = summarize(reps)
    summ.to_csv(run_dir / "summary.csv", index=False, encoding="utf-8-sig")
    diffs.to_csv(run_dir / "diffs.csv", index=False, encoding="utf-8-sig")
    minutes = (time.time() - t0) / 60
    dd = diffs.set_index(["scenario", "metric", "diff"])
    ss = summ.set_index(["scenario", "model"])
    brow_best = max((k for k in dec if k.endswith("_brow")), key=lambda k: dec[k]["r2_mean"])
    db = dec[brow_best]
    verdict = {
        "H4-1": db["r2_thickness"] >= 0.5 and db["r2_archHeight"] >= 0.5 and db["p_shape"] < 0.01,
        "H4-2": all(dec[f"{m}_brow"]["r2_mean"] > dec[f"{m}_full"]["r2_mean"] for m in emb.MODELS),
        "H4-3": all(ss.loc[(s, "rn_emb")].ndcg3 >= ss.loc[(s, "rn_design")].ndcg3 - 0.02 for s in SCEN),
        "H4-4": all(dd.loc[(s, "ndcg3", "lgbm_design - rn_design")].lo > 0 for s in SCEN),
        "H4-5": all(dd.loc[(s, "ndcg3", "rn_quad - rn_design")].lo > 0 for s in SCEN),
    }
    verdict = {k: bool(v) for k, v in verdict.items()}
    finish_run(run_dir, {"minutes": round(minutes, 2), "minutes_embed_decode": round(minutes_embed, 2),
                         "decode": dec, "embedding_for_ltr": best, "pca_var_ratio": float(pcs.explained_variance_ratio_.sum()),
                         "summary": summ.round(4).to_dict(orient="records"),
                         "diffs": diffs.round(4).to_dict(orient="records"), "verdict": verdict})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(dec_df.round(3).to_string())
    print("순위 학습에 쓴 임베딩:", best, "PCA 설명 분산", round(float(pcs.explained_variance_ratio_.sum()), 3))
    cols = ["scenario", "model", "acc", "true_acc", "ndcg3", "ndcg5", "top1", "top3"]
    print(summ[cols].round(3).to_string(index=False))
    print(diffs.round(3).to_string(index=False))
    print(json.dumps(verdict, ensure_ascii=False))
    for h, v in verdict.items():
        print(h, "지지" if v else "기각", "—", HYP[h])
    print(f"\n{minutes:.1f}분, 결과: {run_dir.relative_to(run_dir.parents[1])}")


if __name__ == "__main__":
    main()
