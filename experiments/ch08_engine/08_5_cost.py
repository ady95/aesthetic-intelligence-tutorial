"""08-5 통합 엔진의 성능과 비용: 단계별 시간·API 비용·GPU 사용량, 비용 대비 성능.

    uv sync --extra features --extra ml --extra ontology
    uv run python experiments/ch08_engine/08_5_cost.py

1부 단계별 실측 (고객 1명 = 후보 12장. 얼굴 3명 × 12장 = 36장으로 잰다)
  - CV 측정: MediaPipe 랜드마크 + 눈썹 분할(SegFormer 얼굴 분할) + 형태·색 특성 (GPU / CPU)
  - 규칙 G·목표 I: 온톨로지 추론 + 강도 (후보 360개)
  - 결합: 공통 가중치 학습(Full, 학습 고객 24명) · 고객 1명 예측·순위 (쌍 32개)
  - API: 08-3 기록 / VLM: 08-2 호출 기록 (지연·토큰·비용) / 렌더: 05-2 manifest (지연, 비용은 기록 없음)
  - 임베딩 경로(06-4, 엔진 v0.1은 쓰지 않음): CLIP·SigLIP 12장 GPU 시간과 최대 메모리
2부 비용 대비 성능: 08-4 결과(true_acc, 개인 모형은 n = 32)와 고객 1명당 API 비용·필요한 사람 데이터

가설 (실행 전에 고정)
- H5-1 VLM을 뺀 엔진 계산(CV 측정 GPU + 규칙·목표 + 결합 예측·순위)이 고객 1명에 5초 미만이다
- H5-2 고객 1명 평가 시간(렌더 제외)에서 VLM 단계(12회, 동시 8개 = 2라운드 × 지연 중앙값)가 50%를 넘는다
- H5-3 ν ≤ 0.3의 모든 π에서 Full − (Full − V)의 true_acc(n = 32) 차이가 0.005 미만이고, ν ≥ 0.6의 모든 π에서 0.01 이상이다
- H5-4 임베딩 경로: 후보 12장 임베딩이 1초 미만, 최대 GPU 메모리 4 GB 미만이다 (두 모델 각각)
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from aesthetic_intel import engine as en
from aesthetic_intel import pafd
from aesthetic_intel import preference as pf
from aesthetic_intel.records import finish_run, start_run
from aesthetic_intel.reliability import SEED

TIME_FACES = ("F01", "F07", "M05")
HYP = {
    "H5-1": "VLM 제외 엔진 계산(CV GPU + 규칙·목표 + 결합·순위) 고객 1명 < 5초",
    "H5-2": "VLM 단계(2라운드 × 지연 중앙값) > 고객 1명 평가 시간(렌더 제외)의 50%",
    "H5-3": "ν≤0.3: Full − (−V) < 0.005, ν≥0.6: ≥ 0.01 (true_acc, n=32, 모든 π)",
    "H5-4": "임베딩 12장 < 1초, 최대 GPU 메모리 < 4 GB (CLIP·SigLIP 각각)",
}
# 모형별 입력: API 비용이 드는 VLM, 필요한 사람 데이터
NEEDS = {
    "M0": ("", "일반 평가자"), "M1": ("terra", ""), "M1s": ("sol", ""), "M2": ("", ""), "M3": ("", "학습 고객 쌍"),
    "M4": ("terra", "학습 고객 쌍"), "M5": ("terra", "학습 고객 쌍·전문가"),
    "M6": ("terra", "학습 고객 쌍·전문가·고객 본인"), "M7": ("terra", "학습 고객 쌍·전문가·고객 본인"),
    "Full": ("terra", "학습 고객 쌍·전문가·일반 평가자·고객 본인"),
    "-V": ("", "학습 고객 쌍·전문가·일반 평가자·고객 본인"),
}


def cv_timing(device: str) -> dict:
    import torch

    from aesthetic_intel.features import LandmarkDetector, extract, load_rgb
    from aesthetic_intel.features.brow_seg import FaceParser
    from aesthetic_intel.features.seg_shape import shape_color_features

    paths = [en.RENDER_BATCH / f"{c}.png" for f in TIME_FACES
             for c in en.plan([f]).candidate_id if not c.endswith("_before")] + \
        [en.RENDER_BATCH / f"{f}_before.png" for f in TIME_FACES]
    t_load = time.perf_counter()
    parser = FaceParser(device=device)
    load_s = time.perf_counter() - t_load
    times = []
    with LandmarkDetector() as det:
        rgb = load_rgb(paths[0])
        extract(rgb, det, parser)  # 예열 (첫 호출 제외)
        if device == "cuda":
            torch.cuda.synchronize()
        for p in paths:
            rgb = load_rgb(p)
            t = time.perf_counter()
            feats, lm, labels = extract(rgb, det, parser)
            if lm is not None:
                shape_color_features(rgb, lm, labels, feats)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
    return {"device": device, "images": len(paths), "per_image_s_median": float(np.median(times)),
            "per_customer_s": float(np.median(times) * 12), "model_load_s": load_s}


def embed_timing() -> list[dict]:
    import torch

    from aesthetic_intel.embeddings import MODELS, Embedder, load_images

    paths = [en.RENDER_BATCH / f"{c}.png" for c in en.plan(["F01"]).candidate_id]
    ims = load_images(paths)
    out = []
    for key in MODELS:
        torch.cuda.reset_peak_memory_stats()
        with Embedder(key, device="cuda") as e:
            e.embed(ims[:2])  # 예열
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                t = time.perf_counter()
                e.embed(ims)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            peak = torch.cuda.max_memory_allocated() / 2**30
        out.append({"model": key, "images": len(ims), "s_median": float(np.median(ts)), "peak_gb": float(peak)})
    return out


def engine_timing() -> dict:
    t = time.perf_counter()
    P, R, F = en.plan(), en.render_table(), en.face_table()
    rs = en.reasoner(F)
    en.ontology_scores(rs, P, R, F)
    en.measured_intensity(P, R, F)
    rule_s = time.perf_counter() - t
    # 결합: 08-4와 같은 세계 하나 (ν = 0.3, π = 0.5)에서 Full 학습·예측 시간
    ids = en.face_ids()
    faces = pf.Faces.load(ids)
    v = en.vlm_ratings()
    V = {f: en.vlm_signal(v, "gpt-6.1-terra", (0,), faces.cids[f]) for f in ids}
    d = pf.draw(faces, pf.World(personal=0.5), np.random.default_rng([SEED, 85]))
    data = pf.client_data(faces, d)
    blocks = ("X", "XG", "V", "E", "P", "I", "G", "S")
    Fm = {f: en.features(blocks, faces.X.loc[faces.cids[f]].to_numpy(), faces.geom.loc[f].to_numpy(),
                         {"G": d.G[f], "S": d.Sg[f], "E": d.E[f], "P": d.P[f], "I": d.I[f], "V": V[f]}) for f in ids}
    folds = pafd.face_folds(ids, 5, SEED)
    tr = [f for f in ids if folds[f] != 0]
    fit_ts = []
    for _ in range(5):
        t = time.perf_counter()
        mod = en.Model(blocks, names=Fm[ids[0]][1]).fit({f: Fm[f][0] for f in ids}, data, tr)
        fit_ts.append(time.perf_counter() - t)
    pred_ts = []
    for f in ids:
        li, ri, yy, sp = data[f]
        tri = np.flatnonzero(sp == "train")[:32]
        t = time.perf_counter()
        pred = mod.predict(Fm[f][0], Fm[f][1], Fm[f][2], (li[tri], ri[tri], yy[tri]))
        np.argsort(-pred.score, kind="stable")
        pred_ts.append(time.perf_counter() - t)
    return {"rule_intensity_360_s": rule_s, "rule_per_customer_s": rule_s / 360 * 12,
            "fit_s_median": float(np.median(fit_ts)), "predict_ms_median": float(np.median(pred_ts) * 1000)}


def cost_performance(vcost: dict) -> tuple[pd.DataFrame, dict]:
    tab = pd.read_csv(en.latest("*_08_4_model_compare_*") / "summary_table.csv")
    personal = {"M6", "M7", "Full", "-V", "-CV", "-E", "-P", "-I", "-G"}
    tab = tab[((tab.model.isin(personal)) & (tab.n == 32)) | ((~tab.model.isin(personal)) & (tab.n == 0))]
    tab = tab[tab.model.isin(NEEDS)].copy()
    tab["vlm"] = tab.model.map(lambda m: NEEDS[m][0])
    tab["human"] = tab.model.map(lambda m: NEEDS[m][1])
    tab["usd_per_customer"] = tab.vlm.map({"": 0.0, "terra": vcost["gpt-6.1-terra"]["usd_per_customer_1call"],
                                           "sol": vcost["gpt-6.1-sol"]["usd_per_customer_1call"]})
    pareto = {}
    for (nu, pi), g in tab.groupby(["nu", "pi"]):
        g = g.sort_values(["usd_per_customer", "true_acc"], ascending=[True, False])
        front, best = [], -1.0
        for _, r in g.iterrows():
            if r.true_acc > best + 1e-12:
                front.append(r.model)
                best = r.true_acc
        pareto[f"nu={nu},pi={pi}"] = front
    tab["pareto"] = [m in pareto[f"nu={nu},pi={pi}"] for m, nu, pi in zip(tab.model, tab.nu, tab.pi, strict=True)]
    return tab, pareto


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_dir = start_run("08_5_cost", models={"engine": en.VERSION},
                        data={"render_batch": en.RENDER_BATCH.name, "time_faces": TIME_FACES},
                        params={"hypotheses": HYP})
    t0 = time.time()
    cv = [cv_timing("cuda"), cv_timing("cpu")]
    emb = embed_timing()
    eng = engine_timing()
    s82 = json.loads((en.latest("*_08_2_engines_*") / "run.json").read_text(encoding="utf-8"))["summary"]
    s83 = json.loads((en.latest("*_08_3_ranking_api_*") / "run.json").read_text(encoding="utf-8"))["summary"]
    vcost = s82["cost"]
    manifest = json.loads((en.RENDER_BATCH / "manifest.json").read_text(encoding="utf-8"))
    rl = np.array([r["latencyMs"] for r in manifest["rows"] if r.get("accepted")], float) / 1000
    render = {"renders": len(rl), "latency_s_median": float(np.median(rl)), "batch_minutes": manifest["minutes"],
              "workers": 2, "cost": "기록 없음"}
    vlm_stage = 2 * vcost["gpt-6.1-terra"]["latency_ms_median"] / 1000
    non_vlm = cv[0]["per_customer_s"] + eng["rule_per_customer_s"] + eng["predict_ms_median"] / 1000 + \
        s83["api"]["latency_ms"]["median"] / 1000
    stage = pd.DataFrame([
        {"stage": "CV 측정 (GPU)", "s_per_customer": cv[0]["per_customer_s"], "usd_per_customer": 0.0},
        {"stage": "CV 측정 (CPU)", "s_per_customer": cv[1]["per_customer_s"], "usd_per_customer": 0.0},
        {"stage": "규칙 G·목표 I", "s_per_customer": eng["rule_per_customer_s"], "usd_per_customer": 0.0},
        {"stage": "결합 예측·순위", "s_per_customer": eng["predict_ms_median"] / 1000, "usd_per_customer": 0.0},
        {"stage": "API 응답 (08-3)", "s_per_customer": s83["api"]["latency_ms"]["median"] / 1000, "usd_per_customer": 0.0},
        {"stage": "VLM terra 12회 (동시 8)", "s_per_customer": vlm_stage,
         "usd_per_customer": vcost["gpt-6.1-terra"]["usd_per_customer_1call"]},
        {"stage": "VLM sol 12회 (동시 8)", "s_per_customer": 2 * vcost["gpt-6.1-sol"]["latency_ms_median"] / 1000,
         "usd_per_customer": vcost["gpt-6.1-sol"]["usd_per_customer_1call"]},
        {"stage": "렌더 11장 (05-2, 작업자 2)", "s_per_customer": float(np.median(rl)) * 11 / 2, "usd_per_customer": np.nan},
    ])
    stage.to_csv(run_dir / "stage_cost.csv", index=False, encoding="utf-8-sig")
    tab, pareto = cost_performance(vcost)
    tab.to_csv(run_dir / "cost_performance.csv", index=False, encoding="utf-8-sig")

    def full_gap(nu, pi):
        g = tab[(tab.nu == nu) & (tab.pi == pi)].set_index("model").true_acc
        return float(g["Full"] - g["-V"])

    gaps = {f"nu={nu},pi={pi}": full_gap(nu, pi) for nu in sorted(tab.nu.unique()) for pi in sorted(tab.pi.unique())}
    h = {
        "H5-1": bool(non_vlm < 5),
        "H5-2": bool(vlm_stage / (vlm_stage + non_vlm) > 0.5),
        "H5-3": bool(all(full_gap(nu, pi) < 0.005 for nu in (0.0, 0.3) for pi in (0.25, 0.5, 0.75))
                     and all(full_gap(nu, pi) >= 0.01 for nu in (0.6, 1.0) for pi in (0.25, 0.5, 0.75))),
        "H5-4": bool(all(e["s_median"] < 1 and e["peak_gb"] < 4 for e in emb)),
    }
    summary = {"cv": cv, "embedding": emb, "engine": eng, "render": render, "vlm_cost": vcost,
               "non_vlm_s_per_customer": non_vlm, "vlm_stage_s": vlm_stage,
               "vlm_share": vlm_stage / (vlm_stage + non_vlm), "full_minus_noV": gaps, "pareto": pareto,
               "hypotheses": {k: {"claim": HYP[k], "supported": v} for k, v in h.items()},
               "elapsed_min": round((time.time() - t0) / 60, 1)}
    finish_run(run_dir, summary=summary)
    print(json.dumps({k: summary[k] for k in ("cv", "embedding", "engine", "non_vlm_s_per_customer", "vlm_stage_s",
                                              "full_minus_noV", "pareto", "hypotheses")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
