"""09장 입술·헤어 렌더 측정 (03장 측정 파이프라인 재사용: MediaPipe 랜드마크 + SegFormer 얼굴 파싱).

입술 (local 착색: 형태는 바뀌지 않는다)
- 입술 영역은 원본에서 한 번 잡는다(파서 라벨 11 윗입술 + 12 아랫입술). 렌더와 같은 영역을 비교한다
- lip_L·lip_C·lip_h: 영역 평균 Lab의 명도·채도·색상각(도). 색상각이 클수록 노랑 쪽(따뜻함)
- lip_dE: 원본 대비 픽셀별 CIEDE2000 평균 / lip_cover: ΔE00 > 2인 픽셀 비율

헤어 (스타일은 형태가 바뀌므로 이미지마다 다시 잡는다, 라벨 13)
- hair_L·hair_C·hair_h: 머리카락 영역(경계 2px 깎음) 평균 Lab
- hair_area: 면적 / IOD² (IOD = 두 홍채 중심 거리)
- hair_below: 머리카락 최하단이 턱끝보다 얼마나 아래인가 / 얼굴 높이 (길이 대리 지표, 화면 밖이면 잘림)
- hair_width: 머리카락 좌우 폭 / 광대 폭 (볼륨 대리 지표)
- hair_bangs: 이마 영역(눈썹 위 ~ 이마 꼭대기 랜드마크, 눈썹 바깥끝 사이) 중 머리카락 비율

파서의 학습 데이터(CelebAMask-HQ)는 비상업 연구용이다(03장과 같은 제약).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from skimage.color import deltaE_ciede2000, rgb2lab

from .features.brow_seg import FaceParser
from .features.geometry import BROW, FACE, IRIS
from .features.landmarks import LandmarkDetector, load_rgb

LIP_CLASSES = (11, 12)
HAIR_CLASS = 13


def _lab_stats(lab: np.ndarray, prefix: str) -> dict:
    L, a, b = lab[:, 0].mean(), lab[:, 1].mean(), lab[:, 2].mean()
    return {f"{prefix}_L": float(L), f"{prefix}_C": float(np.hypot(a, b)),
            f"{prefix}_h": float(np.degrees(np.arctan2(b, a)))}


class Measurer:
    """랜드마크 검출기와 파서를 한 번만 올려 여러 장을 잰다. with 문으로 사용한다."""

    def __init__(self):
        self.det = LandmarkDetector()
        self.parser = FaceParser()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.det.__exit__(*exc)

    def parse(self, rgb: np.ndarray):
        lm = self.det.detect(rgb)
        if lm is None:
            return None, None
        return lm, self.parser.parse(rgb, lm)

    # ------------------------------------------------------------ 입술
    def lip_region(self, before: np.ndarray) -> np.ndarray | None:
        lm, labels = self.parse(before)
        if lm is None:
            return None
        return np.isin(labels, LIP_CLASSES)

    @staticmethod
    def lip(before: np.ndarray, img: np.ndarray, region: np.ndarray) -> dict:
        lb, li = rgb2lab(before[region] / 255.0), rgb2lab(img[region] / 255.0)
        de = deltaE_ciede2000(lb, li)
        return {**_lab_stats(li, "lip"), "lip_dE": float(de.mean()), "lip_cover": float((de > 2).mean()),
                "lip_px": int(region.sum())}

    # ------------------------------------------------------------ 헤어
    def hair(self, img: np.ndarray) -> dict:
        lm, labels = self.parse(img)
        if lm is None:
            return {"hair_ok": False}
        xy = lm.xy
        iod = float(np.linalg.norm(xy[IRIS["R"]] - xy[IRIS["L"]]))
        top, chin = xy[FACE["top"]], xy[FACE["chin"]]
        face_h = float(chin[1] - top[1])
        cheek_w = float(abs(xy[FACE["cheek_l"]][0] - xy[FACE["cheek_r"]][0]))
        m = labels == HAIR_CLASS
        out = {"hair_ok": bool(m.sum() > 0), "hair_area": float(m.sum() / iod ** 2)}
        if not m.any():
            return out
        core = binary_erosion(m, iterations=2)
        core = core if core.sum() > 50 else m
        out.update(_lab_stats(rgb2lab(img[core] / 255.0), "hair"))
        ys, xs = np.nonzero(m)
        out["hair_below"] = float((ys.max() - chin[1]) / face_h)
        out["hair_width"] = float((xs.max() - xs.min()) / cheek_w)
        out["hair_cut_bottom"] = bool(ys.max() >= img.shape[0] - 2)
        brow_pts = xy[[i for side in BROW.values() for i in side["upper"]]]
        x0, x1 = brow_pts[:, 0].min(), brow_pts[:, 0].max()
        y0, y1 = top[1], brow_pts[:, 1].min()
        if y1 > y0:
            fh = m[int(y0):int(y1), int(x0):int(x1)]
            out["hair_bangs"] = float(fh.mean()) if fh.size else np.nan
        return out


def measure_batch(domain: str, images: dict[str, Path]) -> pd.DataFrame:
    """id → 이미지 경로를 잰다. 입술은 같은 폴더의 <face>_before.png에서 입술 영역을 잡는다. 색인: id."""
    rows = []
    with Measurer() as ms:
        regions: dict[str, np.ndarray | None] = {}
        for cid, path in images.items():
            face = cid.split("_")[0]
            img = load_rgb(path)
            if domain == "lip":
                before = load_rgb(path.parent / f"{face}_before.png")
                if face not in regions:
                    regions[face] = ms.lip_region(before)
                reg = regions[face]
                rows.append({"id": cid, **(ms.lip(before, img, reg) if reg is not None else {})})
            else:
                rows.append({"id": cid, **ms.hair(img)})
    return pd.DataFrame(rows).set_index("id")
