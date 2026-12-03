"""측정 신뢰도 지표와 부트스트랩 신뢰구간."""

from __future__ import annotations

import numpy as np

N_BOOT = 2000
SEED = 0


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1): 2-way, 절대 일치, 단일 측정 (McGraw & Wong, 1996)."""
    return icc_a1_matrix(np.column_stack([x, y]))


def icc_a1_matrix(data: np.ndarray) -> float:
    """ICC(A,1)의 k회 측정 일반형. data는 (대상 n × 측정 k) 행렬."""
    data = np.asarray(data, dtype=float)
    n, k = data.shape
    grand = data.mean()
    ss_rows = k * ((data.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((data.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((data - grand) ** 2).sum() - ss_rows - ss_cols
    msr, msc = ss_rows / (n - 1), ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def bootstrap_ci(stat, *samples, paired: bool = True) -> tuple[float, float]:
    """백분위 부트스트랩 95% 신뢰구간. paired=True면 같은 인덱스를 함께 재표집한다."""
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        if paired:
            idx = rng.integers(0, len(samples[0]), len(samples[0]))
            vals.append(stat(*(s[idx] for s in samples)))
        else:
            vals.append(stat(*(s[rng.integers(0, len(s), len(s))] for s in samples)))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def agreement(name: str, test: str, x, y) -> dict:
    """두 번 잰 값의 일치도: ICC(A,1)와 CI, 평균 절대 차, 잡음 비율(평균 절대 차 / 얼굴 간 SD)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    sd = float(np.std(x, ddof=1))
    mad = float(np.mean(np.abs(x - y)))
    lo, hi = bootstrap_ci(icc_a1, x, y)
    return {
        "feature": name, "test": test, "n": len(x),
        "icc_a1": icc_a1(x, y),
        "icc_ci_low": lo,
        "icc_ci_high": hi,
        "mean_abs_diff": mad,
        "between_face_sd": sd,
        "noise_ratio": mad / sd if sd > 0 else float("nan"),
    }
