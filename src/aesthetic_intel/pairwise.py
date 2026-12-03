"""쌍 비교 분석: Bradley-Terry 강도 추정, 순환 삼조, 위치 편향 (04-3, 06-2).

Bradley-Terry 모형: P(i가 j보다 선택됨) = s_i / (s_i + s_j).
여기서는 MM 알고리즘(Hunter, 2004)으로 최대우도 강도를 구하고, 모든 항목이 최소 한 번은
이기고 지도록 가상의 무승부 0.5회를 더해(작은 사전분포) 발산을 막는다.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def bradley_terry(wins: np.ndarray, prior: float = 0.5, iters: int = 1000,
                  tol: float = 1e-10) -> np.ndarray:
    """wins[i, j] = i가 j를 이긴 횟수. 반환값은 평균 0으로 맞춘 로그 강도."""
    w = np.asarray(wins, dtype=float).copy()
    n = len(w)
    w += prior * (1 - np.eye(n))
    games = w + w.T
    s = np.ones(n)
    for _ in range(iters):
        denom = (games / (s[:, None] + s[None, :])).sum(axis=1)
        new = w.sum(axis=1) / denom
        new /= np.exp(np.log(new).mean())
        if np.max(np.abs(new - s)) < tol:
            s = new
            break
        s = new
    out = np.log(s)
    return out - out.mean()


def circular_triads(pref: np.ndarray) -> tuple[int, int, float]:
    """한 번씩 비교한 선호 행렬 pref[i, j] = 1(i 선호) 에서 순환 삼조 수.

    반환: (순환 삼조 수, 가능한 최대 수, Kendall 일관성 계수 ζ = 1 − d/d_max).
    """
    n = len(pref)
    d = sum(1 for i, j, k in combinations(range(n), 3)
            if (pref[i, j] and pref[j, k] and pref[k, i]) or (pref[j, i] and pref[k, j] and pref[i, k]))
    d_max = (n**3 - n) / 24 if n % 2 else (n**3 - 4 * n) / 24
    return d, int(d_max), 1 - d / d_max
