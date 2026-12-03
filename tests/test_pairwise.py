import numpy as np

from aesthetic_intel.pairwise import bradley_terry, circular_triads


def test_bradley_terry_recovers_order():
    rng = np.random.default_rng(0)
    true = np.linspace(-1.5, 1.5, 6)
    w = np.zeros((6, 6))
    for _ in range(600):
        i, j = rng.choice(6, 2, replace=False)
        if rng.random() < 1 / (1 + np.exp(true[j] - true[i])):
            w[i, j] += 1
        else:
            w[j, i] += 1
    s = bradley_terry(w)
    assert abs(s.mean()) < 1e-9
    assert (np.argsort(s) == np.arange(6)).all()


def test_circular_triads():
    order = np.arange(5)
    pref = (order[:, None] > order[None, :]).astype(int)
    assert circular_triads(pref) == (0, 5, 1.0)  # n=5: 최대 (n³−n)/24 = 5
    pref[0, 4], pref[4, 0] = 1, 0  # 가장 약한 0이 가장 강한 4를 이김 → 순환 발생
    d, _dmax, zeta = circular_triads(pref)
    assert d > 0 and zeta < 1
