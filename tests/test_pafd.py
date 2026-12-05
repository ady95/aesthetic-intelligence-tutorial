import pandas as pd

from aesthetic_intel import pafd

FACES = [f"F{i:02d}" for i in range(30)]


def test_candidate_plan_structure():
    c = pafd.candidate_plan(FACES[:3])
    assert (c.groupby("face_id").size() == 12).all()
    assert c.candidate_id.is_unique
    a = c[c.kind == "anchor"].drop(columns=["candidate_id", "face_id"]).drop_duplicates()
    assert len(a) == len(pafd.ANCHORS)  # 공통 디자인은 얼굴마다 같다
    s = c[c.kind == "sampled"]
    for k, (lo, hi) in pafd.SAMPLED_RANGES.items():
        assert s[k].between(lo, hi).all()
    assert pafd.validate("candidates", c) == []


def test_latin_hypercube_one_per_stratum():
    import numpy as np

    x = pafd.latin_hypercube(5, {"t": (0.0, 1.0)}, np.random.default_rng(0)).t
    assert sorted((x * 5).astype(int)) == [0, 1, 2, 3, 4]


def test_cyclic_assignment_balanced_and_connected():
    raters = [f"G{i:02d}" for i in range(30)]
    a = pafd.cyclic_assignment(raters, FACES)
    assert (a.groupby("face_id").rater_id.nunique() == 5).all()
    assert (a.groupby("rater_id").face_id.nunique() == 5).all()
    assert pafd.is_connected(a)
    sets = a.groupby("rater_id").face_id.agg(set).tolist()
    assert max(len(x & y) for i, x in enumerate(sets) for y in sets[i + 1:]) <= 1
    r = pafd.add_retest(a, 1)
    assert (r[r.session == 2].groupby("rater_id").size() == 1).all()


def test_splits_have_no_leakage():
    folds = pafd.face_folds(FACES, k=5)
    df = pd.DataFrame({"face_id": FACES * 2})
    df["fold"] = df.face_id.map(folds)
    assert pafd.leakage(df[df.fold != 0], df[df.fold == 0]).ok
    pairs = pd.DataFrame({"rater_id": ["C1"] * 4, "left": ["a", "b", "a", "c"], "right": ["b", "a", "c", "a"]})
    side = pafd.pair_split(pairs, val_frac=0.5)
    # 같은 쌍의 두 순서는 같은 쪽에 들어간다
    assert side.iloc[0] == side.iloc[1] and side.iloc[2] == side.iloc[3]
    assert pafd.leakage(pairs[side == "train"], pairs[side == "val"]).ok


def test_validate_ranges_and_roles():
    r = pd.DataFrame({"rater_id": ["x"], "candidate_id": ["F00_A1"], "session": [1],
                      "fit": [8], "image_quality": [3], "sd_soft": [2.5]})
    errs = pafd.validate("ratings", r)
    assert any("fit" in e for e in errs) and any("sd_soft" in e for e in errs)
    assert pafd.validate("raters", pd.DataFrame({"rater_id": ["x"], "role": ["boss"],
                                                 "consent_version": ["v1"]}))
