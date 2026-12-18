import random

import numpy as np
import pytest

from skillscore import counts, counts_fast, somers_d, somers_d_binary, somers_d_vec, skill_table

WORKED = [(1.0, 2), (2.0, 1), (3.0, 3), (3.0, 4), (4.0, 4), (5.0, 5)]


def test_worked_example():
    n0, C, D, nS, nY = counts(WORKED)
    assert (n0, C, D, nS, nY) == (15, 12, 1, 1, 1)
    assert somers_d([p[0] for p in WORKED], [p[1] for p in WORKED]) == pytest.approx(11 / 14)


def test_fast_matches_oracle_random():
    rng = random.Random(1)
    for _ in range(300):
        n = rng.randint(0, 40)
        pts = [(rng.randint(0, 6) * 1.0, rng.randint(0, 4)) for _ in range(n)]
        assert counts(pts) == counts_fast(pts)


def test_binary_equals_general_with_strata():
    rng = np.random.default_rng(2)
    s = rng.integers(0, 8, 400).astype(float)
    y = rng.integers(0, 2, 400)
    g = rng.integers(0, 3, 400)
    assert somers_d_binary(s, y, g) == pytest.approx(somers_d(s, y, g))


def test_constant_signal_is_no_score():
    assert somers_d([1.0] * 5, [0, 1, 0, 1, 1]) is None
    assert somers_d_binary([1.0] * 5, [0, 1, 0, 1, 1]) is None
    assert somers_d([1.0, 2.0, 3.0], [1, 1, 1]) is None


def test_perfect_and_inverted():
    assert somers_d_binary([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert somers_d_binary([4, 3, 2, 1], [0, 0, 1, 1]) == -1.0


def test_pooling_not_averaging():
    # stratum 0: six units ordered perfectly; stratum 1: two units ordered wrongly
    s = [1, 2, 3, 4, 5, 6, 1, 2]
    y = [1, 2, 3, 4, 5, 6, 2, 1]
    g = [0] * 6 + [1] * 2
    assert somers_d(s, y, g) == pytest.approx((15 - 1) / 16)


def test_scale_invariance_and_order_invariance():
    rng = np.random.default_rng(3)
    s = rng.normal(size=200)
    y = rng.integers(0, 2, 200)
    d = somers_d_binary(s, y)
    assert somers_d_binary(1000 * s + 7, y) == d
    p = rng.permutation(200)
    assert somers_d_binary(s[p], y[p]) == pytest.approx(d)


def test_mimic_scores_zero_and_determinism():
    rng = np.random.default_rng(4)
    base = rng.normal(size=300)
    y = (base + rng.normal(size=300) > 0).astype(int)
    cl = np.repeat(np.arange(30), 10)
    t1 = skill_table({"base": base, "copy": base * 3 + 1}, y, "base", cl, replicates=50, seed=9)
    t2 = skill_table({"base": base, "copy": base * 3 + 1}, y, "base", cl, replicates=50, seed=9)
    assert t1[1]["skill"] == 0.0 and t1[1]["skill_lo"] == 0.0 and t1[1]["skill_hi"] == 0.0
    assert t1 == t2


def test_vectorised_equals_definition():
    rng = np.random.default_rng(5)
    for _ in range(30):
        n = int(rng.integers(5, 300))
        s = rng.integers(0, 10, n).astype(float)
        y = rng.normal(size=n).round(1)
        g = rng.integers(0, 3, n)
        a, b = somers_d(s, y, g), somers_d_vec(s, y, g)
        assert (a is None and b is None) or a == pytest.approx(b, abs=1e-9)
