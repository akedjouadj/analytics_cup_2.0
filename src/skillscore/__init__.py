"""skillscore: rank-based skill scores against a baseline, with paired cluster-bootstrap intervals.

Pure functions, no I/O. A *signal* is any number per unit that claims "higher means more of the
outcome". Its discrimination is Somers' D of the outcome on the signal, counted on pairs of units
(within strata only). Its *skill* is that D minus the D of a reference signal on the very same
units. Intervals resample whole clusters (e.g. matches) and score every signal on the same draws,
so every comparison is paired.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import kendalltau, rankdata

__all__ = [
    "counts",
    "counts_fast",
    "somers_d",
    "somers_d_binary",
    "somers_d_vec",
    "skill_table",
]


# --------------------------------------------------------------------------------------------
# Pair counting: the definition (quadratic) and the fast form (n log n). Tests assert they agree.
# --------------------------------------------------------------------------------------------
def _tie_pairs(values) -> int:
    return sum(t * (t - 1) // 2 for t in Counter(values).values())


def counts(points):
    """(n0, C, D, nS, nY) for a list of (signal, outcome) pairs, by visiting every pair."""
    n = len(points)
    C = D = 0
    for i in range(n):
        si, yi = points[i]
        for j in range(i + 1, n):
            ds = si - points[j][0]
            dy = yi - points[j][1]
            if ds == 0 or dy == 0:
                continue
            if (ds > 0) == (dy > 0):
                C += 1
            else:
                D += 1
    return (n * (n - 1) // 2, C, D,
            _tie_pairs(p[0] for p in points), _tie_pairs(p[1] for p in points))


def counts_fast(points):
    """Same five integers in O(n log n): sort by signal, count outcome inversions in a Fenwick tree."""
    n = len(points)
    order = sorted(range(n), key=lambda i: points[i][0])
    ranks = {v: r for r, v in enumerate(sorted({p[1] for p in points}), start=1)}
    size = len(ranks)
    tree = [0] * (size + 1)

    def add(i):
        while i <= size:
            tree[i] += 1
            i += i & -i

    def upto(i):
        total = 0
        while i > 0:
            total += tree[i]
            i -= i & -i
        return total

    C = D = seen = 0
    i = 0
    while i < n:                       # one signal tie-group at a time
        j = i
        while j < n and points[order[j]][0] == points[order[i]][0]:
            j += 1
        for k in range(i, j):          # scored against earlier groups only
            r = ranks[points[order[k]][1]]
            lower = upto(r - 1)
            equal = upto(r) - lower
            C += lower
            D += seen - lower - equal
        for k in range(i, j):
            add(ranks[points[order[k]][1]])
            seen += 1
        i = j
    return (n * (n - 1) // 2, C, D,
            _tie_pairs(p[0] for p in points), _tie_pairs(p[1] for p in points))


def _groups(strata, n):
    if strata is None:
        return [np.arange(n)]
    keys = {}
    codes = np.fromiter((keys.setdefault(v, len(keys)) for v in np.asarray(strata).tolist()), dtype=np.int64)
    return [np.flatnonzero(codes == k) for k in range(len(keys))]


def somers_d(signal, outcome, strata=None):
    """Somers' D of outcome on signal, pairs formed within strata only, counts pooled.

    Returns None (no score) when the signal or the outcome is constant within every stratum:
    a signal that says the same thing about every unit has made no claim, and 0 would read as one.
    """
    signal = np.asarray(signal, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    n0 = C = D = nS = nY = 0
    for idx in _groups(strata, len(signal)):
        a, c, d, s, y = counts_fast(list(zip(signal[idx].tolist(), outcome[idx].tolist())))
        n0 += a; C += c; D += d; nS += s; nY += y
    if n0 - nS <= 0 or n0 - nY <= 0:
        return None
    return (C - D) / (n0 - nY)


def _binary_parts(signal, y, groups):
    """Per stratum: (C - D, n_pos * n_neg) for a 0/1 outcome, from midranks (Mann-Whitney)."""
    num = den = 0.0
    sig_untied = False
    for idx in groups:
        s, yy = signal[idx], y[idx]
        pos = yy == 1
        p, q = int(pos.sum()), int((~pos).sum())
        if p == 0 or q == 0:
            continue
        r = rankdata(s)
        u = r[pos].sum() - p * (p + 1) / 2.0     # pos > neg counts 1, ties 1/2
        num += 2.0 * u - p * q                   # = C - D over pos/neg pairs
        den += p * q
        if not sig_untied and np.ptp(s) > 0:
            sig_untied = True
    return num, den, sig_untied


def somers_d_binary(signal, y, strata=None):
    """Somers' D for a 0/1 outcome (= 2*AUC - 1 per stratum, pooled). Vectorised; equals somers_d."""
    signal = np.asarray(signal, dtype=float)
    y = np.asarray(y).astype(int)
    num, den, untied = _binary_parts(signal, y, _groups(strata, len(signal)))
    if den == 0 or not untied:
        return None
    return num / den


def _tie_count(v):
    _, c = np.unique(v, return_counts=True)
    return float((c * (c - 1) // 2).sum())


def somers_d_vec(signal, outcome, strata=None):
    """Somers' D for any outcome, vectorised: C - D recovered exactly from tau-b and the tie counts.

    tau_b = (C - D) / sqrt((n0 - nS)(n0 - nY)) by definition, so with nS and nY counted exactly the
    numerator is recovered without visiting pairs. Equals somers_d (tested) up to float rounding.
    """
    signal = np.asarray(signal, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    num = den = 0.0
    untied_s = False
    for idx in _groups(strata, len(signal)):
        s, y = signal[idx], outcome[idx]
        n = len(s)
        if n < 2:
            continue
        n0 = n * (n - 1) / 2
        nS, nY = _tie_count(s), _tie_count(y)
        if n0 - nS <= 0 or n0 - nY <= 0:
            den += max(n0 - nY, 0)
            continue
        untied_s = True
        tau = kendalltau(s, y, variant="b").statistic
        num += tau * np.sqrt((n0 - nS) * (n0 - nY))
        den += n0 - nY
    if den == 0 or not untied_s:
        return None
    return num / den


# --------------------------------------------------------------------------------------------
# Skill against a baseline, with a paired cluster bootstrap
# --------------------------------------------------------------------------------------------
def skill_table(signals: dict, outcome, baseline: str, clusters, strata=None,
                replicates: int = 1000, seed: int = 0, binary: bool = True, alpha: float = 0.05):
    """Score every signal and its skill over `baseline`, with paired intervals.

    signals   name -> array (already oriented: higher should mean more of the outcome); NaN allowed,
              but the comparison is always made on units where *both* signal and baseline exist.
    clusters  resampling unit per row (e.g. match id): whole clusters are drawn with replacement.
    Returns a list of dict rows: name, n, d, d_lo, d_hi, skill, skill_lo, skill_hi.
    """
    outcome = np.asarray(outcome, dtype=float)
    clusters = np.asarray(clusters)
    strata = np.zeros(len(outcome), dtype=int) if strata is None else np.asarray(strata)
    stat = somers_d_binary if binary else somers_d_vec
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    rows_of = {c: np.flatnonzero(clusters == c) for c in uniq}
    draws = [np.concatenate([rows_of[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
             for _ in range(replicates)]
    base = np.asarray(signals[baseline], dtype=float)
    base_cache = {}   # the baseline on each draw, per set of usable units
    out = []
    for name, sig in signals.items():
        sig = np.asarray(sig, dtype=float)
        ok = ~np.isnan(sig) & ~np.isnan(base) & ~np.isnan(outcome)
        d = stat(sig[ok], outcome[ok], strata[ok])
        db = stat(base[ok], outcome[ok], strata[ok])
        key = ok.tobytes()
        if key not in base_cache:
            base_cache[key] = [stat(base[i[ok[i]]], outcome[i[ok[i]]], strata[i[ok[i]]]) for i in draws]
        bdraws = base_cache[key]
        ds, sk = [], []
        for idx, b in zip(draws, bdraws):
            idx = idx[ok[idx]]
            a = stat(sig[idx], outcome[idx], strata[idx])
            if a is not None and b is not None:
                ds.append(a)
                sk.append(a - b)
        q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
        dlo, dhi = np.percentile(ds, q) if ds else (np.nan, np.nan)
        slo, shi = np.percentile(sk, q) if sk else (np.nan, np.nan)
        out.append({
            "name": name, "n": int(ok.sum()),
            "d": d, "d_lo": dlo, "d_hi": dhi,
            "skill": None if d is None or db is None else d - db,
            "skill_lo": slo, "skill_hi": shi,
        })
    return out
