#!/usr/bin/env python3
"""
Small, dependency-free statistics used by the "How your metrics interact"
section (pandas + numpy only, no scipy).

Why this exists: with a few hundred days of data and dozens of possible
comparisons, some will look like patterns purely by chance. Without a test,
"you sleep longest after morning workouts" appears for most people even when
there is nothing there. Everything the dashboard reports as a pattern now has
to clear these checks:

  * a minimum sample size (not 5 or 10 nights);
  * a permutation p-value (no distributional assumptions);
  * a 95% confidence interval;
  * Benjamini-Hochberg false-discovery control across ALL comparisons made,
    so looking at many things does not manufacture findings;
  * for day-by-day links, day-of-week effects are removed first (weekends
    change both exercise and sleep, which would otherwise look like a link).

Consecutive days are not independent: HRV, resting heart rate and steps all drift
slowly, so today resembles yesterday. A test that shuffles single days ignores
that and finds "patterns" in noise far too often (about 1 run in 3 when day-to-day
autocorrelation is 0.6). So every permutation here shuffles contiguous BLOCKS of
days, which keeps that structure intact, and confidence intervals use an
effective sample size reduced for autocorrelation. These are still associations
in one person's data, so p-values are a guide rather than a proof.
"""

import numpy as np
import pandas as pd

MIN_CORR_N = 30        # paired days before a day-level link is reported
MIN_WEEKLY_N = 20      # paired weeks for week-level links
MIN_GROUP_N = 10       # nights per group before a group mean is compared
N_PERM = 2000
SEED = 20240601        # fixed: the same data always gives the same dashboard
ALPHA_Q = 0.05         # false-discovery rate we are willing to accept
BLOCK_DAYS = 14        # permutation block length for daily series (two weeks)
BLOCK_WEEKS = 4        # ... and for weekly series


def _rng():
    return np.random.default_rng(SEED)


def block_permutations(n: int, n_perm: int, block: int, rng) -> np.ndarray:
    """(n_perm, n) index permutations that shuffle contiguous blocks of `block`
    observations (the last block may be shorter). Within a block the original
    order, and so the autocorrelation, is kept."""
    nb = -(-n // block)
    starts = np.arange(nb) * block
    ends = np.minimum(starts + block, n)
    out = np.empty((n_perm, n), dtype=np.int64)
    for k in range(n_perm):
        out[k] = np.concatenate([np.arange(starts[o], ends[o]) for o in rng.permutation(nb)])
    return out


def _lag1(a: np.ndarray) -> float:
    a = a - a.mean()
    den = float((a ** 2).sum())
    return float((a[1:] * a[:-1]).sum() / den) if den > 0 and len(a) > 2 else 0.0


def adjust_weekday(series: pd.Series) -> pd.Series:
    """Weekday-adjusted copy on the original scale (weekday means removed, overall
    mean added back), for outcomes that are compared between groups."""
    return remove_weekday_effect(series) + series.mean()


def remove_weekday_effect(series: pd.Series) -> pd.Series:
    """Subtract each weekday's mean so weekends vs weekdays cannot masquerade
    as a link between two metrics. Needs a DatetimeIndex."""
    if not isinstance(series.index, pd.DatetimeIndex):
        return series
    return series - series.groupby(series.index.dayofweek).transform("mean")


def corr_test(x: pd.Series, y: pd.Series, min_n: int = MIN_CORR_N,
              adjust_weekday: bool = True, n_perm: int = N_PERM,
              block: int = BLOCK_DAYS):
    """Spearman correlation with a permutation p-value and a 95% CI.

    Returns {"r", "n", "p", "ci": [lo, hi]} or None when there is too little
    data or no variation (a correlation would be meaningless).
    """
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(df) < min_n or df["x"].nunique() < 3 or df["y"].nunique() < 3:
        return None
    if adjust_weekday:
        df = pd.DataFrame({"x": remove_weekday_effect(df["x"]),
                           "y": remove_weekday_effect(df["y"])})
    rx = np.array(df["x"].rank(), dtype=float)      # copies: pandas views are read-only
    ry = np.array(df["y"].rank(), dtype=float)
    n = len(df)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if denom == 0:
        return None
    r = float((rx * ry).sum() / denom)
    # null distribution: shuffle contiguous blocks of one variable, so day-to-day
    # autocorrelation is part of the null
    b = max(2, min(block, n // 5))
    perms = block_permutations(n, n_perm, b, _rng())
    null = (ry[perms] @ rx) / denom
    p = float((1 + np.sum(np.abs(null) >= abs(r) - 1e-12)) / (n_perm + 1))
    # CI: Fisher z with the Bonett-Wright variance for a Spearman r, an effective n
    # reduced for shared autocorrelation, and the weekday means we removed
    a = max(0.0, min(0.95, _lag1(rx) * _lag1(ry)))
    n_eff = n * (1 - a) / (1 + a) - (6 if adjust_weekday else 0)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = np.sqrt((1 + r * r / 2) / max(n_eff - 3, 1.0))
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return {"r": round(r, 3), "n": int(n), "p": round(p, 4),
            "ci": [round(float(lo), 3), round(float(hi), 3)]}


def mean_ci(values) -> dict:
    """Mean, count and 95% CI half-width of a sample."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return {"mean": float("nan"), "n": 0, "ci_half": float("nan")}
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    return {"mean": float(v.mean()), "n": n,
            "ci_half": float(1.96 * sd / np.sqrt(n)) if n > 1 else float("nan")}


def group_test(groups: dict, min_n: int = MIN_GROUP_N, n_perm: int = N_PERM):
    """Do the group means differ by more than chance would produce?

    `groups` maps label -> values. Groups smaller than `min_n` are ignored.
    Statistic: spread of the group means weighted by group size, compared with
    the same statistic after shuffling which group each value belongs to.

    Returns {"p", "groups": {label: {"mean", "n", "ci_half"}}} or None when
    fewer than two groups qualify.
    """
    kept = {k: np.asarray(v, dtype=float)[~np.isnan(np.asarray(v, dtype=float))]
            for k, v in groups.items()}
    kept = {k: v for k, v in kept.items() if len(v) >= min_n}
    if len(kept) < 2:
        return None
    labels = list(kept)
    values = np.concatenate([kept[k] for k in labels])
    sizes = np.array([len(kept[k]) for k in labels])
    bounds = np.cumsum(sizes)[:-1]
    grand = values.mean()

    def stat(arr):
        parts = np.split(arr, bounds)
        return sum(len(p) * (p.mean() - grand) ** 2 for p in parts)

    observed = stat(values)
    rng = _rng()
    count = 0
    for _ in range(n_perm):
        if stat(rng.permutation(values)) >= observed - 1e-12:
            count += 1
    p = (1 + count) / (n_perm + 1)
    return {"p": round(float(p), 4),
            "groups": {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                           for kk, vv in mean_ci(kept[k]).items()} for k in labels}}


def group_test_aligned(y: pd.Series, g: pd.Series, min_n: int = MIN_GROUP_N,
                       n_perm: int = N_PERM, block: int = BLOCK_DAYS, order=None):
    """Like group_test, but y (the outcome) and g (the group of each day) share a
    date index, so the permutation can shuffle contiguous BLOCKS of the group
    sequence. That keeps clumping of groups in time (workout streaks, a whole
    phase of a cycle) and the autocorrelation of the outcome intact, which
    shuffling single values does not.

    Returns {"p", "groups": {label: {"mean", "n", "ci_half"}}} or None.
    """
    df = pd.concat([y.rename("y"), g.rename("g")], axis=1).dropna().sort_index()
    if df.empty:
        return None
    sizes = df["g"].value_counts()
    keep = [k for k in (order if order is not None else sorted(sizes.index, key=str))
            if k in sizes.index and sizes[k] >= min_n]
    df = df[df["g"].isin(keep)]
    if len(keep) < 2:
        return None
    codes = pd.Categorical(df["g"], categories=keep).codes.astype(np.int64)
    vals = df["y"].to_numpy(dtype=float)
    n, k = len(vals), len(keep)
    grand = vals.mean()
    counts = np.bincount(codes, minlength=k).astype(float)

    def stat(c):
        means = np.bincount(c, weights=vals, minlength=k) / counts
        return float((counts * (means - grand) ** 2).sum())

    observed = stat(codes)
    b = max(2, min(block, n // 5))
    exceed = sum(stat(codes[perm]) >= observed - 1e-12
                 for perm in block_permutations(n, n_perm, b, _rng()))
    p = (1 + exceed) / (n_perm + 1)
    return {"p": round(float(p), 4),
            "groups": {lab: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                             for kk, vv in mean_ci(vals[codes == i]).items()}
                       for i, lab in enumerate(keep)}}


def bh_adjust(pvalues):
    """Benjamini-Hochberg adjusted p-values (q-values), same order as input."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    # enforce monotonicity from the largest p downwards
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return [round(float(v), 4) for v in q]
