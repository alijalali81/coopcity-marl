"""Dependency-free statistics helpers for reliable MARL evaluation.

The benchmark protocol reports per-seed deterministic evaluation returns. With a
small number of training seeds, a single unlucky seed can move the mean and
standard deviation a lot, so this module adds robust summaries commonly used for
small-sample RL evaluation (see Agarwal et al., "Deep RL at the Edge of the
Statistical Precipice", NeurIPS 2021):

- :func:`iqm` -- interquartile mean, the mean of observations between the 25th
  and 75th percentiles (inclusive), matching rliable's IQM.
- :func:`bootstrap_ci` -- percentile bootstrap confidence interval for the mean
  or the IQM.
- :func:`bootstrap_diff_ci` and :func:`prob_of_improvement` -- pairwise
  comparison helpers for two independent samples.
- :func:`performance_profile` -- fraction of runs at or above a return
  threshold (the single-task version of rliable's performance profile).
- :func:`steps_to_threshold` -- first evaluation update whose mean return
  reaches a threshold, used for sample-efficiency comparisons.
- :func:`summarize` -- one dictionary with all robust summaries used by the
  benchmark report.

All functions operate on 1-D arrays of finite floats. Bootstraps are
deterministic given ``seed``.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = 0


def _clean(values: Iterable[float]) -> np.ndarray:
    raw = values if isinstance(values, np.ndarray) else list(values)
    arr = np.asarray(raw, dtype=np.float64)
    return arr[np.isfinite(arr)]


def iqm(values: Iterable[float]) -> float:
    """Interquartile mean: mean of values in ``[q25, q75]`` (inclusive).

    Returns ``nan`` when fewer than four finite observations are available.
    """
    arr = _clean(values)
    if arr.size < 4:
        return float("nan")
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    middle = arr[(arr >= q25) & (arr <= q75)]
    return float(middle.mean())


def _iqm_rows(samples: np.ndarray) -> np.ndarray:
    """Vectorised IQM over rows of a 2-D ``(n_boot, n)`` array."""
    q25 = np.quantile(samples, 0.25, axis=1)
    q75 = np.quantile(samples, 0.75, axis=1)
    mask = (samples >= q25[:, None]) & (samples <= q75[:, None])
    counts = mask.sum(axis=1)
    totals = (samples * mask).sum(axis=1)
    out = np.full(samples.shape[0], np.nan, dtype=np.float64)
    valid = counts > 0
    out[valid] = totals[valid] / counts[valid]
    return out


def _boot_stat(samples: np.ndarray, stat: str) -> np.ndarray:
    if stat == "mean":
        return samples.mean(axis=1)
    if stat == "iqm":
        return _iqm_rows(samples)
    raise ValueError(f"unknown statistic {stat!r}; expected 'mean' or 'iqm'")


def _bootstrap_resamples(
    arr: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    return arr[idx]


def bootstrap_ci(
    values: Iterable[float],
    stat: str = "mean",
    n_boot: int = DEFAULT_N_BOOT,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean or IQM of ``values``."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    arr = _clean(values)
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = _bootstrap_resamples(arr, n_boot, rng)
    boot = _boot_stat(samples, stat)
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - confidence
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def bootstrap_diff_ci(
    a: Iterable[float],
    b: Iterable[float],
    stat: str = "mean",
    n_boot: int = DEFAULT_N_BOOT,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Bootstrap CI for ``stat(a) - stat(b)`` with independent resampling.

    Returns ``(difference, ci_low, ci_high)``. Both samples are resampled with
    replacement independently (stratified over the unit of observation, i.e.
    seeds for learned policies or episodes for baselines).
    """
    arr_a = _clean(a)
    arr_b = _clean(b)
    if arr_a.size == 0 or arr_b.size == 0:
        nan = float("nan")
        return nan, nan, nan
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.default_rng(seed)

    def point_stat(arr: np.ndarray) -> float:
        if stat == "mean":
            return float(arr.mean())
        if stat == "iqm":
            return iqm(arr)
        raise ValueError(f"unknown statistic {stat!r}; expected 'mean' or 'iqm'")

    diff = point_stat(arr_a) - point_stat(arr_b)
    boot_a = _boot_stat(_bootstrap_resamples(arr_a, n_boot, rng), stat)
    boot_b = _boot_stat(_bootstrap_resamples(arr_b, n_boot, rng), stat)
    boot = boot_a - boot_b
    boot = boot[np.isfinite(boot)]
    alpha = 1.0 - confidence
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(diff), float(lo), float(hi)


def prob_of_improvement(a: Iterable[float], b: Iterable[float]) -> float:
    """Probability that a random draw from ``a`` exceeds one from ``b``.

    Ties count as ``0.5`` (the Mann-Whitney probability-of-superiority).
    """
    arr_a = _clean(a)
    arr_b = _clean(b)
    if arr_a.size == 0 or arr_b.size == 0:
        return float("nan")
    greater = arr_a[:, None] > arr_b[None, :]
    equal = arr_a[:, None] == arr_b[None, :]
    return float(greater.mean() + 0.5 * equal.mean())


def performance_profile(
    scores: Iterable[float], thresholds: Iterable[float]
) -> np.ndarray:
    """Fraction of ``scores`` at or above each threshold."""
    arr = _clean(scores)
    raw_grid = thresholds if isinstance(thresholds, np.ndarray) else list(thresholds)
    grid = np.asarray(raw_grid, dtype=np.float64)
    if arr.size == 0:
        return np.full(grid.shape, np.nan, dtype=np.float64)
    return (arr[None, :] >= grid[:, None]).mean(axis=1)


def steps_to_threshold(
    eval_history: Sequence[Mapping[str, float]],
    threshold: float,
    key: str = "return_mean",
    update_key: str = "update",
) -> int | None:
    """First evaluation update whose metric is ``>= threshold``, else ``None``."""
    for point in eval_history:
        value = point.get(key)
        if value is not None and np.isfinite(value) and value >= threshold:
            return int(point[update_key])
    return None


def summarize(
    values: Iterable[float],
    n_boot: int = DEFAULT_N_BOOT,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int]:
    """Mean, std, median, quartiles, IQM and bootstrap CIs for one sample.

    ``std`` uses ``ddof=0`` to match the benchmark tables' existing convention;
    ``q25``/``q75`` use linear interpolation (NumPy default).
    """
    arr = _clean(values)
    n = int(arr.size)
    if n == 0:
        raise ValueError("cannot summarize an empty sample")
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    mean_lo, mean_hi = bootstrap_ci(
        arr, stat="mean", n_boot=n_boot, confidence=confidence, seed=seed
    )
    iqm_lo, iqm_hi = bootstrap_ci(
        arr, stat="iqm", n_boot=n_boot, confidence=confidence, seed=seed
    )
    return {
        "n": n,
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(np.median(arr)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "iqm": iqm(arr),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean_ci95_lo": mean_lo,
        "mean_ci95_hi": mean_hi,
        "iqm_ci95_lo": iqm_lo,
        "iqm_ci95_hi": iqm_hi,
    }
