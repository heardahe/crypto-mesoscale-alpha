"""OrthoCrypto-50/50 Orthogonal Multi-Strategy Combiner & Stream Metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def compute_stream_metrics(
    returns: np.ndarray,
    *,
    bars_per_year: float = 2190.0,
    benchmark_returns: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Computes annualized Sharpe, Sortino, CAGR, Max Drawdown, Calmar, underwater duration & beta."""
    arr = np.where(np.isfinite(returns), np.asarray(returns, dtype=np.float64), 0.0)
    n = len(arr)
    if n < 2:
        return {"return_pct": 0.0, "cagr_pct": 0.0, "sharpe": 0.0, "mdd_pct": 0.0, "calmar": 0.0}

    eq = np.cumprod(1.0 + np.clip(arr, -0.999999, None))
    tot = float(eq[-1] - 1.0) * 100.0
    years = max(float(n) / float(bars_per_year), 1e-6)
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) * 100.0 if eq[-1] > 0.0 else -100.0
    sd = float(np.std(arr, ddof=1))
    sr = float(math.sqrt(bars_per_year) * float(np.mean(arr)) / sd) if sd > 1e-12 else 0.0
    down = np.minimum(arr, 0.0)
    d_rms = float(np.sqrt(np.mean(down * down)))
    sortino = float(math.sqrt(bars_per_year) * float(np.mean(arr)) / d_rms) if d_rms > 1e-12 else 0.0

    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    mdd = float(np.max(np.where(peaks > 0.0, 1.0 - eq / peaks, 0.0)) * 100.0)
    uw = eq < peaks
    mx_uw = cur_uw = 0
    for b in uw:
        if b:
            cur_uw += 1
            if cur_uw > mx_uw:
                mx_uw = cur_uw
        else:
            cur_uw = 0

    bars_per_day = float(bars_per_year) / 365.0
    out: Dict[str, Any] = {
        "n_bars": int(n),
        "years": round(years, 2),
        "return_pct": round(tot, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sr, 3),
        "sortino": round(sortino, 3),
        "ann_vol_pct": round(sd * math.sqrt(bars_per_year) * 100.0, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(cagr / max(mdd, 0.1), 2),
        "max_underwater_days": round(mx_uw / max(bars_per_day, 1e-6), 1),
    }
    if benchmark_returns is not None and len(benchmark_returns) == n:
        b = np.where(np.isfinite(benchmark_returns), np.asarray(benchmark_returns, dtype=np.float64), 0.0)
        if float(np.std(arr)) > 1e-12 and float(np.std(b)) > 1e-12:
            out["corr_benchmark"] = round(float(np.corrcoef(arr, b)[0, 1]), 3)
            out["beta_benchmark"] = round(float(np.cov(arr, b)[0, 1] / max(float(np.var(b, ddof=1)), 1e-12)), 3)
        else:
            out["corr_benchmark"] = 0.0
            out["beta_benchmark"] = 0.0
    return out


def combine_orthogonal_streams(
    stream_a: pd.Series,
    stream_b: pd.Series,
    *,
    weight_a: float = 0.50,
    scale_leverage: float = 1.0,
) -> Dict[str, Any]:
    """Combines two aligned return streams (`OrthoCrypto-50/50`) and measures empirical orthogonality."""
    idx = stream_a.index.intersection(stream_b.index)
    a = stream_a.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    b = stream_b.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    corr = float(np.corrcoef(a, b)[0, 1]) if (float(np.std(a)) > 1e-12 and float(np.std(b)) > 1e-12) else 0.0
    comb = float(scale_leverage) * (float(weight_a) * a + (1.0 - float(weight_a)) * b)
    return {
        "combined_series": pd.Series(comb, index=idx),
        "component_corr": round(corr, 4),
    }
