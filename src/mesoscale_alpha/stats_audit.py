"""Statistical Anti-Overfitting Governance: S=16 Purged CSCV (PBO) & Honest DSR.

Implements:
  1. `compute_symmetric_purged_cscv` (Bailey et al. 2016): exact 12,870-split Combinatorially
     Symmetric Cross-Validation with boundary purging between IS and OOS sub-blocks.
  2. `compute_honest_dsr` (Bailey & Lopez de Prado 2014 + Lo 2002 HAC): Deflated Sharpe Ratio
     accounting for empirical cross-trial SR variance, Marchenko-Pastur effective trials `N_eff`,
     non-normal skewness/kurtosis, and Newey-West autocorrelation adjustment.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.stats import norm


def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
    m = float(np.mean(x))
    s = max(float(np.std(x, ddof=1)), 1e-12)
    z = (x - m) / s
    return float(np.mean(z**3)), max(float(np.mean(z**4)), 1.0)


def compute_honest_dsr(
    returns: np.ndarray,
    trial_returns_matrix: Optional[np.ndarray] = None,
    *,
    bars_per_year: float = 8760.0,
    min_trials_floor: int = 12,
    max_hac_lag: int = 24,
) -> Dict[str, Any]:
    """Computes Deflated Sharpe Ratio with empirical cross-trial V[SR], N_eff, and Lo (2002) HAC."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 48 or float(np.std(r, ddof=1)) < 1e-12:
        return {"sr_ann": 0.0, "dsr_n_eff": 0.0, "dsr_raw_m": 0.0, "n_eff": 1.0, "n_raw": 1, "ac_mult": 1.0}

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr_bar = mu / sd
    sr_ann = sr_bar * math.sqrt(float(bars_per_year))
    skew, kurt = _skew_kurt(r)

    # Lo (2002) Bartlett-weighted autocorrelation adjustment
    rc = r - mu
    var_r = float(np.mean(rc * rc))
    ac_mult = 1.0
    max_k = min(int(max_hac_lag) + 1, T // 10)
    for k in range(1, max_k):
        rho_k = float(np.mean(rc[:-k] * rc[k:])) / max(var_r, 1e-16)
        ac_mult += 2.0 * (1.0 - float(k) / float(max_k)) * rho_k
    ac_mult = max(ac_mult, 0.5)
    t_eff = float(T) / ac_mult

    if trial_returns_matrix is not None and trial_returns_matrix.ndim == 2 and trial_returns_matrix.shape[1] >= 2:
        M_mat = np.nan_to_num(trial_returns_matrix, nan=0.0)
        n_raw = max(min_trials_floor, int(M_mat.shape[1]))
        stds_m = np.maximum(np.std(M_mat, axis=0, ddof=1), 1e-12)
        sr_trials = np.mean(M_mat, axis=0) / stds_m
        var_sr = max(float(np.var(sr_trials, ddof=1)), 1.0 / max(t_eff, 10.0))

        ok_cols = np.std(M_mat, axis=0) > 1e-12
        M_act = M_mat[:, ok_cols]
        if M_act.shape[1] >= 2:
            C = np.nan_to_num(np.corrcoef(M_act, rowvar=False), nan=0.0)
            np.fill_diagonal(C, 1.0)
            m_c = C.shape[0]
            off_diag = (float(np.sum(C)) - float(m_c)) / max(float(m_c * (m_c - 1)), 1.0)
            n_avg_corr = max(1.0, off_diag + (1.0 - off_diag) * float(n_raw))
            n_pr = max(1.0, float(m_c * m_c) / max(float(np.sum(C * C)), 1.0))
            n_eff = max(n_avg_corr, n_pr, float(min_trials_floor))
        else:
            n_eff = float(n_raw)
    else:
        n_raw = int(min_trials_floor)
        n_eff = float(min_trials_floor)
        var_sr = 1.0 / max(t_eff, 10.0)

    gamma_e = 0.5772156649015329

    def _sr0(n_val: float) -> float:
        nv = max(float(n_val), 1.5)
        z1 = float(norm.ppf(1.0 - 1.0 / nv))
        z2 = float(norm.ppf(1.0 - 1.0 / (nv * math.e)))
        return math.sqrt(var_sr) * ((1.0 - gamma_e) * z1 + gamma_e * z2)

    denom = math.sqrt(max(1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar**2), 1e-8))
    z_eff = (sr_bar - _sr0(n_eff)) * math.sqrt(max(t_eff - 1.0, 1.0)) / denom
    z_raw = (sr_bar - _sr0(float(n_raw))) * math.sqrt(max(t_eff - 1.0, 1.0)) / denom

    return {
        "sr_ann": float(sr_ann),
        "sr_bar": float(sr_bar),
        "dsr_n_eff": float(norm.cdf(z_eff)),
        "dsr_raw_m": float(norm.cdf(z_raw)),
        "n_eff": float(n_eff),
        "n_raw": int(n_raw),
        "ac_mult": float(ac_mult),
        "t_eff": float(t_eff),
        "years": float(T) / float(bars_per_year),
    }


def compute_symmetric_purged_cscv(
    trial_returns_matrix: np.ndarray,
    *,
    S: int = 16,
    purge_bars: int = 72,
    bars_per_year: float = 8760.0,
) -> Dict[str, Any]:
    """Vectorized symmetric S-block Purged CSCV (12,870 splits for S=16)."""
    M = np.nan_to_num(np.asarray(trial_returns_matrix, dtype=np.float64), nan=0.0)
    T, N = M.shape
    if S % 2 != 0 or S < 4 or N < 4 or T < S * 20:
        return {"pbo": 0.5, "degradation_slope": 0.0, "prob_oos_loss": 0.5, "sd2_dominance": 0.0, "n_splits": 0, "n_trials": N}

    edges = np.linspace(0, T, S + 1, dtype=int)
    half_p = purge_bars // 2
    b_sum = np.zeros((S, N), dtype=np.float64)
    b_sq = np.zeros((S, N), dtype=np.float64)
    b_cnt = np.zeros(S, dtype=np.float64)

    for s in range(S):
        lo = edges[s] + (half_p if s > 0 else 0)
        hi = edges[s + 1] - (half_p if s < S - 1 else 0)
        if hi <= lo:
            lo, hi = edges[s], edges[s + 1]
        blk = M[lo:hi]
        b_sum[s] = np.sum(blk, axis=0)
        b_sq[s] = np.sum(blk * blk, axis=0)
        b_cnt[s] = float(hi - lo)

    tot_sum, tot_sq, tot_cnt = np.sum(b_sum, axis=0), np.sum(b_sq, axis=0), float(np.sum(b_cnt))
    combos = np.array(list(itertools.combinations(range(S), S // 2)), dtype=np.int64)
    n_splits = len(combos)

    is_sum = np.sum(b_sum[combos], axis=1)
    is_sq = np.sum(b_sq[combos], axis=1)
    is_cnt = np.sum(b_cnt[combos], axis=1)[:, None]
    oos_sum = tot_sum[None, :] - is_sum
    oos_sq = tot_sq[None, :] - is_sq
    oos_cnt = np.maximum(tot_cnt - is_cnt, 1.0)

    ann = math.sqrt(float(bars_per_year))
    is_mean = is_sum / np.maximum(is_cnt, 1.0)
    is_sr = (is_mean / np.sqrt(np.maximum(is_sq / np.maximum(is_cnt, 1.0) - is_mean * is_mean, 1e-14))) * ann
    oos_mean = oos_sum / oos_cnt
    oos_sr = (oos_mean / np.sqrt(np.maximum(oos_sq / oos_cnt - oos_mean * oos_mean, 1e-14))) * ann

    best_is_idx = np.argmax(is_sr, axis=1)
    rows_arange = np.arange(n_splits)
    best_is_sr = is_sr[rows_arange, best_is_idx]
    best_oos_sr = oos_sr[rows_arange, best_is_idx]

    oos_less = np.sum(oos_sr < best_oos_sr[:, None], axis=1)
    oos_eq = np.sum(oos_sr == best_oos_sr[:, None], axis=1)
    rank_oos = oos_less + 0.5 * (oos_eq - 1.0) + 1.0
    omega = np.clip(rank_oos / float(N + 1), 1e-4, 1.0 - 1e-4)
    logits = np.log(omega / (1.0 - omega))

    pbo = float(np.mean(logits <= 0.0))
    prob_oos_loss = float(np.mean(best_oos_sr < 0.0))
    slope = float(np.cov(best_is_sr, best_oos_sr)[0, 1] / np.var(best_is_sr)) if float(np.std(best_is_sr)) > 1e-8 else 0.0

    grid = np.linspace(float(np.min(oos_sr)), float(np.max(oos_sr)), 128)
    cdf_opt = np.mean(best_oos_sr[:, None] <= grid[None, :], axis=0)
    cdf_all = np.mean(oos_sr.ravel()[:, None] <= grid[None, :], axis=0)
    sd2 = float(np.mean(cdf_all - cdf_opt))

    return {
        "pbo": pbo,
        "degradation_slope": slope,
        "prob_oos_loss": prob_oos_loss,
        "sd2_dominance": sd2,
        "median_is_sr": float(np.median(best_is_sr)),
        "median_oos_sr": float(np.median(best_oos_sr)),
        "median_logit": float(np.median(logits)),
        "n_splits": int(n_splits),
        "n_trials": int(N),
        "purge_bars": int(purge_bars),
    }
