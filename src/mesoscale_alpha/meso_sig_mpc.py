"""MesoSig-MPC & MesoSig-MPC-BearGuard: Zero-Drift Signature Ridge & Convex Boyd MPC.

Core single-asset mesoscale architecture:
  1. `ZeroDriftSignatureRidge`: Recency-weighted valid-mask standardized closed-form Ridge
     with `bias_ = 0.0` (eliminating bull-era unconditional LONG drift).
  2. `solve_boyd_mpc_3step_box` & `solve_boyd_mpc_weight_box`: Exact scalar block-coordinate-descent
     3-period Convex MPC (Boyd et al. 2017) with linear L1 no-trade band, quadratic market-impact
     damping, volatility/chop risk scaling, and optional asymmetric Bear-Regime LONG box throttling.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

HOURS_PER_YEAR: float = 8760.0
_SQRT_HOURS_PER_YEAR: float = math.sqrt(HOURS_PER_YEAR)


class ZeroDriftSignatureRidge:
    """Closed-form Ridge predictor with finite-mask recency standardization and zero drift intercept."""

    def __init__(
        self,
        ridge_grid: Tuple[float, ...] = (50.0, 200.0, 800.0, 2500.0, 8000.0),
        zero_bias: bool = True,
    ) -> None:
        self.ridge_grid = tuple(float(g) for g in ridge_grid)
        self.zero_bias = bool(zero_bias)
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.best_ridge_: float = float(ridge_grid[0])

    def _transform(
        self,
        X: np.ndarray,
        *,
        fit: bool = False,
        sample_weight_tr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        n_rows, d = arr.shape
        if fit or self.means_ is None or self.stds_ is None:
            w = np.ones(n_rows, dtype=np.float64) if sample_weight_tr is None else np.maximum(np.asarray(sample_weight_tr, dtype=np.float64), 1e-6)
            means = np.zeros(d, dtype=np.float64)
            stds = np.ones(d, dtype=np.float64)
            for j in range(d):
                col = arr[:, j]
                fin = np.isfinite(col)
                if int(np.sum(fin)) < 2:
                    continue
                wf = w[fin]
                wf_sum = float(np.sum(wf))
                vals = col[fin]
                if wf_sum <= 1e-12:
                    means[j] = float(np.mean(vals))
                    sd_j = float(np.std(vals, ddof=1))
                else:
                    mu_j = float(np.sum(wf * vals) / wf_sum)
                    var_j = float(np.sum(wf * ((vals - mu_j) ** 2)) / wf_sum)
                    means[j] = mu_j
                    sd_j = math.sqrt(max(var_j, 0.0))
                stds[j] = max(sd_j, 1e-6)
            self.means_ = means
            self.stds_ = stds

        fin_mask = np.isfinite(arr)
        safe = np.where(fin_mask, arr, self.means_[None, :])
        z = np.clip((safe - self.means_[None, :]) / self.stds_[None, :], -6.0, 6.0)
        return np.where(fin_mask, z, 0.0)

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        sample_weight_tr: Optional[np.ndarray] = None,
    ) -> "ZeroDriftSignatureRidge":
        n_tr = len(X_tr)
        if sample_weight_tr is None:
            w = np.ones(n_tr, dtype=np.float64)
        else:
            w = np.maximum(np.asarray(sample_weight_tr, dtype=np.float64), 1e-6)
            w = w / float(np.mean(w))

        Z_tr = self._transform(X_tr, fit=True, sample_weight_tr=w)
        Z_val = self._transform(X_val, fit=False)
        y_t = np.nan_to_num(np.asarray(y_tr, dtype=np.float64), nan=0.0)
        y_v = np.nan_to_num(np.asarray(y_val, dtype=np.float64), nan=0.0)

        d = Z_tr.shape[1]
        sqrt_w = np.sqrt(w)
        Zw = Z_tr * sqrt_w[:, None]
        y_mean = float(np.average(y_t, weights=w))
        yw_c = (y_t - y_mean) * sqrt_w

        XtX = Zw.T @ Zw
        Xty = Zw.T @ yw_c
        eye = np.eye(d, dtype=np.float64)

        best_score = -1e9
        best_w = np.zeros(d, dtype=np.float64)
        best_g = self.ridge_grid[0]
        val_y_sd = float(np.std(y_v))

        for g in self.ridge_grid:
            A = XtX + float(g) * eye
            try:
                w_cand = np.linalg.solve(A, Xty)
            except np.linalg.LinAlgError:
                w_cand = np.linalg.lstsq(A, Xty, rcond=1e-6)[0]
            pred_v = Z_val @ w_cand
            if float(np.std(pred_v)) < 1e-10 or val_y_sd < 1e-10:
                score = -1e6
            else:
                ic = float(np.corrcoef(pred_v, y_v)[0, 1])
                score = ic if np.isfinite(ic) else -1e6
            if score > best_score:
                best_score = score
                best_w = w_cand
                best_g = float(g)

        self.weights_ = best_w
        self.bias_ = 0.0 if self.zero_bias else y_mean
        self.best_ridge_ = float(best_g)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("ZeroDriftSignatureRidge must be fitted before predict.")
        Z = self._transform(X, fit=False)
        return np.clip(Z @ self.weights_ + self.bias_, -4.0, 4.0)


def solve_boyd_mpc_3step_box(
    a0: float,
    a1: float,
    a2: float,
    v0: float,
    v1: float,
    v2: float,
    h0: float,
    h1: float,
    h2: float,
    *,
    w_prev: float,
    c_lin: float,
    kappa_quad: float,
    w_lb: float,
    w_ub: float,
    n_iters: int = 10,
) -> Tuple[float, float, float]:
    """Exact block-coordinate-descent solver for 3-period Convex MPC on asymmetric box [w_lb, w_ub]."""
    wc = w_lb if w_prev < w_lb else (w_ub if w_prev > w_ub else float(w_prev))
    u0, u1, u2 = wc, wc, wc

    vv0 = v0 if v0 > 1e-9 else 1e-9
    vv1 = v1 if v1 > 1e-9 else 1e-9
    vv2 = v2 if v2 > 1e-9 else 1e-9
    g0, g1, g2 = a0 - h0, a1 - h1, a2 - h2
    cl = c_lin if c_lin > 0.0 else 0.0
    kq = kappa_quad if kappa_quad > 0.0 else 0.0
    wp = float(w_prev)

    def _best_right(A: float, B: float, d_l: float, d_r: float, lo_d: float, hi_d: float) -> float:
        invA = 1.0 / A
        best_d, best_v = 0.0, 1e30
        for dr in (-d_l, d_r, (B - 2.0 * cl) * invA, B * invA, (B + 2.0 * cl) * invA):
            dc = lo_d if dr < lo_d else (hi_d if dr > hi_d else dr)
            val = 0.5 * A * dc * dc - B * dc + cl * (abs(d_l + dc) + abs(d_r - dc))
            if val < best_v:
                best_v, best_d = val, dc
        return best_d

    def _best_noright(A: float, B: float, d_l: float, lo_d: float, hi_d: float) -> float:
        invA = 1.0 / A
        best_d, best_v = 0.0, 1e30
        for dr in (-d_l, (B - cl) * invA, B * invA, (B + cl) * invA):
            dc = lo_d if dr < lo_d else (hi_d if dr > hi_d else dr)
            val = 0.5 * A * dc * dc - B * dc + cl * abs(d_l + dc)
            if val < best_v:
                best_v, best_d = val, dc
        return best_d

    for _ in range(n_iters):
        lo_d, hi_d = w_lb - u0, w_ub - u0
        if hi_d - lo_d > 1e-15:
            dl, dr = u0 - wp, u1 - u0
            u0 += _best_right(vv0 + 2.0 * kq, -((vv0 * u0 - g0) + kq * dl - kq * dr), dl, dr, lo_d, hi_d)

        mn, mx = (u0 if u0 < u1 else u1), (u0 if u0 > u1 else u1)
        lo_d, hi_d = w_lb - mn, w_ub - mx
        if hi_d - lo_d > 1e-15:
            dl, dr = u0 - wp, u2 - u1
            d = _best_right(vv0 + vv1 + 2.0 * kq, -((vv0 * u0 - g0) + (vv1 * u1 - g1) + kq * dl - kq * dr), dl, dr, lo_d, hi_d)
            u0 += d
            u1 += d

        mn = min(u0, u1, u2)
        mx = max(u0, u1, u2)
        lo_d, hi_d = w_lb - mn, w_ub - mx
        if hi_d - lo_d > 1e-15:
            dl = u0 - wp
            d = _best_noright(vv0 + vv1 + vv2 + kq, -((vv0 * u0 - g0) + (vv1 * u1 - g1) + (vv2 * u2 - g2) + kq * dl), dl, lo_d, hi_d)
            u0 += d
            u1 += d
            u2 += d

        lo_d, hi_d = w_lb - u1, w_ub - u1
        if hi_d - lo_d > 1e-15:
            dl, dr = u1 - u0, u2 - u1
            u1 += _best_right(vv1 + 2.0 * kq, -((vv1 * u1 - g1) + kq * dl - kq * dr), dl, dr, lo_d, hi_d)

        mn, mx = (u1 if u1 < u2 else u2), (u1 if u1 > u2 else u2)
        lo_d, hi_d = w_lb - mn, w_ub - mx
        if hi_d - lo_d > 1e-15:
            dl = u1 - u0
            d = _best_noright(vv1 + vv2 + kq, -((vv1 * u1 - g1) + (vv2 * u2 - g2) + kq * dl), dl, lo_d, hi_d)
            u1 += d
            u2 += d

        lo_d, hi_d = w_lb - u2, w_ub - u2
        if hi_d - lo_d > 1e-15:
            dl = u2 - u1
            u2 += _best_noright(vv2 + kq, -((vv2 * u2 - g2) + kq * dl), dl, lo_d, hi_d)

    return u0, u1, u2


def solve_boyd_mpc_weight_box(
    mu_1h: np.ndarray,
    mu_4h: np.ndarray,
    mu_8h: np.ndarray,
    sigma_1h: np.ndarray,
    pred_funding_8h: np.ndarray,
    *,
    jm_prob_chop: Optional[np.ndarray] = None,
    jm_prob_bear: Optional[np.ndarray] = None,
    gamma_risk: float = 8.0,
    cost_oneway_frac: float = 0.0004,
    cost_mult: float = 2.0,
    impact_k2_mult: float = 2.0,
    min_hurdle_bps: float = 18.0,
    alpha_lowvol: float = 0.75,
    alpha_chop: float = 0.5,
    bear_long_cap: float = 0.0,
    bear_prob_thresh: float = 0.50,
    max_leverage: float = 1.0,
) -> np.ndarray:
    """Generates strictly causal continuous weights via 3-period Boyd Convex MPC.

    - `bear_long_cap = 0.0`: `MesoSig-MPC` (symmetric box `[-wmax, +wmax]`).
    - `bear_long_cap = 0.75`: `MesoSig-MPC-BearGuard` (smoothly throttles LONG cap when
      causal `jm_prob_bear > 0.50` while leaving SHORT capacity `-wmax` unrestricted).
    """
    n = len(mu_1h)
    w_out = [0.0] * n
    base_cow = max(float(cost_oneway_frac), 1e-8)
    c_lin = max(float(cost_mult) * base_cow, float(min_hurdle_bps) * 1e-4)
    k_quad = float(impact_k2_mult) * c_lin
    gam_base = float(gamma_risk)
    a_lv, a_ch = float(alpha_lowvol), float(alpha_chop)
    b_cap, b_thr = float(bear_long_cap), float(bear_prob_thresh)
    b_span = max(0.85 - b_thr, 0.15)
    wmax = float(max_leverage)

    m1_l, m4_l, m8_l = mu_1h.tolist(), mu_4h.tolist(), mu_8h.tolist()
    sig_l, pf_l = sigma_1h.tolist(), pred_funding_8h.tolist()
    ch_l = jm_prob_chop.tolist() if jm_prob_chop is not None else [0.0] * n
    br_l = jm_prob_bear.tolist() if jm_prob_bear is not None else [0.0] * n
    isfinite = math.isfinite
    _sqrt = math.sqrt

    curr = 0.0
    for t in range(n):
        m1 = m1_l[t] if isfinite(m1_l[t]) else 0.0
        m4 = m4_l[t] if isfinite(m4_l[t]) else m1 * 4.0
        m8 = m8_l[t] if isfinite(m8_l[t]) else m4 * 2.0
        pf = pf_l[t] if isfinite(pf_l[t]) else 0.0
        s_val = sig_l[t] if (isfinite(sig_l[t]) and sig_l[t] > 0.0) else 0.0
        sig2 = max(s_val * s_val, 1e-7)

        if a_lv != 0.0 or a_ch != 0.0:
            ann_vol_pct = _sqrt(sig2) * _SQRT_HOURS_PER_YEAR * 100.0
            lv_def = min(1.0, max(0.0, (35.0 - ann_vol_pct) / 15.0))
            ch_c = min(1.0, max(0.0, ch_l[t] if isfinite(ch_l[t]) else 0.0))
            gam_eff = gam_base * (1.0 + a_lv * lv_def + a_ch * ch_c)
        else:
            gam_eff = gam_base

        if b_cap > 0.0:
            b_val = br_l[t] if isfinite(br_l[t]) else 0.0
            exc = min(1.0, max(0.0, (b_val - b_thr) / b_span))
            w_ub = max(0.0, wmax * (1.0 - b_cap * exc))
        else:
            w_ub = wmax
        w_lb = -wmax

        a0, a1, a2 = m1, m4 - m1, m8 - m4
        g_sig = gam_eff * sig2
        v_s0, v_s1, v_s2 = g_sig, g_sig * 3.0, g_sig * 4.0
        pf_rate = 0.5 * (pf / 8.0)
        h_s0, h_s1, h_s2 = pf_rate, pf_rate * 3.0, pf_rate * 4.0

        s2 = v_s2 * curr - (a2 - h_s2)
        s1 = v_s1 * curr - (a1 - h_s1) + s2
        s0 = v_s0 * curr - (a0 - h_s0) + s1
        if w_lb <= curr <= w_ub and abs(s0) <= c_lin and abs(s1) <= c_lin and abs(s2) <= c_lin:
            w_out[t] = curr
            continue

        nxt, _, _ = solve_boyd_mpc_3step_box(
            a0, a1, a2, v_s0, v_s1, v_s2, h_s0, h_s1, h_s2,
            w_prev=curr, c_lin=c_lin, kappa_quad=k_quad, w_lb=w_lb, w_ub=w_ub, n_iters=10,
        )
        if abs(nxt) < 0.08:
            nxt = 0.0
        curr = nxt
        w_out[t] = curr

    return np.asarray(w_out, dtype=np.float64)
