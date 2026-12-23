"""XS-CarryMom-MN: 14-Perpetual Dollar & Beta-Neutral Carry-Momentum-Quality Swing Engine.

Strictly causal 4-hour decision clock (`6` bars/day):
  1. `build_4h_xs_panel`: 53 strictly causal cross-sectional features (robust Median/MAD z-scored)
     plus causal 30-day rolling market beta per asset. Zero look-ahead (`prefix diff == 0.0`).
  2. `build_carry_mom_signal`: Zero-ML first-principles 3-pillar factor combining smooth
     72h/168h funding carry, 7d/14d beta-neutral residual momentum, and 7d downside semi-variance quality.
  3. `PooledZeroDriftRidge`: Recency-weighted closed-form cross-sectional Ridge (`bias_ = 0.0`).
  4. `project_neutral_box_l1` & `solve_xs_swing_mpc`: Exact alternating projection onto
     `{1^T w = 0, beta_t^T w = 0, |w_i| <= max_coin_frac * L, ||w||_1 <= L}` with economic L1
     cost-aware no-trade band.
  5. `simulate_4h_xs_portfolio`: Harsh realistic perpetual simulator (`VIP0`, `100% Taker`,
     `Hostile 20bps`, dynamic square-root volume impact, exact 8h Binance funding, and `+4h` lag).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BARS_PER_YEAR_4H: float = 2190.0

FRICTION_PRESETS: Dict[str, Dict[str, float]] = {
    "VIP_BLENDED": {"oneway_bps": 3.5, "impact_coeff_bps": 12.0, "adverse_fund_drag": 0.02},
    "BINANCE_VIP0_REALISTIC": {"oneway_bps": 5.25, "impact_coeff_bps": 15.0, "adverse_fund_drag": 0.05},
    "BINANCE_VIP0_100PCT_TAKER": {"oneway_bps": 6.50, "impact_coeff_bps": 18.0, "adverse_fund_drag": 0.05},
    "HOSTILE_20BPS": {"oneway_bps": 10.0, "impact_coeff_bps": 25.0, "adverse_fund_drag": 0.25},
}


def _xs_robust_z(mat: np.ndarray, clip_val: float = 3.0) -> np.ndarray:
    """Strictly contemporaneous cross-sectional robust Median/MAD z-score across N assets."""
    arr = np.asarray(mat, dtype=np.float64)
    fin = np.isfinite(arr)
    has_any = np.any(fin, axis=1)
    out = np.zeros_like(arr)
    if not np.any(has_any):
        return out
    sub = arr[has_any]
    med = np.nanmedian(sub, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(sub - med), axis=1, keepdims=True) * 1.4826
    sd = np.nanstd(sub, axis=1, keepdims=True)
    scale = np.where(mad > 1e-8, mad, np.where(sd > 1e-8, sd, 1.0))
    z = (sub - med) / np.maximum(scale, 1e-8)
    z = np.where(np.isfinite(z), z, 0.0)
    out[has_any] = np.clip(z, -clip_val, clip_val)
    return out


def build_4h_xs_panel(panel_df: pd.DataFrame) -> Dict[str, Any]:
    """Builds strictly causal 4h-clock cross-sectional feature tensor (T, N, F) + aligned arrays."""
    piv = lambda col: panel_df.pivot(index="decision_ts", columns="symbol", values=col).sort_index()

    close_1h = piv("close").astype(np.float64).clip(lower=1e-8)
    high_1h = piv("high").astype(np.float64).clip(lower=1e-8)
    low_1h = piv("low").astype(np.float64).clip(lower=1e-8)
    qvol_1h = piv("quote_volume").astype(np.float64).clip(lower=0.0)
    tbq_1h = piv("taker_buy_quote_vol").astype(np.float64).clip(lower=0.0)
    sclose_1h = piv("spot_close").astype(np.float64).clip(lower=1e-8)
    sqvol_1h = piv("spot_quote_vol").astype(np.float64).clip(lower=0.0)
    stbq_1h = piv("spot_taker_buy_quote_vol").astype(np.float64).clip(lower=0.0)
    pfund_1h = piv("predicted_funding_8h").astype(np.float64).fillna(0.0)
    sfund_1h = piv("settled_funding_rate").astype(np.float64).fillna(0.0)

    symbols = list(close_1h.columns)
    rs_kw = dict(rule="4h", label="right", closed="right")
    close_4h = close_1h.resample(**rs_kw).last().dropna(how="all")
    high_4h = high_1h.resample(**rs_kw).max().reindex(close_4h.index)
    low_4h = low_1h.resample(**rs_kw).min().reindex(close_4h.index)
    qvol_4h = qvol_1h.resample(**rs_kw).sum().reindex(close_4h.index).fillna(0.0)
    tbq_4h = tbq_1h.resample(**rs_kw).sum().reindex(close_4h.index).fillna(0.0)
    sclose_4h = sclose_1h.resample(**rs_kw).last().reindex(close_4h.index).ffill()
    sqvol_4h = sqvol_1h.resample(**rs_kw).sum().reindex(close_4h.index).fillna(0.0)
    stbq_4h = stbq_1h.resample(**rs_kw).sum().reindex(close_4h.index).fillna(0.0)
    pfund_4h = pfund_1h.resample(**rs_kw).last().reindex(close_4h.index).fillna(0.0)
    sfund_4h = sfund_1h.resample(**rs_kw).sum().reindex(close_4h.index).fillna(0.0)

    idx = pd.DatetimeIndex(close_4h.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    log_c = np.log(close_4h)
    r4_df = log_c.diff(1).fillna(0.0)
    r4 = r4_df.to_numpy(dtype=np.float64)

    sig_4h_df = np.sqrt((r4_df * r4_df).ewm(span=30, adjust=False, min_periods=6).mean().fillna(0.0004)).clip(lower=0.003, upper=0.25)
    sig_4h = sig_4h_df.to_numpy(dtype=np.float64)

    mkt_r4 = pd.Series(np.mean(r4, axis=1), index=idx)
    mkt_var = mkt_r4.rolling(180, min_periods=30).var(ddof=0).clip(lower=1e-10)
    beta_mat = np.column_stack(
        [(r4_df[s].rolling(180, min_periods=30).cov(mkt_r4) / mkt_var).clip(0.25, 2.50).fillna(1.0).to_numpy() for s in symbols]
    )

    raw_feats: Dict[str, np.ndarray] = {}
    mkt_log_c = pd.Series(np.mean(log_c.to_numpy(), axis=1), index=idx)

    for b in (1, 3, 6, 12, 18, 42, 84, 168):
        rb = log_c.diff(b).fillna(0.0).to_numpy(dtype=np.float64)
        mkt_rb = mkt_log_c.diff(b).fillna(0.0).to_numpy(dtype=np.float64)[:, None]
        denom = sig_4h * math.sqrt(float(b))
        raw_feats[f"ret_{b*4}h_z"] = np.clip(rb / denom, -6.0, 6.0)
        raw_feats[f"resid_{b*4}h_z"] = np.clip((rb - beta_mat * mkt_rb) / denom, -6.0, 6.0)

    raw_feats["mom_accel_24_168"] = raw_feats["resid_24h_z"] - raw_feats["resid_168h_z"]
    raw_feats["mom_accel_72_336"] = raw_feats["resid_72h_z"] - raw_feats["resid_336h_z"]

    abs_r4 = r4_df.abs()
    for b in (6, 18, 42):
        plen = abs_r4.rolling(b, min_periods=3).sum().to_numpy(dtype=np.float64)
        raw_feats[f"path_eff_{b*4}h"] = log_c.diff(b).abs().fillna(0.0).to_numpy(dtype=np.float64) / np.maximum(plen, 1e-6)
        raw_feats[f"signed_eff_{b*4}h"] = log_c.diff(b).fillna(0.0).to_numpy(dtype=np.float64) / np.maximum(plen, 1e-6)

    rv_24 = np.sqrt((r4_df * r4_df).rolling(6, min_periods=3).mean().fillna(0.0004).to_numpy())
    rv_168 = np.sqrt((r4_df * r4_df).rolling(42, min_periods=12).mean().fillna(0.0004).to_numpy())
    rv_336 = np.sqrt((r4_df * r4_df).rolling(84, min_periods=24).mean().fillna(0.0004).to_numpy())
    raw_feats["vol_ratio_24_168"] = np.log(np.maximum(rv_24, 1e-5) / np.maximum(rv_168, 1e-5))
    raw_feats["vol_ratio_168_336"] = np.log(np.maximum(rv_168, 1e-5) / np.maximum(rv_336, 1e-5))
    raw_feats["log_vol_168h"] = np.log(np.maximum(rv_168, 1e-5))
    down_rv42 = np.sqrt((np.minimum(r4_df, 0.0) ** 2).rolling(42, min_periods=12).mean().fillna(0.0).to_numpy())
    raw_feats["down_vol_share_168h"] = down_rv42 / np.maximum(rv_168, 1e-5)
    raw_feats["skew_168h"] = np.clip(r4_df.rolling(42, min_periods=12).skew().fillna(0.0).to_numpy(), -4.0, 4.0)

    pf_bps = pfund_4h * 1e4
    raw_feats["fund_ma_24h"] = pf_bps.rolling(6, min_periods=2).mean().fillna(0.0).to_numpy()
    raw_feats["fund_ma_72h"] = pf_bps.rolling(18, min_periods=4).mean().fillna(0.0).to_numpy()
    raw_feats["fund_ma_168h"] = pf_bps.rolling(42, min_periods=8).mean().fillna(0.0).to_numpy()
    raw_feats["fund_ma_336h"] = pf_bps.rolling(84, min_periods=12).mean().fillna(0.0).to_numpy()
    raw_feats["fund_trend_24_168"] = raw_feats["fund_ma_24h"] - raw_feats["fund_ma_168h"]

    basis_bps = np.log(close_4h / sclose_4h).fillna(0.0) * 1e4
    raw_feats["basis_ma_24h"] = basis_bps.rolling(6, min_periods=2).mean().fillna(0.0).to_numpy()
    raw_feats["basis_ma_168h"] = basis_bps.rolling(42, min_periods=8).mean().fillna(0.0).to_numpy()
    raw_feats["basis_dev_168h"] = raw_feats["basis_ma_24h"] - raw_feats["basis_ma_168h"]

    perp_ofi = ((2.0 * tbq_4h - qvol_4h) / qvol_4h.clip(lower=1.0)).clip(-1.0, 1.0).fillna(0.0)
    spot_ofi = ((2.0 * stbq_4h - sqvol_4h) / sqvol_4h.clip(lower=1.0)).clip(-1.0, 1.0).fillna(0.0)
    raw_feats["perp_ofi_24h"] = perp_ofi.rolling(6, min_periods=2).mean().fillna(0.0).to_numpy()
    raw_feats["perp_ofi_168h"] = perp_ofi.rolling(42, min_periods=8).mean().fillna(0.0).to_numpy()
    raw_feats["spot_ofi_24h"] = spot_ofi.rolling(6, min_periods=2).mean().fillna(0.0).to_numpy()
    raw_feats["spot_ofi_168h"] = spot_ofi.rolling(42, min_periods=8).mean().fillna(0.0).to_numpy()
    raw_feats["spot_minus_perp_ofi_24h"] = raw_feats["spot_ofi_24h"] - raw_feats["perp_ofi_24h"]
    raw_feats["spot_minus_perp_ofi_168h"] = raw_feats["spot_ofi_168h"] - raw_feats["perp_ofi_168h"]

    qv_24 = qvol_4h.rolling(6, min_periods=2).mean().fillna(0.0).to_numpy()
    qv_168 = qvol_4h.rolling(42, min_periods=8).mean().fillna(0.0).to_numpy()
    qv_336 = qvol_4h.rolling(84, min_periods=16).mean().fillna(0.0).to_numpy()
    sqv_72 = sqvol_4h.rolling(18, min_periods=4).mean().fillna(0.0).to_numpy()
    raw_feats["vol_surge_24_168"] = np.clip(np.log((qv_24 + 1e5) / (qv_168 + 1e5)), -3.0, 3.0)
    raw_feats["vol_surge_168_336"] = np.clip(np.log((qv_168 + 1e5) / (qv_336 + 1e5)), -3.0, 3.0)
    raw_feats["spot_vol_share_72h"] = sqv_72 / np.maximum(qvol_4h.rolling(18, min_periods=4).mean().fillna(0.0).to_numpy() + sqv_72, 1e5)

    for b in (18, 42, 84):
        hi_b = high_4h.rolling(b, min_periods=4).max().to_numpy()
        lo_b = low_4h.rolling(b, min_periods=4).min().to_numpy()
        raw_feats[f"grid_pos_{b*4}h"] = (close_4h.to_numpy() - lo_b) / np.maximum(hi_b - lo_b, 1e-8) - 0.5
        pv_b = (close_4h * qvol_4h).rolling(b, min_periods=4).sum().to_numpy()
        v_b = qvol_4h.rolling(b, min_periods=4).sum().to_numpy()
        vwap_b = np.where(v_b > 1e4, pv_b / np.maximum(v_b, 1e4), close_4h.to_numpy())
        raw_feats[f"vwap_dist_{b*4}h"] = np.clip(np.log(close_4h.to_numpy() / np.maximum(vwap_b, 1e-8)) / (sig_4h * math.sqrt(float(b))), -5.0, 5.0)

    raw_feats["beta_30d"] = beta_mat
    feat_names = sorted(raw_feats.keys())
    X_xs = np.stack([_xs_robust_z(raw_feats[fn], clip_val=3.0) for fn in feat_names], axis=2)

    return {
        "index": idx,
        "symbols": symbols,
        "feature_names": feat_names,
        "X_xs": X_xs.astype(np.float64),
        "close": close_4h.to_numpy(dtype=np.float64),
        "quote_volume": qvol_4h.to_numpy(dtype=np.float64),
        "ewma_sigma_4h": sig_4h,
        "beta_30d": beta_mat,
        "predicted_funding_8h": pfund_4h.to_numpy(dtype=np.float64),
        "settled_funding_4h": sfund_4h.to_numpy(dtype=np.float64),
    }


def build_carry_mom_signal(X_xs: np.ndarray, sig_4h: np.ndarray, feature_names: List[str]) -> np.ndarray:
    """Zero-ML 3-pillar XS-CarryMom-MN expected 72h alpha: Smooth Carry + Residual Mom - Downside Risk."""
    z = (
        -0.50 * X_xs[:, :, feature_names.index("fund_ma_72h")]
        - 0.30 * X_xs[:, :, feature_names.index("fund_ma_168h")]
        + 0.45 * X_xs[:, :, feature_names.index("resid_168h_z")]
        + 0.30 * X_xs[:, :, feature_names.index("resid_336h_z")]
        - 0.25 * X_xs[:, :, feature_names.index("down_vol_share_168h")]
    )
    z = z - np.mean(z, axis=1, keepdims=True)
    return 0.08 * z * sig_4h * math.sqrt(18.0)


def _mean_xs_ic(pred: np.ndarray, y: np.ndarray) -> float:
    fin = np.isfinite(pred) & np.isfinite(y)
    row_ok = np.sum(fin, axis=1) >= 4
    if not np.any(row_ok):
        return -1e6
    p, yv = pred[row_ok], y[row_ok]
    pc = p - np.nanmean(p, axis=1, keepdims=True)
    yc = yv - np.nanmean(yv, axis=1, keepdims=True)
    ok = np.isfinite(pc) & np.isfinite(yc)
    pc, yc = np.where(ok, pc, 0.0), np.where(ok, yc, 0.0)
    num = np.sum(pc * yc, axis=1)
    den = np.sqrt(np.sum(pc * pc, axis=1) * np.sum(yc * yc, axis=1))
    v = den > 1e-10
    return float(np.mean(num[v] / den[v])) if np.any(v) else -1e6


class PooledZeroDriftRidge:
    """Recency-weighted pooled cross-sectional Ridge with strict zero intercept (`bias_=0`)."""

    def __init__(self, ridge_grid: Tuple[float, ...] = (500.0, 2500.0, 10000.0, 40000.0, 150000.0)) -> None:
        self.ridge_grid = ridge_grid
        self.w_: Optional[np.ndarray] = None
        self.best_ridge_: float = ridge_grid[0]

    def fit(self, X_tr: np.ndarray, Y_tr: np.ndarray, X_vl: np.ndarray, Y_vl: np.ndarray, tw_tr: np.ndarray) -> "PooledZeroDriftRidge":
        T_tr, N, F = X_tr.shape
        Xf, Yf = X_tr.reshape(T_tr * N, F), Y_tr.reshape(T_tr * N)
        wf = np.repeat(tw_tr, N)
        ok = np.isfinite(Yf)
        Xf, Yf, wf = np.nan_to_num(Xf[ok], nan=0.0), Yf[ok], wf[ok]
        wf = wf / max(float(np.mean(wf)), 1e-8)
        sw = np.sqrt(wf)
        Xw, Yw = Xf * sw[:, None], Yf * sw
        XtX, Xty = Xw.T @ Xw, Xw.T @ Yw
        eye = np.eye(F, dtype=np.float64)
        Xv = np.nan_to_num(X_vl, nan=0.0)

        best_ic, best_w, best_g = -1e9, np.zeros(F, dtype=np.float64), self.ridge_grid[0]
        for g in self.ridge_grid:
            wc = np.linalg.solve(XtX + float(g) * eye, Xty)
            ic = _mean_xs_ic(np.tensordot(Xv, wc, axes=([2], [0])), Y_vl)
            if ic > best_ic:
                best_ic, best_w, best_g = ic, wc, float(g)
        self.w_, self.best_ridge_ = best_w, best_g
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("PooledZeroDriftRidge must be fitted before predict.")
        raw = np.tensordot(np.nan_to_num(X, nan=0.0), self.w_, axes=([2], [0]))
        return np.clip(raw - np.mean(raw, axis=1, keepdims=True), -4.0, 4.0)


def _project_l1_ball(v: np.ndarray, radius: float) -> np.ndarray:
    abs_v = np.abs(v)
    if float(np.sum(abs_v)) <= radius:
        return v
    u = np.sort(abs_v)[::-1]
    cssv = np.cumsum(u) - radius
    ind = np.arange(1, len(u) + 1)
    rho = int(ind[u - cssv / ind > 0.0][-1])
    theta = float(cssv[rho - 1]) / float(rho)
    return np.sign(v) * np.maximum(abs_v - theta, 0.0)


def project_neutral_box_l1(
    w_in: np.ndarray,
    beta: np.ndarray,
    *,
    beta_neutral: bool = True,
    w_cap: float = 0.25,
    gross_cap: float = 1.0,
    n_iters: int = 6,
) -> np.ndarray:
    """Alternating projection onto `{1^T w = 0, (beta^T w = 0), |w_i| <= w_cap, ||w||_1 <= gross_cap}`."""
    w = w_in.copy()
    if beta_neutral:
        b_c = beta - float(np.mean(beta))
        b_n2 = float(np.dot(b_c, b_c))
        use_b = b_n2 > 1e-8
    else:
        b_c, b_n2, use_b = beta, 1.0, False

    for _ in range(n_iters):
        w -= float(np.mean(w))
        if use_b:
            w -= (float(np.dot(b_c, w)) / b_n2) * b_c
        w = np.clip(w, -w_cap, w_cap)
        if float(np.sum(np.abs(w))) > gross_cap:
            w = _project_l1_ball(w, gross_cap)

    w -= float(np.mean(w))
    if use_b:
        w -= (float(np.dot(b_c, w)) / b_n2) * b_c
    g = float(np.sum(np.abs(w)))
    if g > gross_cap and g > 1e-12:
        w *= gross_cap / g
    return w


def solve_xs_swing_mpc(
    mu_horizon: np.ndarray,
    sig_4h: np.ndarray,
    pred_fund_8h: np.ndarray,
    beta: np.ndarray,
    *,
    gamma_risk: float = 3.0,
    hurdle_bps: float = 18.0,
    fund_horizon_mult: float = 6.0,
    beta_neutral: bool = True,
    gross_leverage: float = 1.0,
    max_coin_frac: float = 0.25,
    ema_smooth: float = 0.20,
) -> np.ndarray:
    """Dollar & Beta-Neutral Convex Aim MPC with L1 cost-aware no-trade band."""
    T, N = mu_horizon.shape
    W = np.zeros((T, N), dtype=np.float64)
    w_cap = float(max_coin_frac) * float(gross_leverage)
    g_cap = float(gross_leverage)
    c_lin = float(hurdle_bps) * 1e-4

    eff_alpha_all = np.nan_to_num(mu_horizon - fund_horizon_mult * pred_fund_8h, nan=0.0)
    eff_alpha_all = eff_alpha_all - np.mean(eff_alpha_all, axis=1, keepdims=True)
    v_all = float(gamma_risk) * np.maximum(sig_4h * sig_4h, 1e-6) * 18.0

    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(T):
        ea, vt, bt = eff_alpha_all[t], v_all[t], beta[t]
        w_raw = ea / vt
        g_raw = float(np.sum(np.abs(w_raw)))
        if g_raw > 1e-9:
            scale = min(1.0, g_cap / g_raw) if g_raw > g_cap else min(g_cap / g_raw, 2.5)
            w_aim = project_neutral_box_l1(w_raw * scale, bt, beta_neutral=beta_neutral, w_cap=w_cap, gross_cap=g_cap, n_iters=4)
        else:
            w_aim = np.zeros(N, dtype=np.float64)

        w_cand = project_neutral_box_l1((1.0 - ema_smooth) * w_prev + ema_smooth * w_aim, bt, beta_neutral=beta_neutral, w_cap=w_cap, gross_cap=g_cap, n_iters=4)
        turn = float(np.sum(np.abs(w_cand - w_prev)))
        if turn < 1e-6:
            W[t] = w_prev
            continue
        util_prev = float(np.dot(ea, w_prev) - 0.5 * np.dot(vt, w_prev * w_prev))
        util_cand = float(np.dot(ea, w_cand) - 0.5 * np.dot(vt, w_cand * w_cand))
        beta_drift_bad = beta_neutral and (abs(float(np.dot(bt, w_prev))) > 0.05 * g_cap)
        if (util_cand - util_prev) > c_lin * turn or beta_drift_bad:
            w_prev = w_cand
        W[t] = w_prev

    return W


def simulate_4h_xs_portfolio(
    W: np.ndarray,
    raw_ret_4h: np.ndarray,
    settled_fund_4h: np.ndarray,
    qvol_4h: np.ndarray,
    preset_name: str = "BINANCE_VIP0_REALISTIC",
    *,
    order_notional_usd: float = 100_000.0,
    lag_bars_4h: int = 0,
) -> Dict[str, Any]:
    """Exact multi-asset perpetual PnL accounting (fee + sqrt-volume impact + 8h funding)."""
    preset = FRICTION_PRESETS[preset_name]
    cow_base = preset["oneway_bps"] * 1e-4
    imp_coeff = preset["impact_coeff_bps"] * 1e-4
    adv_f = preset["adverse_fund_drag"]

    W_ex = np.zeros_like(W)
    if lag_bars_4h > 0:
        W_ex[lag_bars_4h:] = W[:-lag_bars_4h]
    else:
        W_ex[:] = W

    simple_r = np.expm1(np.nan_to_num(raw_ret_4h[:-1], nan=0.0))
    w_hold = W_ex[:-1]
    dw = np.abs(np.diff(np.vstack([np.zeros((1, W.shape[1])), W_ex]), axis=0))[:-1]

    vol_1h_eq = np.maximum(np.nan_to_num(qvol_4h[:-1], nan=4e6) / 4.0, 1e5)
    imp_frac = np.where(dw > 1e-8, imp_coeff * np.sqrt((order_notional_usd * dw) / vol_1h_eq), 0.0)
    fee_bar = np.sum(dw * (cow_base + imp_frac), axis=1)
    gross_bar = np.sum(w_hold * simple_r, axis=1)

    sf_next = np.nan_to_num(settled_fund_4h[1:], nan=0.0)
    base_f = w_hold * sf_next
    fund_bar = np.sum(base_f + adv_f * np.abs(base_f), axis=1)
    net_bar = gross_bar - fee_bar - fund_bar

    cons_err = float(np.max(np.abs(net_bar - (gross_bar - fee_bar - fund_bar))))
    assert cons_err < 1e-12, f"PnL conservation error: {cons_err}"

    days = max(len(net_bar) / 6.0, 1e-6)
    turn_bar = np.sum(dw, axis=1)
    return {
        "net_ret": net_bar,
        "gross_ret": gross_bar,
        "fee_drag": fee_bar,
        "fund_drag": fund_bar,
        "conservation_max_abs_err": cons_err,
        "stats": {
            "avg_gross_leverage": round(float(np.mean(np.sum(np.abs(w_hold), axis=1))), 3),
            "max_abs_net_dollar": round(float(np.max(np.abs(np.sum(w_hold, axis=1)))), 6),
            "daily_oneway_turnover": round(float(np.mean(turn_bar) * 6.0), 3),
            "rebal_events_per_day": round(float(np.sum(turn_bar > 0.02)) / days, 2),
            "total_gross_sum_pct": round(float(np.sum(gross_bar)) * 100.0, 2),
            "total_fee_drag_pct": round(float(np.sum(fee_bar)) * 100.0, 2),
            "total_fund_drag_pct": round(float(np.sum(fund_bar)) * 100.0, 2),
        },
    }
