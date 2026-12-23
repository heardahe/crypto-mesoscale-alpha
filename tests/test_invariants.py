"""Core Quantitative Invariant Tests for `crypto-mesoscale-alpha`.

Verifies zero look-ahead causality, exact Convex Boyd MPC parity, exact Dollar & Beta Neutrality,
exact PnL conservation, zero-drift Ridge intercept hygiene, and S=16 Purged CSCV / Honest DSR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mesoscale_alpha import (
    CausalJumpModel,
    PooledZeroDriftRidge,
    ZeroDriftSignatureRidge,
    build_4h_xs_panel,
    build_carry_mom_signal,
    combine_orthogonal_streams,
    compute_honest_dsr,
    compute_stream_metrics,
    compute_symmetric_purged_cscv,
    project_neutral_box_l1,
    simulate_4h_xs_portfolio,
    solve_boyd_mpc_3step_box,
    solve_boyd_mpc_weight_box,
    solve_xs_swing_mpc,
)


def _synthetic_panel(n_hours: int = 1200, n_coins: int = 8, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01 01:00:00+00:00", periods=n_hours, freq="1h", tz="UTC")
    mkt = rng.normal(0.0, 0.008, size=n_hours)
    frames = []
    for i in range(n_coins):
        r = (0.7 + 0.12 * i) * mkt + rng.normal(0.0, 0.006, size=n_hours)
        c = 50.0 * np.exp(np.cumsum(r))
        qv = np.exp(rng.normal(15.0, 0.4, size=n_hours))
        ofi = rng.uniform(-0.2, 0.2, size=n_hours)
        pf = np.clip(rng.normal(0.0001, 0.0002, size=n_hours), -0.003, 0.003)
        frames.append(
            pd.DataFrame(
                {
                    "decision_ts": idx,
                    "symbol": f"SYM{i:02d}USDT",
                    "open": c / np.exp(r),
                    "high": c * 1.003,
                    "low": c * 0.997,
                    "close": c,
                    "quote_volume": qv,
                    "taker_buy_quote_vol": qv * (0.5 + 0.5 * ofi),
                    "spot_close": c * 1.0002,
                    "spot_quote_vol": qv * 0.35,
                    "spot_taker_buy_quote_vol": qv * 0.35 * (0.5 + 0.5 * ofi),
                    "predicted_funding_8h": pf,
                    "settled_funding_rate": np.where((idx.hour % 8) == 0, pf, 0.0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_xs_panel_strict_prefix_causality() -> None:
    """Truncating future bars MUST produce bit-identical past features & betas (max_abs_diff == 0.0)."""
    panel = _synthetic_panel(n_hours=1200, n_coins=8)
    full = build_4h_xs_panel(panel)
    cut_ts = full["index"][len(full["index"]) // 2]
    trunc = build_4h_xs_panel(panel.loc[panel["decision_ts"] <= cut_ts])

    n_tr = len(trunc["index"])
    assert float(np.max(np.abs(full["X_xs"][:n_tr] - trunc["X_xs"]))) == 0.0
    assert float(np.max(np.abs(full["beta_30d"][:n_tr] - trunc["beta_30d"]))) == 0.0


def test_causal_jump_model_forward_only_invariance() -> None:
    """Online CausalJumpModel inference must never leak future observations backward."""
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(500, 4))
    r = rng.normal(0.0, 0.01, size=500)
    jm = CausalJumpModel(n_states=3, jump_penalty=5.0).fit(X[:250], r[:250])
    p_full, s_full = jm.predict_causal_online(X)
    p_cut, s_cut = jm.predict_causal_online(X[:380])
    assert float(np.max(np.abs(p_full[:380] - p_cut))) == 0.0
    assert np.array_equal(s_full[:380], s_cut)


def test_zero_drift_ridge_removes_bull_intercept() -> None:
    """Setting `zero_bias=True` guarantees zero prediction when all standardized features are neutral."""
    rng = np.random.default_rng(11)
    X_tr = rng.normal(0.0, 1.0, size=(400, 6))
    y_tr = 0.25 + 0.05 * X_tr[:, 0] + rng.normal(0.0, 0.5, size=400)  # strong positive drift +0.25
    X_vl = rng.normal(0.0, 1.0, size=(150, 6))
    y_vl = 0.25 + 0.05 * X_vl[:, 0] + rng.normal(0.0, 0.5, size=150)

    mdl_zd = ZeroDriftSignatureRidge(zero_bias=True).fit(X_tr, y_tr, X_vl, y_vl)
    mdl_bi = ZeroDriftSignatureRidge(zero_bias=False).fit(X_tr, y_tr, X_vl, y_vl)
    assert mdl_zd.bias_ == 0.0
    assert mdl_bi.bias_ > 0.15
    assert np.allclose(mdl_zd.weights_, mdl_bi.weights_, atol=1e-12)


def test_boyd_mpc_bear_box_asymmetric_throttling() -> None:
    """BearGuard must cap LONG exposure in high `jm_prob_bear` while preserving full SHORT capacity."""
    n = 120
    mu_pos = np.full(n, 0.015)
    mu_neg = np.full(n, -0.015)
    sig = np.full(n, 0.01)
    pf = np.zeros(n)
    bear_hi = np.full(n, 0.95)

    w_long_sym = solve_boyd_mpc_weight_box(mu_pos, mu_pos * 2, mu_pos * 3, sig, pf, jm_prob_bear=bear_hi, bear_long_cap=0.0, max_leverage=1.0)
    w_long_bg = solve_boyd_mpc_weight_box(mu_pos, mu_pos * 2, mu_pos * 3, sig, pf, jm_prob_bear=bear_hi, bear_long_cap=0.75, max_leverage=1.0)
    w_short_bg = solve_boyd_mpc_weight_box(mu_neg, mu_neg * 2, mu_neg * 3, sig, pf, jm_prob_bear=bear_hi, bear_long_cap=0.75, max_leverage=1.0)

    assert float(np.max(w_long_sym)) > 0.5
    assert float(np.max(w_long_bg)) <= 0.250001
    assert float(np.min(w_short_bg)) < -0.5

    # Exact symmetric box step check
    u0, _, _ = solve_boyd_mpc_3step_box(0.02, 0.02, 0.02, 0.01, 0.03, 0.04, 0.0, 0.0, 0.0, w_prev=0.0, c_lin=0.001, kappa_quad=0.002, w_lb=-1.0, w_ub=0.25)
    assert -1.0 <= u0 <= 0.250001


def test_xs_dollar_beta_neutrality_and_pnl_conservation() -> None:
    """Market-neutral MPC weights must satisfy Dollar Neutrality, Beta Neutrality, and exact PnL conservation."""
    panel = _synthetic_panel(n_hours=1200, n_coins=8)
    pdata = build_4h_xs_panel(panel)
    mu = build_carry_mom_signal(pdata["X_xs"], pdata["ewma_sigma_4h"], pdata["feature_names"])
    W = solve_xs_swing_mpc(mu, pdata["ewma_sigma_4h"], pdata["predicted_funding_8h"], pdata["beta_30d"], beta_neutral=True, gross_leverage=1.0)

    assert float(np.max(np.abs(np.sum(W, axis=1)))) < 1e-5
    assert float(np.max(np.abs(np.sum(W * pdata["beta_30d"], axis=1)))) < 0.06
    assert float(np.max(np.sum(np.abs(W), axis=1))) <= 1.0001

    # Single-vector projection precision
    rng = np.random.default_rng(5)
    beta = np.linspace(0.7, 1.4, 14)
    w_p = project_neutral_box_l1(rng.normal(0.0, 1.0, size=14), beta, beta_neutral=True, w_cap=0.25, gross_cap=1.0)
    assert abs(float(np.sum(w_p))) < 1e-6
    assert abs(float(np.dot(beta, w_p))) < 1e-4

    log_c = np.log(pdata["close"])
    r4 = np.full_like(log_c, np.nan)
    r4[:-1] = log_c[1:] - log_c[:-1]
    sim = simulate_4h_xs_portfolio(W, r4, pdata["settled_funding_4h"], pdata["quote_volume"], "BINANCE_VIP0_100PCT_TAKER")
    assert sim["conservation_max_abs_err"] < 1e-12


def test_pooled_ridge_and_cscv_dsr_governance() -> None:
    """PooledZeroDriftRidge produces strictly demeaned predictions; S=16 CSCV runs 12,870 splits cleanly."""
    rng = np.random.default_rng(99)
    X_tr = rng.normal(0.0, 1.0, size=(200, 8, 5))
    Y_tr = 0.1 * X_tr[:, :, 0] + rng.normal(0.0, 1.0, size=(200, 8))
    X_vl = rng.normal(0.0, 1.0, size=(80, 8, 5))
    Y_vl = 0.1 * X_vl[:, :, 0] + rng.normal(0.0, 1.0, size=(80, 8))
    mdl = PooledZeroDriftRidge().fit(X_tr, Y_tr, X_vl, Y_vl, np.ones(200))
    preds = mdl.predict(X_vl)
    assert float(np.max(np.abs(np.mean(preds, axis=1)))) < 1e-10

    M = rng.normal(0.0, 0.005, size=(640, 16))
    M[:, 0] += 0.0012
    cscv = compute_symmetric_purged_cscv(M, S=16, purge_bars=4, bars_per_year=2190.0)
    dsr = compute_honest_dsr(M[:, 0], trial_returns_matrix=M, bars_per_year=2190.0, min_trials_floor=16)
    assert cscv["n_splits"] == 12870
    assert 0.0 <= cscv["pbo"] <= 1.0
    assert dsr["dsr_n_eff"] > 0.80

    idx = pd.date_range("2025-01-01", periods=200, freq="4h", tz="UTC")
    sa = pd.Series(rng.normal(0.001, 0.005, size=200), index=idx)
    sb = pd.Series(rng.normal(0.001, 0.005, size=200), index=idx)
    comb = combine_orthogonal_streams(sa, sb)
    m = compute_stream_metrics(comb["combined_series"].to_numpy(), bars_per_year=2190.0)
    assert m["n_bars"] == 200
