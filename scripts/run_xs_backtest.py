#!/usr/bin/env python3
"""Reproducible 14-Coin XS-CarryMom-MN Backtest & S=16 Purged CSCV CLI.

Runs on the local parquet produced by `scripts/ingest_binance_14coins.py`.
Usage:
  python scripts/run_xs_backtest.py --panel data/multi_asset/panel_1h_14coins.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mesoscale_alpha import (
    FRICTION_PRESETS,
    build_4h_xs_panel,
    build_carry_mom_signal,
    compute_honest_dsr,
    compute_stream_metrics,
    compute_symmetric_purged_cscv,
    simulate_4h_xs_portfolio,
    solve_xs_swing_mpc,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run reproducible XS-CarryMom-MN multi-asset backtest.")
    ap.add_argument("--panel", default="data/multi_asset/panel_1h_14coins.parquet", help="Path to 14-coin 1h panel parquet")
    ap.add_argument("--start", default="2021-04-01 00:00:00+00:00", help="OOS start UTC")
    ap.add_argument("--end", default="2026-11-01 00:00:00+00:00", help="OOS end UTC")
    ap.add_argument("--gross-leverage", type=float, default=1.0, help="Gross leverage cap (1.0 or 2.0)")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    panel_df = pd.read_parquet(args.panel)
    pdata = build_4h_xs_panel(panel_df)
    idx = pdata["index"]
    mask = (idx >= pd.Timestamp(args.start)) & (idx < pd.Timestamp(args.end))
    X = pdata["X_xs"][mask]
    sig = pdata["ewma_sigma_4h"][mask]
    pf = pdata["predicted_funding_8h"][mask]
    sf = pdata["settled_funding_4h"][mask]
    beta = pdata["beta_30d"][mask]
    qv = pdata["quote_volume"][mask]
    c = pdata["close"][mask]
    log_c = np.log(np.maximum(c, 1e-8))
    r4 = np.full_like(log_c, np.nan)
    r4[:-1] = log_c[1:] - log_c[:-1]
    btc_i = pdata["symbols"].index("BTCUSDT") if "BTCUSDT" in pdata["symbols"] else 0
    btc_r4 = c[1:, btc_i] / np.maximum(c[:-1, btc_i], 1e-8) - 1.0

    mu = build_carry_mom_signal(X, sig, pdata["feature_names"])
    W = solve_xs_swing_mpc(mu, sig, pf, beta, gamma_risk=3.0, hurdle_bps=18.0, fund_horizon_mult=6.0, beta_neutral=True, gross_leverage=args.gross_leverage, ema_smooth=0.20)

    out = {"gross_leverage": args.gross_leverage, "presets": {}}
    for p_name in FRICTION_PRESETS:
        sim = simulate_4h_xs_portfolio(W, r4, sf, qv, p_name, lag_bars_4h=0)
        sim_l1 = simulate_4h_xs_portfolio(W, r4, sf, qv, p_name, lag_bars_4h=1)
        m = compute_stream_metrics(sim["net_ret"], bars_per_year=2190.0, benchmark_returns=btc_r4)
        m_l1 = compute_stream_metrics(sim_l1["net_ret"], bars_per_year=2190.0, benchmark_returns=btc_r4)
        out["presets"][p_name] = {"metrics": m, "lag_4h_metrics": m_l1, "exec_stats": sim["stats"]}
        print(
            f"  {p_name:25s} | Ret={m['return_pct']:+7.1f}% | CAGR={m['cagr_pct']:+5.1f}% | SR={m['sharpe']:.2f} | "
            f"MDD={m['mdd_pct']:4.1f}% | Beta={m['beta_benchmark']:+.3f} | Lag+4h SR={m_l1['sharpe']:.2f}"
        )

    # S=16 Purged CSCV over hurdle/smooth/beta grid
    cols = []
    for hb in (10.0, 14.0, 18.0, 24.0):
        for sm in (0.15, 0.25, 0.40):
            for bn in (True, False):
                w_c = solve_xs_swing_mpc(mu, sig, pf, beta, gamma_risk=3.0, hurdle_bps=hb, fund_horizon_mult=6.0, beta_neutral=bn, gross_leverage=args.gross_leverage, ema_smooth=sm)
                cols.append(simulate_4h_xs_portfolio(w_c, r4, sf, qv, "BINANCE_VIP0_REALISTIC")["net_ret"])
    M = np.column_stack(cols)
    cscv = compute_symmetric_purged_cscv(M, S=16, purge_bars=42, bars_per_year=2190.0)
    dsr = compute_honest_dsr(out["presets"]["BINANCE_VIP0_REALISTIC"]["metrics"]["n_bars"] and M[:, 0], trial_returns_matrix=M, bars_per_year=2190.0, min_trials_floor=24)
    out["cscv_s16"] = cscv
    out["honest_dsr"] = dsr
    print(f"\n[S=16 Purged CSCV] PBO={cscv['pbo']*100:.1f}% | ProbOOSLoss={cscv['prob_oos_loss']*100:.1f}% | MedOOS_SR={cscv['median_oos_sr']:.2f}")

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
