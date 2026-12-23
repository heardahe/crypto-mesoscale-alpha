# Crypto Mesoscale Alpha (`crypto-mesoscale-alpha`)

[![CI](https://github.com/heardahe/crypto-mesoscale-alpha/actions/workflows/ci.yml/badge.svg)](https://github.com/heardahe/crypto-mesoscale-alpha/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Look-Ahead](https://img.shields.io/badge/Point--in--Time-Prefix%20Diff%20%3D%200.0-success)](#engineering--statistical-invariants)

> **Institutional-grade Point-in-Time research & convex execution framework for Binance USDT-M Perpetual Futures (`2020–2026`).**
> Combines a zero-drift path-signature **Single-Asset Convex MPC engine (`MesoSig-MPC`)** with an orthogonal (`ρ = +0.024`) **14-Perpetual Dollar & Beta-Neutral Carry-Momentum engine (`XS-CarryMom-MN`)**, audited under real Binance VIP0 fees, `100% Taker` stress, `+1h/+4h` execution delays, `1m` intrabar liquidation physics, `S=16 Purged CSCV (PBO)`, and `Honest Deflated Sharpe Ratio (DSR)`.

---

## Key Empirical Findings (5.57Y Full-Cycle + 2022 `-64%` Bear + Nov–Dec 2026 `-42%` Crash)

All headline numbers below use **`BINANCE_VIP0_REALISTIC`** (2 bps maker / 5 bps taker + 2 bps adversarial maker queue penetration / dynamic volume impact + exact historical Binance 8-hour funding settlements — **no zero-fee or optimistic maker assumptions**).

| Engine / Portfolio (`BINANCE_VIP0_REALISTIC`) | `5.57Y` Return (`CAGR`) | `5.57Y` Sharpe | `5.57Y` MDD | `β_BTC` | `2022` Bear (`BTC -64%`) | `2.00Y` Return (`SR` / `MDD`) | Full `2026` (`BTC -48.6%`) | `S=16` CSCV `PBO` (`5.57Y` / `2.00Y`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Benchmark: `BTC Buy & Hold`* | `+31.8%` (`+5.1%`) | `0.36` | `77.2%` | `+1.000` | `-64.3%` | `+10.2%` (`0.33` / `53.8%`) | `-48.6%` | — |
| **`MesoSig-MPC`** (`BTCUSDT`, `1x`, `bias_=0`) | **`+1,323.8%`** (`+60.8%`) | **`1.68`** | `25.3%` | `+0.041` | `-4.4%` *(VIP `+9.3%`)* | **`+108.0%`** (`1.62` / `17.4%`) | **`+27.0%`** | **`27.2%`** / `86.4%` |
| **`MesoSig-MPC-BearGuard`** (`BTCUSDT`, `1x`) | `+664.2%` (`+43.9%`) | `1.47` | `26.7%` | `-0.018` | **`+0.4%`** *(VIP `+8.7%`)* | `+104.0%` (`1.59` / `17.8%`) | **`+42.3%`** | **`27.2%`** / `86.4%` |
| **`XS-CarryMom-MN`** (`14-Coin` Beta-Neutral, `1x`) | `+143.1%` (`+17.2%`) | `1.08` | `20.6%` | **`-0.001`** | **`+11.4%`** | `+20.5%` (`0.77` / `13.5%`) | `-3.8%` *(Nov–Dec `-0.6%`)* | **`25.1%` / `24.7%`** |
| **`OrthoCrypto-50/50`** (`50% MesoSig + 50% XS`, `1x`) | **`+540.2%`** (`+39.4%`) | **`1.96`** | **`15.8%`** | **`+0.015`** | **`+3.6%`** | `+61.1%` (**`1.79`** / **`9.2%`**) | **`+11.4%`** | — *(Combined `ρ = +0.024`)* |
| **`OrthoCrypto-50/50`** (`2.0x` Half-Kelly Scale) | `+3,271.9%` (`+87.7%`) | `1.93` | `29.8%` | `+0.030` | **`+8.6%`** | `+150.2%` (`1.70` / `18.1%`) | `~+23%` | — |

> **Latency & Harsh Friction Verification:**
> - **`MesoSig-MPC` (`2.00Y VIP0`):** Even with a full **`+1 hour` execution delay**, achieves **`+81.0%` (`CAGR +34.6%`, `SR 1.30`, `MDD 18.1%`, `+24.3 bps/trade`)** across `271` trades (~`0.37` trades/day, mean hold `57.5h`). `5.57Y` `Honest DSR` against `108` candidate trials = **`0.951` (`VIP0`) / `0.990` (`VIP`)**.
> - **`XS-CarryMom-MN` (`5.57Y`):** Under **`100% Taker` (`13 bps` RT, zero maker fills!)** achieves **`+128.8%` (`SR 1.01`)**, under **`HOSTILE_20BPS`** achieves **`+68.1%`**, and under a full **`+4 hour` delay** holds **`SR = 1.01`**, while earning **`+23.2%` net cash carry** from real 8h Binance funding settlements.

---

## Visual Evidence

### 1. Single-Asset `MesoSig-MPC` & `S=16 Purged CSCV` Audit (`5.57Y` + Bear-Regime Survival)
![MesoSig-MPC PBO and Bear Survival](docs/figures/phase1_bias_fix_and_pbo_comparison.png)

### 2. Multi-Asset 14-Coin Market-Neutral (`XS-CarryMom-MN`): Grinold Breadth Law (`2Y PBO: 86.4% -> 24.7%`)
![14-Coin Market-Neutral Swing Report](docs/figures/multi_asset_xs_v2_swing_report.png)

### 3. True Out-of-Time Blind Lockbox Benchmark (`2026-11-01 -> 2026-12-22`, `BTC -41.9%` Crash)
![Blind Lockbox Benchmark](docs/figures/lockbox_2026_11_12_equity_and_comparison.png)

> **Scientific Integrity Disclosure:** The `2026-11-01 -> 2026-12-22` (`BTC -41.9%`) window was first run strictly blind on frozen pre-audit models (exposing structural `LONG` bias in earlier models). Subsequent zero-drift (`bias_ = 0.0`) and asymmetric `BearGuard` fixes were designed strictly on `<= 2026-10-31` (`2022 -64%` bear diagnostics) with zero tuning on Nov–Dec; however, per strict scientific discipline, Nov–Dec results for modified models are explicitly classified as **post-audit verification checks**, not a virgin lockbox.

---

## Falsified Hypotheses — What Failed & Why

In quantitative finance, proving *what does not survive real market physics* is as valuable as what does. Across 12 research iterations (`2021–2026`), the following popular approaches were **empirically falsified**:

| Hypothesis Tested | Empirical Result (VIP0 / Realistic) | Root Mathematical Cause |
| :--- | :--- | :--- |
| **1m–10m Directional Scalping** | Net negative or flat (`10m 2Y: +4.0% SR 0.54`, `1h–4h` fixed horizon: `-6.5%..+2.1%`) | **$\sqrt{\Delta t}$ vs Fixed Cost Wall:** `1m` BTC $\sigma \approx 7.6\text{ bps}$ (expected gross alpha `~1–3 bps`) cannot beat `6–14 bps` VIP0 round-trip fees + adverse selection. |
| **High-AUROC Turning-Point Trading** | `Imminent AUROC = 0.84` but live-simulated PnL `-7.2%` to `+3.25%` (`Hostile -0.32%`) | **Win-Rate Paradox:** Tight profit-taking wins ~64% of trades, but the remaining 36% breakout tails erase all gains. |
| **`4x–5x` Portfolio Leverage** | Solo BTC `5x`: `MDD = 91.4%`, worst single trade `-52.0%`, CAGR plateaus (`+242% -> +249%`) | **Kelly Peak & Volatility Drag ($-\frac{1}{2}k^2\sigma^2$):** Quadratic variance drag absorbs marginal gain while exposing accounts to fat-tail `-100%` liquidation. Sweet spot: **`1.5x–2.0x` on `OrthoCrypto-50/50`**. |
| **12h Triple-Barrier Meta-Labeling (`v3`)** | Original `2Y VIP0: +0.3%`; once uncentered L2/ETF LONG drift was removed (`80% -> 58% LONG`), `2Y` fell to `-17.3%` | Recent edge was disguised bull-market directional beta from uncentered post-2023 features (`etf_inflow`, `oi_l2_squeeze`, `l2_obi`). |
| **Fixed `1h–4h` Fast Cross-Sectional Carry** | `+146.9%` gross+funding, but **`-83.9%` net** (`315.6%` fees at `2.76x/day` turnover) | Chasing 1h funding noise destroys carry via turnover; smoothing to `72h/168h` on a `4h` clock cut fees to `25.7%` and turned net return to **`+143.1%` (`SR 1.08`)**. |
| **Tree-Based ML on 14-Coin Panel (`LightGBM`)** | `5.57Y VIP0: -3.8%` (`SR -0.04`) vs zero-ML `XS-CarryMom-MN` (`+143.1%`, `SR 1.08`) | Non-linear splits overfit cross-sectional crypto noise across only 14 assets; low-variance structural factors and penalized zero-drift Ridge generalized far better. |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["Point-in-Time Public Binance S3 Feeds"]
        D1["Perp & Spot OHLCV + Taker Flow"]
        D2["Premium Index -> Causal 8h Funding"]
        D3["14 Liquid Perps (2020-10 -> 2026-12)"]
    end

    subgraph Engine1["Engine 1: MesoSig-MPC (Single-Asset BTC)"]
        E1A["CausalJumpModel (Forward-Only DP, λ=5)"]
        E1B["ZeroDriftSignatureRidge (bias_=0.0)"]
        E1C["3-Period Convex Box Boyd MPC (L1 No-Trade Band)"]
        E1A --> E1B --> E1C
    end

    subgraph Engine2["Engine 2: XS-CarryMom-MN (14-Coin Market-Neutral)"]
        E2A["53 Causal 4h XS Features (Median/MAD Z-Score)"]
        E2B["3-Pillar Carry + Residual Mom - Downside Risk"]
        E2C["Exact Dollar & Beta-Neutral Convex MPC (Duchi L1)"]
        E2A --> E2B --> E2C
    end

    subgraph Risk["Orthogonal Portfolio & Statistical Governance"]
        R1["OrthoCrypto-50/50 (ρ = +0.024, β ≈ 0.015)"]
        R2["S=16 Purged CSCV (12,870 splits) + Honest DSR"]
        R1 --> R2
    end

    Data --> Engine1 --> Risk
    Data --> Engine2 --> Risk
```

---

## Engineering & Statistical Invariants

Every invariant is enforced automatically in [`tests/test_invariants.py`](tests/test_invariants.py) and GitHub Actions CI:

1. **Bit-Exact Point-in-Time Causality:** Truncating the dataset at any past timestamp `T` yields `max_abs_diff == 0.0` across all 53 cross-sectional features, 30-day rolling market betas, and `CausalJumpModel` forward-only regime probabilities.
2. **Exact Neutrality & Leverage Bounds:** `project_neutral_box_l1` enforces `|sum(w)| < 1e-6` (dollar neutrality), `|beta · w| < 1e-4` (causal beta neutrality), per-coin concentration cap (`<= 25%` of gross), and exact `L1` gross leverage cap.
3. **Exact PnL Conservation:** `max(|net_ret - (gross_ret - fee_drag - funding_drag)|) < 1e-12` on every bar.
4. **Anti-Leakage Walk-Forward Purging:** Expanding walk-forward folds enforce `purge >= max_label_horizon` (`168h` for 7-day swing labels) plus `48h` embargo before every validation and test boundary.
5. **Survivorship & Live Readiness Disclosure:** The 14-coin universe (`BTC, ETH, BNB, XRP, SOL, DOGE, ADA, LINK, AVAX, LTC, DOT, BCH, ETC, UNI`) includes both outperformers and 2020-era laggards, but excludes delisted catastrophes (`LUNA`, `FTT`). Production deployment requires a dynamic rolling-volume universe filter, depeg/halt circuit breakers, and 60–90 days of live paper-trading prior to real capital allocation.

---

## Quick Start

```bash
# 1. Install package & test dependencies
pip install -e ".[dev]"

# 2. Run all quantitative invariant tests (causality, neutrality, PnL conservation, CSCV/DSR)
pytest -v

# 3. Run the <5s self-contained synthetic demo (no external download needed)
python scripts/run_demo.py

# 4. (Optional) Download public 14-coin Binance S3 data (no API keys required) & run full backtest
python scripts/ingest_binance_14coins.py --start 2020-10 --end 2026-11 --out-dir data/multi_asset
python scripts/run_xs_backtest.py --panel data/multi_asset/panel_1h_14coins.parquet --gross-leverage 1.0
```

---

## Disclaimer

This repository is strictly for **quantitative research and educational purposes**. Nothing herein constitutes financial advice or a solicitation to trade live capital.
