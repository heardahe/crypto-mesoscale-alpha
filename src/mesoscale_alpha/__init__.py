"""Mesoscale Alpha: Point-in-Time Crypto Perpetual Alpha, Convex MPC & Market-Neutral Portfolio Engine."""

from mesoscale_alpha.jump_model import CausalJumpModel
from mesoscale_alpha.meso_sig_mpc import (
    ZeroDriftSignatureRidge,
    solve_boyd_mpc_3step_box,
    solve_boyd_mpc_weight_box,
)
from mesoscale_alpha.portfolio import combine_orthogonal_streams, compute_stream_metrics
from mesoscale_alpha.stats_audit import compute_honest_dsr, compute_symmetric_purged_cscv
from mesoscale_alpha.xs_carry_mom import (
    FRICTION_PRESETS,
    PooledZeroDriftRidge,
    build_4h_xs_panel,
    build_carry_mom_signal,
    project_neutral_box_l1,
    simulate_4h_xs_portfolio,
    solve_xs_swing_mpc,
)

__all__ = [
    "FRICTION_PRESETS",
    "CausalJumpModel",
    "PooledZeroDriftRidge",
    "ZeroDriftSignatureRidge",
    "build_4h_xs_panel",
    "build_carry_mom_signal",
    "combine_orthogonal_streams",
    "compute_honest_dsr",
    "compute_stream_metrics",
    "compute_symmetric_purged_cscv",
    "project_neutral_box_l1",
    "simulate_4h_xs_portfolio",
    "solve_boyd_mpc_3step_box",
    "solve_boyd_mpc_weight_box",
    "solve_xs_swing_mpc",
]
