"""Strictly Causal Online Statistical Jump Model (Shu, Yu & Mulvey 2024).

Fits regime centroids offline strictly on the training fold via coordinate descent + Viterbi,
then runs strictly forward-only online dynamic programming (`zero backward smoothing`) on
validation and out-of-sample streams so inference at time `t` never reads `t' > t`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class CausalJumpModel:
    """K-state Statistical Jump Model with strictly forward-only online inference."""

    def __init__(
        self,
        n_states: int = 3,
        jump_penalty: float = 5.0,
        max_iter: int = 15,
        temp: float = 0.75,
    ) -> None:
        self.n_states = int(n_states)
        self.jump_penalty = float(jump_penalty)
        self.max_iter = int(max_iter)
        self.temp = max(float(temp), 1e-4)
        self.mu_feat_: Optional[np.ndarray] = None
        self.sd_feat_: Optional[np.ndarray] = None
        self.centroids_: Optional[np.ndarray] = None

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X_c = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0)
        if fit or self.mu_feat_ is None or self.sd_feat_ is None:
            self.mu_feat_ = np.mean(X_c, axis=0)
            self.sd_feat_ = np.maximum(np.std(X_c, axis=0, ddof=1), 1e-6)
        return np.clip((X_c - self.mu_feat_) / self.sd_feat_, -6.0, 6.0)

    def _viterbi_train(self, Z: np.ndarray, C: np.ndarray) -> np.ndarray:
        T, _ = Z.shape
        K = C.shape[0]
        diff = Z[:, None, :] - C[None, :, :]
        loss = np.mean(diff * diff, axis=2)

        dp = np.zeros((T, K), dtype=np.float64)
        back = np.zeros((T, K), dtype=np.int64)
        dp[0] = loss[0]
        lam = self.jump_penalty
        for t in range(1, T):
            for k in range(K):
                costs = dp[t - 1] + lam
                costs[k] -= lam
                best_j = int(np.argmin(costs))
                dp[t, k] = loss[t, k] + costs[best_j]
                back[t, k] = best_j
            dp[t] -= np.min(dp[t])

        states = np.zeros(T, dtype=np.int64)
        states[-1] = int(np.argmin(dp[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = back[t + 1, states[t + 1]]
        return states

    def fit(self, X_train: np.ndarray, ret_train: np.ndarray) -> "CausalJumpModel":
        """Learns ordered regime centroids strictly on training data (0=Bear, 1=Chop, 2=Trend)."""
        Z = self._standardize(X_train, fit=True)
        T, D = Z.shape
        K = self.n_states
        r = np.nan_to_num(np.asarray(ret_train, dtype=np.float64), nan=0.0)

        order_idx = np.argsort(r)
        C = np.zeros((K, D), dtype=np.float64)
        for k in range(K):
            lo = int(k * T / K)
            hi = max(lo + 1, int((k + 1) * T / K))
            C[k] = np.mean(Z[order_idx[lo:hi]], axis=0)

        prev_states = np.full(T, -1, dtype=np.int64)
        for _ in range(self.max_iter):
            states = self._viterbi_train(Z, C)
            if np.array_equal(states, prev_states):
                break
            prev_states = states
            for k in range(K):
                mask = states == k
                if np.any(mask):
                    C[k] = np.mean(Z[mask], axis=0)

        final_states = self._viterbi_train(Z, C)
        state_ret = [float(np.mean(r[final_states == k])) if np.any(final_states == k) else 0.0 for k in range(K)]
        perm = np.argsort(state_ret)
        self.centroids_ = C[perm].copy()
        return self

    def predict_causal_online(self, X_stream: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly forward-only dynamic programming (ZERO backward smoothing / ZERO look-ahead)."""
        if self.centroids_ is None:
            raise RuntimeError("CausalJumpModel must be fitted before predict_causal_online.")
        Z = self._standardize(X_stream, fit=False)
        T = len(Z)
        K = self.n_states
        diff = Z[:, None, :] - self.centroids_[None, :, :]
        loss = np.mean(diff * diff, axis=2)

        probs = np.zeros((T, K), dtype=np.float64)
        states = np.zeros(T, dtype=np.int64)
        v_prev = np.zeros(K, dtype=np.float64)
        lam = self.jump_penalty

        for t in range(T):
            if t == 0:
                v_curr = loss[0].copy()
            else:
                v_curr = np.empty(K, dtype=np.float64)
                for k in range(K):
                    cand = v_prev + lam
                    cand[k] -= lam
                    v_curr[k] = loss[t, k] + float(np.min(cand))
            v_curr -= float(np.min(v_curr))
            logits = -v_curr / self.temp
            logits -= float(np.max(logits))
            ex = np.exp(logits)
            probs[t] = ex / max(float(np.sum(ex)), 1e-12)
            states[t] = int(np.argmin(v_curr))
            v_prev = v_curr

        return probs, states
