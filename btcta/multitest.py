"""Multiple-testing / data-snooping correction across the 24 rules.

Testing 24 rules at 5% yields ~1 false "significant" rule by luck alone. Two layers:

1. Analytic p-value adjustments on the Kho spread tests: Bonferroni, Holm (both control family-wise
   error) and Benjamini-Hochberg (controls false discovery rate).
2. Bootstrap data-snooping tests on after-cost strategy returns: White's (2000) Reality Check
   ("does the BEST rule beat the benchmark?") and the Romano-Wolf (2005) stepdown ("WHICH rules do?").
   A stationary bootstrap keeps the autocorrelation/volatility clustering and respects that the 24
   rules are highly correlated, so it is less conservative than Bonferroni.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from . import backtest


def adjust_pvalues(p: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """Raw, Bonferroni, Holm and BH-FDR adjusted p-values plus reject flags at `alpha`."""
    p = p.astype(float)
    out = pd.DataFrame({"p_raw": p})
    for name, method in (("bonferroni", "bonferroni"), ("holm", "holm"), ("bh_fdr", "fdr_bh")):
        rej, padj, _, _ = multipletests(p.fillna(1.0).values, alpha=alpha, method=method)
        out[f"p_{name}"] = padj
        out[f"reject_{name}"] = rej
    out["reject_raw"] = p < alpha
    return out


def _stationary_bootstrap_idx(n: int, B: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """(B, n) index matrix of a Politis-Romano stationary bootstrap."""
    restart = rng.random((B, n)) < 1.0 / mean_block
    restart[:, 0] = True
    start = rng.integers(0, n, size=(B, n))
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = start[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], start[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def romano_wolf(d: pd.DataFrame, B: int = 1000, mean_block: int = 10, seed: int = 0) -> pd.DataFrame:
    """Reality Check and Romano-Wolf stepdown adjusted p-values for H0_k: E[d_k] <= 0.

    `d` holds one column per rule: daily performance of the rule *relative to the benchmark*.
    Returns per-rule observed t, `p_rw` (stepdown, familywise) and `p_rc` (single-step Reality Check).
    """
    X = d.dropna().to_numpy()
    n, K = X.shape
    mu, sd = X.mean(0), X.std(0, ddof=1)
    sd[sd == 0] = np.inf
    t_obs = np.sqrt(n) * mu / sd
    rng = np.random.default_rng(seed)
    idx = _stationary_bootstrap_idx(n, B, mean_block, rng)
    # (B, K) centred bootstrap statistics
    t_star = np.sqrt(n) * (X[idx].mean(axis=1) - mu) / sd
    order = np.argsort(-t_obs)
    p_rw = np.empty(K)
    running = 0.0
    for j, k in enumerate(order):
        remaining = order[j:]
        p = (t_star[:, remaining].max(axis=1) >= t_obs[k]).mean()
        running = max(running, p)  # enforce monotonicity
        p_rw[k] = running
    p_rc = float((t_star.max(axis=1) >= t_obs.max()).mean())
    return pd.DataFrame({"t_obs": t_obs, "p_rw": p_rw, "p_rc_best": np.where(np.arange(K) == order[0], p_rc, np.nan)},
                        index=d.columns)


def correct_rules(ret: pd.Series, positions: pd.DataFrame, tests: pd.DataFrame, cost_bps: float = 10.0,
                  long_only: bool = False, benchmark: str = "buyhold", alpha: float = 0.05,
                  B: int = 1000, seed: int = 0) -> dict:
    """Full correction table. `benchmark`: 'buyhold' (paper's H1: beat buy-and-hold) or 'zero'."""
    if benchmark not in ("buyhold", "zero"):
        raise ValueError("benchmark must be 'buyhold' or 'zero'")
    # one-sided: kho spread p only counts evidence that buys beat sells
    p_one = np.where(tests["kho_a1"] > 0, tests["kho_p"] / 2, 1 - tests["kho_p"] / 2)
    analytic = adjust_pvalues(pd.Series(p_one, index=tests.index), alpha)
    rr = pd.DataFrame({c: backtest.strategy_returns(ret, positions[c], cost_bps, long_only) for c in positions.columns})
    d = rr.sub(np.expm1(ret), axis=0) if benchmark == "buyhold" else rr
    rw = romano_wolf(d, B=B, seed=seed)
    table = analytic.join(rw)
    table["reject_rw"] = table["p_rw"] < alpha
    table["mean_daily_vs_bench"] = d.mean()
    summary = {"alpha": alpha, "benchmark": benchmark, "rules": len(table),
               "n_raw": int(table.reject_raw.sum()), "n_bonferroni": int(table.reject_bonferroni.sum()),
               "n_holm": int(table.reject_holm.sum()), "n_bh_fdr": int(table.reject_bh_fdr.sum()),
               "n_romano_wolf": int(table.reject_rw.sum()),
               "reality_check_p_best_rule": float(table["p_rc_best"].dropna().iloc[0]),
               "best_rule": str(table["t_obs"].idxmax())}
    return {"table": table.sort_values("p_rw"), "summary": summary}
