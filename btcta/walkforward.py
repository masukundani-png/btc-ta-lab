"""Walk-forward (out-of-sample) evaluation.

For each fold: pick the best rule(s) using ONLY the training window, then trade them on the next,
unseen test window. Test windows are chained into one out-of-sample return stream, so the result is
what a trader who re-optimised on a schedule would actually have earned, with costs at every switch.
Rule positions themselves are causal (they use only past prices), so computing them once is safe.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import backtest


def _score(r: pd.Series, metric: str) -> float:
    if metric == "total_return":
        return float((1 + r).prod() - 1)
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(365)) if sd > 0 else -np.inf  # sharpe


def walk_forward(ret: pd.Series, positions: pd.DataFrame, train: int = 730, test: int = 90,
                 top_k: int = 1, metric: str = "sharpe", cost_bps: float = 10.0,
                 long_only: bool = False, expanding: bool = False) -> dict:
    """Run the walk-forward. `top_k` rules (equal-weight positions) are chosen in each fold."""
    if metric not in ("sharpe", "total_return"):
        raise ValueError("metric must be 'sharpe' or 'total_return'")
    pos = positions.reindex(ret.index).fillna(0)
    n = len(ret)
    if n < train + test:
        raise ValueError(f"Need at least train+test={train + test} days of returns, have {n}")
    # per-rule daily returns, costs included, for in-sample scoring
    rule_ret = pd.DataFrame({c: backtest.strategy_returns(ret, pos[c], cost_bps, long_only) for c in pos.columns})
    oos_pos, folds = [], []
    for t0 in range(train, n - test + 1, test):
        lo = 0 if expanding else t0 - train
        tr = slice(lo, t0)
        scores = rule_ret.iloc[tr].apply(lambda s: _score(s, metric))
        chosen = list(scores.sort_values(ascending=False).index[:top_k])
        w = pos[chosen].iloc[t0:t0 + test].mean(axis=1)
        oos_pos.append(w)
        te = ret.index[t0:t0 + test]
        folds.append({"train_start": ret.index[lo], "train_end": ret.index[t0 - 1],
                      "test_start": te[0], "test_end": te[-1], "chosen": ",".join(chosen),
                      f"is_{metric}": float(scores[chosen].mean()),
                      f"oos_{metric}": _score(backtest.strategy_returns(ret.loc[te], w, cost_bps, long_only), metric)})
    oos_pos = pd.concat(oos_pos)
    oos_idx = oos_pos.index
    oos_ret = backtest.strategy_returns(ret.loc[oos_idx], oos_pos, cost_bps, long_only).rename("walk-forward")
    folds = pd.DataFrame(folds)
    # same-period benchmarks
    bh = np.expm1(ret.loc[oos_idx])
    ens = backtest.strategy_returns(ret.loc[oos_idx], pos.loc[oos_idx].mean(axis=1), cost_bps, long_only)
    cmp_ = pd.DataFrame({"buy&hold": backtest.metrics(bh), "walk-forward": backtest.metrics(oos_ret),
                         "ensemble (no selection)": backtest.metrics(ens)}).T
    is_s, oos_s = folds[f"is_{metric}"].mean(), folds[f"oos_{metric}"].mean()
    return {"oos_returns": oos_ret, "folds": folds, "comparison": cmp_,
            "curves": pd.DataFrame({"buy&hold": (1 + bh).cumprod(), "walk-forward": (1 + oos_ret).cumprod(),
                                    "ensemble": (1 + ens).cumprod()}),
            "summary": {"folds": len(folds), "oos_days": len(oos_idx), f"mean_is_{metric}": float(is_s),
                        f"mean_oos_{metric}": float(oos_s),
                        "share_folds_oos_positive": float((folds[f"oos_{metric}"] > 0).mean()),
                        "distinct_rules_chosen": int(folds["chosen"].nunique())}}
