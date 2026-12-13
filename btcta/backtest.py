"""Cost-aware backtest of the FMA rules, plus an equal-weight ensemble of all rules."""
from __future__ import annotations
import numpy as np
import pandas as pd


def strategy_returns(ret: pd.Series, pos: pd.Series, cost_bps: float = 10.0, long_only: bool = False) -> pd.Series:
    """Daily simple return of a position series (position already lagged: no look-ahead)."""
    p = pos.reindex(ret.index).fillna(0).astype(float)
    if long_only:
        p = p.clip(lower=0)
    simple = np.expm1(ret)
    turnover = p.diff().abs().fillna(p.abs())
    return (p * simple - turnover * cost_bps / 1e4).rename("strategy")


def metrics(r: pd.Series, periods: int = 365) -> dict:
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    vol = r.std() * np.sqrt(periods)
    ann = eq.iloc[-1] ** (periods / len(r)) - 1
    return {"total_return": eq.iloc[-1] - 1, "ann_return": ann, "ann_vol": vol,
            "sharpe": ann / vol if vol > 0 else np.nan, "max_drawdown": dd.min()}


def compare(ret: pd.Series, positions: pd.DataFrame, cost_bps: float = 10.0, long_only: bool = False) -> pd.DataFrame:
    """Metrics for buy-and-hold, each rule, and the equal-weight ensemble of all rules."""
    rows = {"buy&hold": metrics(np.expm1(ret))}
    for c in positions.columns:
        rows[c] = metrics(strategy_returns(ret, positions[c], cost_bps, long_only))
    ens = positions.mean(axis=1)
    rows["ENSEMBLE"] = metrics(strategy_returns(ret, ens, cost_bps, long_only))
    return pd.DataFrame(rows).T


def equity_curves(ret: pd.Series, positions: pd.DataFrame, cost_bps: float = 10.0, long_only: bool = False) -> pd.DataFrame:
    ens = strategy_returns(ret, positions.mean(axis=1), cost_bps, long_only)
    return pd.DataFrame({"buy&hold": (1 + np.expm1(ret)).cumprod(), "ensemble": (1 + ens).cumprod()})
