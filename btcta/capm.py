"""Time-varying risk premium (Section 5.2.1 / 5.2.4).

The paper estimates a VAR-BEKK-MGARCH(1,1) system for the conditional beta. That model is heavy
to fit; here the conditional covariance comes from an EWMA (RiskMetrics) filter, which is the
standard lightweight stand-in: beta_t = Cov_t(R_i, R_m) / Var_t(R_m).
"""
from __future__ import annotations
import pandas as pd


def dynamic_beta(asset: pd.Series, market: pd.Series, lam: float = 0.94) -> pd.Series:
    df = pd.concat([asset, market], axis=1, keys=["a", "m"]).dropna()
    a, m = df["a"], df["m"]
    cov = (a * m).ewm(alpha=1 - lam, adjust=False).mean() - a.ewm(alpha=1 - lam, adjust=False).mean() * m.ewm(alpha=1 - lam, adjust=False).mean()
    var = (m**2).ewm(alpha=1 - lam, adjust=False).mean() - m.ewm(alpha=1 - lam, adjust=False).mean() ** 2
    return (cov / var).rename("beta")


def equilibrium_returns(asset: pd.Series, market: pd.Series, rf: pd.Series | float = 0.0,
                        lam: float = 0.94) -> pd.Series:
    """Eqn (4): E_t[R_i] = rf + beta_{t-1} (R_m - rf). Beta is lagged a day so it only uses past data.

    `rf` is a daily risk-free rate (series or constant). Returns are aligned on the common index.
    """
    beta = dynamic_beta(asset, market, lam).shift(1)
    rf_s = rf if isinstance(rf, pd.Series) else pd.Series(rf, index=beta.index)
    rf_s = rf_s.reindex(beta.index).ffill().fillna(0.0)
    mkt = market.reindex(beta.index)
    return (rf_s + beta * (mkt - rf_s)).rename("expected").dropna()


def abnormal_returns(asset: pd.Series, market: pd.Series, rf: pd.Series | float = 0.0,
                     lam: float = 0.94) -> pd.Series:
    """Actual minus equilibrium return: the part of TA profit *not* explained by risk premium."""
    eq = equilibrium_returns(asset, market, rf, lam)
    return (asset.reindex(eq.index) - eq).rename("abnormal")
