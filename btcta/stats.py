"""Profitability tests from Section 5.2 of the paper: BBL mean-difference, Kho mean-spread, momentum."""
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm

NW_LAGS = 10  # Newey-West lag, matching the 10-day holding period


def _stars(t: float) -> str:
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.96 else "*" if a > 1.645 else ""


def bbl_test(ret: pd.Series, pos: pd.Series) -> dict:
    """Brock-Lakonishok-LeBaron test, Eqn (7): t = (mu_x - mu) / sqrt(s2 (1/N + 1/N_x)).

    mu / s2 are the unconditional (all-days) mean and variance, as in Brock et al. (1992).
    """
    pos = pos.reindex(ret.index).fillna(0)
    mu, s2, n = ret.mean(), ret.var(ddof=1), len(ret)
    out: dict = {"N": n}
    for name, mask in (("buy", pos == 1), ("sell", pos == -1), ("neutral", pos == 0)):
        x = ret[mask]
        nx = len(x)
        out[f"N_{name}"] = nx
        out[f"mean_{name}"] = x.mean() if nx else np.nan
        out[f"frac_pos_{name}"] = (x > 0).mean() if nx else np.nan
        out[f"t_{name}"] = (x.mean() - mu) / np.sqrt(s2 * (1 / n + 1 / nx)) if nx > 1 else np.nan
    nb, ns = out["N_buy"], out["N_sell"]
    out["t_buy_minus_sell"] = ((out["mean_buy"] - out["mean_sell"]) /
                               np.sqrt(s2 * (1 / nb + 1 / ns))) if nb > 1 and ns > 1 else np.nan
    return out


def kho_spread_test(ret: pd.Series, pos: pd.Series, lags: int = NW_LAGS) -> dict:
    """Kho mean-spread test, Eqn (8): R_t = a0 + a1 X_{t-1} + e, X = buy dummy - sell dummy.

    `pos` is already lagged one day (decided at t-1). a1 > 0 means buy days beat sell days.
    Newey-West robust standard errors. H0 (H2): a1 = 0.
    """
    x = pos.reindex(ret.index).fillna(0).astype(float)
    if x.nunique() < 2:
        return {"a1": np.nan, "t": np.nan, "p": np.nan, "r2": np.nan}
    m = sm.OLS(ret.values, sm.add_constant(x.values)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"a1": m.params[1], "t": m.tvalues[1], "p": m.pvalues[1], "r2": m.rsquared}


def momentum_test(ret: pd.Series, pos: pd.Series, lags: int = NW_LAGS) -> dict:
    """Momentum / consistency check in the spirit of Eqn (9): regress returns on lagged buy & sell dummies.

    Significant positive buy coefficient and negative sell coefficient => signals line up with
    subsequent price moves (H3 rejected).
    """
    p = pos.reindex(ret.index).fillna(0)
    X = pd.DataFrame({"buy": (p == 1).astype(float), "sell": (p == -1).astype(float)}, index=ret.index)
    if X.buy.sum() < 2 or X.sell.sum() < 2:
        return {"b_buy": np.nan, "t_buy": np.nan, "b_sell": np.nan, "t_sell": np.nan}
    m = sm.OLS(ret.values, sm.add_constant(X.values)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"b_buy": m.params[1], "t_buy": m.tvalues[1], "b_sell": m.params[2], "t_sell": m.tvalues[2]}


def run_all_tests(ret: pd.Series, positions: pd.DataFrame) -> pd.DataFrame:
    """One row per rule with BBL, Kho and momentum results."""
    rows = []
    for label in positions.columns:
        pos = positions[label]
        r = {"rule": label}
        r.update(bbl_test(ret, pos))
        k = kho_spread_test(ret, pos)
        r.update({f"kho_{a}": v for a, v in k.items()})
        r.update(momentum_test(ret, pos))
        rows.append(r)
    df = pd.DataFrame(rows).set_index("rule")
    df["kho_sig"] = df["kho_t"].map(lambda t: _stars(t) if pd.notna(t) else "")
    return df


def summarize(tests: pd.DataFrame) -> dict:
    """Headline numbers, paper-style (share of rules significant at 5%)."""
    return {
        "rules": int(len(tests)),
        "share_buy_beats_bh_5pct": float((tests["t_buy"] > 1.96).mean()),
        "share_sell_below_bh_5pct": float((tests["t_sell"] < -1.96).mean()),
        "share_spread_significant_5pct": float((tests["kho_t"].abs() > 1.96).mean()),
        "share_spread_positive": float((tests["kho_a1"] > 0).mean()),
        "avg_daily_buy": float(tests["mean_buy"].mean()),
        "avg_daily_sell": float(tests["mean_sell"].mean()),
        "avg_daily_neutral": float(tests["mean_neutral"].mean()),
    }
