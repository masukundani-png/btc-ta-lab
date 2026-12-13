"""Fixed moving-average (FMA) trading rules, Section 5.1 of the paper (Brock et al. 1992)."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import numpy as np
import pandas as pd

HOLD_DAYS = 10  # paper: positions held ten days after a signal


@dataclass(frozen=True)
class Rule:
    short: int
    long: int
    band: float  # 0.0 or 0.01

    @property
    def label(self) -> str:
        return f"({self.short},{self.long},{int(round(self.band * 100))})"


def paper_rules() -> list[Rule]:
    """The 24 rules of Table A1: short {1,2,5} x long {20,50,150,200} x band {0,1%}."""
    return [Rule(s, l, b) for l, s, b in product((20, 50, 150, 200), (1, 2, 5), (0.0, 0.01))]


def raw_signal(prices: pd.Series, rule: Rule) -> pd.Series:
    """+1 buy / -1 sell / 0 neutral, from information at the close of day t."""
    short = prices.rolling(rule.short).mean()
    long_ = prices.rolling(rule.long).mean()
    sig = pd.Series(0, index=prices.index, dtype=int)
    sig[short > long_ * (1 + rule.band)] = 1
    sig[short < long_ * (1 - rule.band)] = -1
    sig[long_.isna()] = 0
    return sig


def fma_position(prices: pd.Series, rule: Rule, hold: int = HOLD_DAYS) -> pd.Series:
    """Position held *during* day t (decided at close t-1, so no look-ahead).

    A buy/sell signal opens a position held for `hold` days; signals during the
    holding window are ignored (the FMA convention, unlike variable MA rules).
    """
    sig = raw_signal(prices, rule).to_numpy()
    n = len(sig)
    pos_decided = np.zeros(n, dtype=int)  # position decided at close of t, effective t+1..t+hold
    t = 0
    while t < n:
        if sig[t] != 0:
            pos_decided[t + 1:t + 1 + hold] = sig[t]  # slice is clipped at n
            t += hold  # may re-enter at the close of the last held day
        else:
            t += 1
    return pd.Series(pos_decided, index=prices.index, name=rule.label)


def all_positions(prices: pd.Series, rules: list[Rule] | None = None) -> pd.DataFrame:
    rules = rules or paper_rules()
    return pd.concat([fma_position(prices, r) for r in rules], axis=1)


def current_signals(prices: pd.Series, rules: list[Rule] | None = None) -> pd.DataFrame:
    """What each rule says right now: raw signal at the last close, and the position it implies."""
    rules = rules or paper_rules()
    rows = []
    for r in rules:
        raw = int(raw_signal(prices, r).iloc[-1])
        rows.append({"rule": r.label, "signal": {1: "BUY", -1: "SELL", 0: "NEUTRAL"}[raw]})
    df = pd.DataFrame(rows)
    votes = df.signal.map({"BUY": 1, "SELL": -1, "NEUTRAL": 0})
    df.attrs["consensus"] = float(votes.mean())
    return df
