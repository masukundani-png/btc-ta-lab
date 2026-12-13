from __future__ import annotations
import argparse
import os
import sys
import pandas as pd
from . import alerts, backtest, capm, data, report, multitest, rules, stats, walkforward


def analyse(prices: pd.Series, market: pd.Series | None = None, rf_annual: float = 0.0,
            cost_bps: float = 10.0, long_only: bool = False, wf_train: int = 730, wf_test: int = 90,
            wf_top_k: int = 1, wf_expanding: bool = False,
            mt_boot: int = 1000):
    ret = data.log_returns(prices)
    pos = rules.all_positions(prices).reindex(ret.index).fillna(0).astype(int)
    tests = stats.run_all_tests(ret, pos)
    summary = stats.summarize(tests)
    summary_risk = None
    if market is not None:
        mret = data.log_returns(market)
        ab = capm.abnormal_returns(ret, mret, rf_annual / 365)
        summary_risk = stats.summarize(stats.run_all_tests(ab, pos.reindex(ab.index)))
    bt = backtest.compare(ret, pos, cost_bps, long_only)
    curves = backtest.equity_curves(ret, pos, cost_bps, long_only)
    wf = None
    if len(ret) >= wf_train + wf_test:
        wf = walkforward.walk_forward(ret, pos, wf_train, wf_test, wf_top_k, "sharpe", cost_bps, long_only, wf_expanding)
    mt = multitest.correct_rules(ret, pos, tests, cost_bps, long_only, B=mt_boot) if mt_boot > 0 else None
    return dict(mt=mt, wf=wf, ret=ret, pos=pos, tests=tests, summary=summary, summary_risk=summary_risk, bt=bt, curves=curves,
                signals=rules.current_signals(prices))


def _load(a) -> tuple[pd.Series, pd.Series | None]:
    if a.demo:
        return data.synthetic_prices(), None
    if getattr(a, "symbol", None):
        try:
            prices = data.fetch_pair(a.symbol, a.start)
            mk = getattr(a, "market_symbol", None)
            market = data.fetch_prices(mk, a.start) if mk else None
            if getattr(a, "fetch_rf", False):
                a.rf = data.fetch_rf(a.start)
                print(f"Risk-free (avg 13-wk T-bill since {a.start}): {a.rf:.2%}")
        except data.FetchError as e:
            sys.exit(f"error: {e}")
        return prices, market
    if not a.prices:
        sys.exit("error: provide --symbol BTC-AUD, --prices FILE.csv or --demo")
    return data.load_prices(a.prices), (data.load_prices(a.market) if a.market else None)


def main(argv=None):  # returns an exit code for `alert`
    p = argparse.ArgumentParser(prog="btcta", description="Test & trade FMA rules on Bitcoin exchange rates")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "signals"):
        s = sub.add_parser(name, help="full analysis + HTML report" if name == "run" else "print today's signals")
        s.add_argument("--prices", help="CSV with date + close columns (e.g. BTC-AUD)")
        s.add_argument("--symbol", help=f"fetch live from Yahoo Finance, e.g. {', '.join(data.PAIRS)}")
        s.add_argument("--start", default="2015-01-01", help="start date for --symbol (default 2015-01-01)")
        s.add_argument("--demo", action="store_true", help="use synthetic data (not real market data)")
        if name == "run":
            s.add_argument("--market", help="CSV of a market index (e.g. MSCI World) to adjust for time-varying risk")
            s.add_argument("--market-symbol", help=f"live market proxy for risk adjustment, e.g. {data.DEFAULT_MARKET} (MSCI World ETF)")
            s.add_argument("--fetch-rf", action="store_true", help="set --rf from the live 13-week T-bill yield")
            s.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate, e.g. 0.04")
            s.add_argument("--cost-bps", type=float, default=10.0, help="one-way trading cost in bps (default 10)")
            s.add_argument("--long-only", action="store_true", help="ignore sell signals instead of shorting")
            s.add_argument("--wf-train", type=int, default=730, help="walk-forward training window, days (default 730)")
            s.add_argument("--wf-test", type=int, default=90, help="walk-forward test window, days (default 90)")
            s.add_argument("--wf-top-k", type=int, default=1, help="rules chosen per fold (default 1)")
            s.add_argument("--wf-expanding", action="store_true", help="expanding instead of rolling training window")
            s.add_argument("--mt-boot", type=int, default=1000, help="bootstrap reps for multiple-testing correction (0 = skip)")
            s.add_argument("--out", default="report.html")
            s.add_argument("--title", default="Bitcoin TA profitability report")
        else:
            s.add_argument("--market", help=argparse.SUPPRESS)
    al = sub.add_parser("alert", help="notify when the rule consensus flips regime (run on a schedule)")
    al.add_argument("--symbol", nargs="+", required=True, help="one or more Yahoo symbols, e.g. BTC-AUD BTC-ZAR")
    al.add_argument("--start", default="2020-01-01", help="history start (needs >= ~200 days; default 2020-01-01)")
    al.add_argument("--enter", type=float, default=0.25, help="|consensus| needed to enter BULLISH/BEARISH")
    al.add_argument("--exit", type=float, default=0.10, help="|consensus| below which a regime ends (hysteresis)")
    al.add_argument("--webhook", default=os.environ.get("BTCTA_WEBHOOK"), help="https webhook URL (or env BTCTA_WEBHOOK)")
    al.add_argument("--webhook-format", choices=["slack", "discord", "json"], default="slack")
    al.add_argument("--email-to", help="recipient; needs SMTP_HOST/SMTP_PORT/SMTP_USER/SMTP_PASSWORD/SMTP_FROM env vars")
    al.add_argument("--github-issue", action="store_true",
                    help="open a GitHub issue per flip (uses GITHUB_REPOSITORY + GITHUB_TOKEN; no extra secret in Actions)")
    al.add_argument("--state", default=alerts.STATE_FILE, help="state file (persist this between runs!)")
    al.add_argument("--notify-initial", action="store_true", help="also notify on the first run (no previous state)")
    al.add_argument("--dry-run", action="store_true", help="print only: no notifications, state not saved")
    a = p.parse_args(argv)
    if a.cmd == "alert":
        return _alert(a)
    prices, market = _load(a)
    if a.cmd == "signals":
        sig = rules.current_signals(prices)
        print(f"As of {prices.index[-1]:%Y-%m-%d}  close={prices.iloc[-1]:,.2f}")
        print(sig.to_string(index=False))
        print(f"\nConsensus: {sig.attrs['consensus']:+.2f}  (+1 all buy, -1 all sell)")
        return
    res = analyse(prices, market, a.rf, a.cost_bps, a.long_only, a.wf_train, a.wf_test, a.wf_top_k, a.wf_expanding, a.mt_boot)
    html_doc = report.build_report(a.title, res["summary"], res["tests"], res["bt"], res["curves"], res["signals"],
                                   res["summary_risk"], res["wf"], res["mt"], dict(n_days=len(prices), start=str(prices.index[0].date()),
                                   end=str(prices.index[-1].date()), cost_bps=a.cost_bps, long_only=a.long_only,
                                   risk_adjusted=market is not None, demo=a.demo))
    open(a.out, "w").write(html_doc)
    print(f"Wrote {a.out}")
    for k, v in res["summary"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(res["bt"].loc[["buy&hold", "ENSEMBLE"]].round(3).to_string())
    if res["mt"]:
        print("\nMultiple-testing correction (alpha=5%, one-sided, vs buy&hold):")
        for k, v in res["mt"]["summary"].items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    if res["wf"]:
        print("\nWalk-forward (out-of-sample only):")
        for k, v in res["wf"]["summary"].items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
        print(res["wf"]["comparison"].round(3).to_string())
    else:
        print(f"\nWalk-forward skipped: need >= {a.wf_train + a.wf_test} days of returns")


def _alert(a) -> int:
    state, failures, sent = alerts.load_state(a.state), 0, 0
    for sym in a.symbol:
        try:
            prices = alerts.completed_days_only(data.fetch_pair(sym, a.start))
            if len(prices) < 210:
                raise data.FetchError(f"only {len(prices)} completed days for {sym}; need >= 210")
            ev, new = alerts.evaluate(sym, prices, state.get(sym), a.enter, a.exit)
        except data.FetchError as e:
            print(f"[{sym}] ERROR: {e}", file=sys.stderr)
            failures += 1
            continue
        first = sym not in state
        print(f"[{sym}] {new['date']} consensus {new['consensus']:+.2f} regime {new['regime']}" + (" (first run)" if first else ""))
        if ev is None and first and a.notify_initial:
            ev = {"name": sym, "from": "(none)", "to": new["regime"], "consensus": new["consensus"], "prev_consensus": 0.0,
                  "date": new["date"], "close": new["close"], "rules_changed": [],
                  "buys": sum(v == "BUY" for v in new["signals"].values()), "sells": sum(v == "SELL" for v in new["signals"].values())}
        delivered = ev is None
        if ev is not None:
            msg = alerts.format_message(ev)
            print(msg)
            if a.dry_run:
                delivered = True
            else:
                delivered = False
                try:
                    if a.webhook:
                        alerts.send_webhook(a.webhook, msg, a.webhook_format); delivered = True
                    if a.email_to:
                        alerts.send_email(a.email_to, f"[btcta] {sym} consensus -> {ev['to']}", msg); delivered = True
                    if a.github_issue:
                        url = alerts.send_github_issue(os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GITHUB_TOKEN", ""),
                                                       msg.splitlines()[0], msg)
                        print(f"[{sym}] opened {url}"); delivered = True
                    if not a.webhook and not a.email_to and not a.github_issue:
                        delivered = True  # stdout is the channel
                    sent += delivered
                except Exception as e:  # keep the OLD state so the flip is retried next run
                    print(f"[{sym}] notification failed: {e}", file=sys.stderr)
                    failures += 1
        if delivered and not a.dry_run:
            state[sym] = new
    if not a.dry_run:
        alerts.save_state(state, a.state)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main() or 0)
