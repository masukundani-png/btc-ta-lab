# btc-ta-lab

**Portfolio write-up:** https://masukundani-png.github.io/projects.html (see *Bitcoin trading-rule lab*)

A practical toolkit built from *Masuku & Gopane (2022), "Technical trading rules' profitability and dynamic risk premiums of cryptocurrency exchange rates", JCMS 6(1)*.
Point it at any Bitcoin price series (BTC/AUD, BTC/EUR, BTC/JPY, BTC/ZAR, BTC/USD…) and it answers the paper's question — **do moving-average rules beat buy-and-hold, and does that survive risk adjustment?** — then tells you what the rules say *today*.

## Install & run
```bash
pip install -e ".[dev]"
btcta run --demo --out report.html                       # synthetic data, to see the output
btcta run --symbol BTC-AUD --market-symbol URTH --fetch-rf --out aud.html   # LIVE: prices, MSCI-World proxy, T-bill rate
btcta signals --symbol BTC-ZAR                           # live signals, no files needed
btcta run --prices BTC-AUD.csv --out aud.html            # your data (Date + Close columns, e.g. Yahoo export)
btcta run --prices BTC-AUD.csv --market MSCI.csv --rf 0.04 --cost-bps 20 --out aud_risk.html
btcta signals --prices BTC-AUD.csv                       # today's buy/sell/neutral for all 24 rules
btcta run --prices BTC-AUD.csv --wf-train 730 --wf-test 90 --wf-top-k 3   # tune walk-forward
pytest                                                   # 31 tests
```

## What is implemented (paper section → code)
| Paper | Module |
|---|---|
| §5 Eqn 1 log returns | `data.log_returns` |
| §5.1 24 FMA rules (short {1,2,5} × long {20,50,150,200} × band {0,1%}), 10-day hold | `rules.py` |
| §5.2.2 BBL mean-difference test (Eqn 7) | `stats.bbl_test` |
| §5.2.3 Kho buy–sell spread, Newey–West SEs (Eqn 8) | `stats.kho_spread_test` |
| §5.2.5 momentum / consistency check (Eqn 9, simplified) | `stats.momentum_test` |
| §5.2.1/5.2.4 dynamic CAPM equilibrium returns, risk-premium adjustment | `capm.py` + `--market` |
| *New (not in paper):* **scheduled consensus-flip alerts** (`alerts.py`), **live price fetching** (`data.fetch_prices`), **Streamlit dashboard** (`app.py`), **multiple-testing correction** (`multitest.py`), **walk-forward out-of-sample test** (`walkforward.py`), cost-aware backtest, ensemble of all rules, live signals, HTML report | `backtest.py`, `report.py`, `cli.py` |

## Alerts when the consensus flips
```bash
btcta alert --symbol BTC-AUD BTC-ZAR --dry-run                       # see what it would do, sends/saves nothing
export BTCTA_WEBHOOK='https://hooks.slack.com/services/...'          # keep the URL out of shell history/crontab
btcta alert --symbol BTC-AUD BTC-EUR BTC-JPY BTC-ZAR                 # Slack by default; --webhook-format discord|json
btcta alert --symbol BTC-AUD --email-to me@example.com               # needs SMTP_HOST/PORT/USER/PASSWORD/FROM env vars
```
Each run computes the consensus (mean of the 24 rule signals), maps it to BULLISH / NEUTRAL / BEARISH and compares with the regime stored last time; it notifies **only on a change**, naming how many rules flipped. Details that matter:
- **Hysteresis:** enter a regime at |score| ≥ 0.25 (`--enter`), leave it only below 0.10 (`--exit`), so a score hovering at a threshold doesn't spam you.
- **Completed candles only:** today's still-forming UTC candle is dropped, so intraday noise can't trigger a flip.
- **First run** just records a baseline (`--notify-initial` to get a message anyway).
- **Failure-safe:** if delivery fails, the old state is kept and exit code is 1, so the flip is retried next run. A failed fetch for one pair doesn't stop the others. State writes are atomic.
- **State** is `~/.cache/btcta/alert_state.json` (`--state` to change); it must persist between runs.
- Webhooks must be `https://`. Schedules: `deploy/crontab.example` (daily 00:15 UTC) and `.github/workflows/btcta-alert.yml` (daily on GitHub, opens an issue on a flip).

### Running the alerts on GitHub (enabled in this repo, no secrets)
`.github/workflows/btcta-alert.yml` runs daily at 00:15 UTC for BTC-AUD/EUR/JPY/ZAR. When a pair's regime flips it **opens a GitHub issue** (label `consensus-flip`) using the built-in `GITHUB_TOKEN`, so you get GitHub's normal notification; nothing private is stored, which makes it safe for a public repo. The first run records a baseline. To test: Actions → *btcta-alert* → Run workflow (dry run is on by default). If opening the issue fails, state isn't saved and the flip is retried next run.

Notes: GitHub pauses scheduled workflows after 60 days without repo activity (re-enable in the Actions tab); Actions caches expire after 7 days unused (daily runs keep it alive, otherwise you just get a fresh baseline). Slack/Discord/email delivery still works from your own machine or cron via `--webhook` / `--email-to`.

## Live data
`--symbol` fetches daily closes from Yahoo Finance's public chart endpoint (stdlib only, no API key): `BTC-USD`, `BTC-AUD`, `BTC-EUR`, `BTC-JPY` directly, and `BTC-ZAR` derived as BTC-USD × the USD/ZAR rate (`ZAR=X`; Yahoo has no direct BTC-ZAR, FX is forward-filled over weekends). `--market-symbol URTH` (iShares MSCI World ETF, a tradable proxy for the paper's MSCI index) and `--fetch-rf` (13-week T-bill `^IRX`) feed the risk-premium adjustment. Responses are cached in `~/.cache/btcta` for 6h (override with `BTCTA_CACHE`); if the network fails a stale cache is used with a warning, otherwise you get a clear error. Yahoo's endpoint is unofficial and can change or rate-limit; the parsing is isolated in `parse_yahoo_chart` so it's easy to fix. Yahoo's BTC history starts ~2014 and differs from the paper's IRESS/Bitcoincharts feeds, so numbers won't match the paper exactly.

## Dashboard
```bash
pip install -e ".[app]"
streamlit run btcta/app.py
```
Sidebar: live Yahoo data (default, with one-click risk adjustment), CSV upload or demo data (plus optional market-index CSV), costs, long-only, walk-forward and bootstrap settings. Tabs: today's signals + price/MA chart, per-rule tests, multiple-testing, walk-forward, backtest, risk-adjusted. Headline tiles show consensus, ensemble vs buy-and-hold Sharpe, and how many rules survive correction. Analysis is cached, so changing a setting only reruns what changed.

## Multiple-testing correction
24 rules at 5% gives ~1 false positive by chance. `btcta run` reports, on Kho spread p-values (one-sided): Bonferroni, Holm (family-wise) and Benjamini-Hochberg (FDR); and, on after-cost strategy-minus-benchmark returns, White's Reality Check p-value for the best rule plus the Romano-Wolf stepdown (stationary bootstrap, mean block 10, correlation-aware). Benchmark is buy-and-hold (paper's H1). `--mt-boot N` sets bootstrap reps (default 1000, 0 skips). Adjusted p-values are never smaller than raw ones; the report shows how many rules survive each method.

## Walk-forward testing
Each fold picks the best rule(s) by in-sample Sharpe (after costs) on the training window only, then trades them on the next unseen window; folds are chained into one out-of-sample series with switching costs. Flags: `--wf-train` (730d), `--wf-test` (90d), `--wf-top-k`, `--wf-expanding`. The report compares walk-forward vs buy & hold vs the unselected ensemble over the same period and shows the in-sample vs out-of-sample Sharpe gap, the key overfitting signal. Tests verify train windows precede test windows and that fold selection is unaffected by future data.

## Deliberate differences from the paper — read these
- **Beta model:** the paper uses VAR-BEKK-MGARCH(1,1). This uses an EWMA (λ=0.94) conditional covariance, lagged one day. Same idea (time-varying beta), much simpler; results will differ somewhat.
- **Momentum test:** regresses returns on lagged buy/sell dummies per rule, rather than the paper's pooled multi-MA regression in Eqn 9.
- **BBL benchmark:** compares to the unconditional mean (Brock et al. 1992). The paper's text says "buy–hold days"; those are nearly the same thing.
- **Signals use prices** for the MAs, and positions are decided at the close of *t−1* (no look-ahead).
- **No data is bundled.** The paper used IRESS and Bitcoincharts; this environment couldn't download either, so `data/demo_btc.csv` and `--demo` are **synthetic**. Don't read anything into demo results.
- 24 rules × 3 tests means many comparisons; some "significant" results will be luck. Treat it as research, not advice.

## Ideas for next steps
Multiple-testing correction (e.g. Hsu et al. / FDR, cited in the paper); a Streamlit front-end; an alert job that emails when the consensus flips.
