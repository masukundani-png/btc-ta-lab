import numpy as np
import pandas as pd
import pytest
from btcta import backtest, capm, cli, data, rules, stats


def test_24_rules_match_table_a1():
    rs = rules.paper_rules()
    assert len(rs) == 24 and len({r.label for r in rs}) == 24
    assert {r.long for r in rs} == {20, 50, 150, 200} and {r.short for r in rs} == {1, 2, 5}


def test_uptrend_buys_downtrend_sells():
    up = pd.Series(np.linspace(100, 200, 300), index=pd.date_range("2020", periods=300))
    r = rules.Rule(1, 20, 0.0)
    assert rules.raw_signal(up, r).iloc[-1] == 1
    assert rules.raw_signal(up[::-1].set_axis(up.index), r).iloc[-1] == -1


def test_band_suppresses_signal():
    p = pd.Series([100.0] * 30 + [100.5], index=pd.date_range("2020", periods=31))
    assert rules.raw_signal(p, rules.Rule(1, 20, 0.0)).iloc[-1] == 1
    assert rules.raw_signal(p, rules.Rule(1, 20, 0.01)).iloc[-1] == 0


def test_hold_period_no_lookahead_and_length():
    p = data.synthetic_prices(400)
    r = rules.Rule(1, 20, 0.0)
    sig = rules.raw_signal(p, r)
    pos = rules.fma_position(p, r)
    first = sig[sig != 0].index[0]
    i = p.index.get_loc(first)
    assert pos.iloc[:i + 1].eq(0).all()          # nothing before/at the signal day close
    assert (pos.iloc[i + 1:i + 11] == sig.iloc[i]).all()  # held for exactly 10 days


def test_bbl_matches_manual():
    ret = pd.Series([0.01, 0.02, -0.01, -0.02, 0.0, 0.0], index=pd.RangeIndex(6))
    pos = pd.Series([1, 1, -1, -1, 0, 0])
    out = stats.bbl_test(ret, pos)
    mu, s2, n = ret.mean(), ret.var(ddof=1), 6
    assert out["t_buy"] == pytest.approx((0.015 - mu) / np.sqrt(s2 * (1 / n + 1 / 2)))
    assert out["mean_sell"] == pytest.approx(-0.015)


def test_kho_detects_planted_edge():
    rng = np.random.default_rng(0)
    pos = pd.Series(rng.choice([-1, 0, 1], 3000))
    ret = pd.Series(0.004 * pos + rng.normal(0, 0.02, 3000))
    k = stats.kho_spread_test(ret, pos)
    assert k["a1"] == pytest.approx(0.004, abs=0.002) and k["t"] > 3


def test_kho_no_edge_not_significant():
    rng = np.random.default_rng(1)
    pos = pd.Series(rng.choice([-1, 0, 1], 3000))
    ret = pd.Series(rng.normal(0, 0.02, 3000))
    assert abs(stats.kho_spread_test(ret, pos)["t"]) < 3


def test_dynamic_beta_recovers_true_beta():
    rng = np.random.default_rng(2)
    m = pd.Series(rng.normal(0, 0.01, 2000), index=pd.date_range("2018", periods=2000))
    a = 1.5 * m + pd.Series(rng.normal(0, 0.005, 2000), index=m.index)
    assert capm.dynamic_beta(a, m).iloc[-500:].mean() == pytest.approx(1.5, abs=0.15)


def test_costs_reduce_returns_and_no_costs_equals_position_return():
    ret = pd.Series([0.01, -0.01, 0.02], index=pd.date_range("2020", periods=3))
    pos = pd.Series([1, 1, -1], index=ret.index)
    free = backtest.strategy_returns(ret, pos, 0)
    assert free.iloc[0] == pytest.approx(np.expm1(0.01)) and free.iloc[2] == pytest.approx(-np.expm1(0.02))
    assert backtest.strategy_returns(ret, pos, 50).sum() < free.sum()


def test_end_to_end_with_market():
    p = data.synthetic_prices(900)
    mk = data.synthetic_prices(900, seed=3, momentum=0.0)
    res = cli.analyse(p, mk)
    assert res["tests"].shape[0] == 24 and res["summary_risk"] is not None
    assert "ENSEMBLE" in res["bt"].index


# ---- walk-forward ----
from btcta import walkforward


def _setup(n=1200):
    p = data.synthetic_prices(n)
    ret = data.log_returns(p)
    return p, ret, rules.all_positions(p).reindex(ret.index).fillna(0).astype(int)


def test_wf_folds_are_disjoint_ordered_and_train_precedes_test():
    _, ret, pos = _setup()
    wf = walkforward.walk_forward(ret, pos, train=300, test=60)
    f = wf["folds"]
    assert (f.train_end < f.test_start).all()
    assert (f.test_start.iloc[1:].values > f.test_end.iloc[:-1].values).all()
    assert wf["oos_returns"].index.is_unique and wf["oos_returns"].index[0] == ret.index[300]


def test_wf_selection_ignores_future_data():
    """Changing returns AFTER a fold's training window must not change that fold's chosen rule."""
    _, ret, pos = _setup()
    a = walkforward.walk_forward(ret, pos, train=300, test=60)["folds"]
    ret2 = ret.copy()
    ret2.iloc[600:] = ret2.iloc[600:] * -3 + 0.05   # wreck the future
    b = walkforward.walk_forward(ret2, pos, train=300, test=60)["folds"]
    k = (a.test_start < ret.index[600]).sum()
    assert k >= 3 and (a.chosen.iloc[:k].values == b.chosen.iloc[:k].values).all()


def test_wf_too_little_data_raises():
    _, ret, pos = _setup(200)
    with pytest.raises(ValueError):
        walkforward.walk_forward(ret, pos, train=300, test=60)


def test_wf_in_cli_analyse():
    p = data.synthetic_prices(1200)
    res = cli.analyse(p, wf_train=300, wf_test=60)
    assert res["wf"]["summary"]["folds"] >= 10


# ---- multiple testing ----
from btcta import multitest


def test_adjusted_p_never_below_raw_and_ordering():
    p = pd.Series(np.linspace(0.001, 0.5, 24), index=[f"r{i}" for i in range(24)])
    a = multitest.adjust_pvalues(p)
    assert (a.p_bonferroni >= a.p_raw - 1e-12).all() and (a.p_holm >= a.p_raw - 1e-12).all()
    assert (a.p_holm <= a.p_bonferroni + 1e-12).all() and (a.p_bh_fdr <= a.p_holm + 1e-12).all()
    assert a.reject_bonferroni.sum() <= a.reject_holm.sum() <= a.reject_bh_fdr.sum()


def test_romano_wolf_null_has_few_rejections_and_planted_edge_found():
    rng = np.random.default_rng(5)
    base = rng.normal(0, 0.02, (1500, 1))
    d = pd.DataFrame(base + rng.normal(0, 0.01, (1500, 24)), columns=[f"r{i}" for i in range(24)])
    null = multitest.romano_wolf(d, B=300)
    assert (null.p_rw < 0.05).sum() <= 2 and null.p_rc_best.dropna().iloc[0] > 0.01
    d2 = d.copy()
    d2["r3"] += 0.004
    alt = multitest.romano_wolf(d2, B=300)
    assert alt.loc["r3", "p_rw"] < 0.05 and alt.p_rw.idxmin() == "r3"


def test_stationary_bootstrap_shape_and_range():
    idx = multitest._stationary_bootstrap_idx(100, 50, 10, np.random.default_rng(0))
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100


def test_correct_rules_end_to_end_and_bad_benchmark():
    p = data.synthetic_prices(900)
    res = cli.analyse(p, mt_boot=200)
    s = res["mt"]["summary"]
    assert s["n_bonferroni"] <= s["n_holm"] <= s["n_bh_fdr"] <= s["n_raw"] + 24
    assert 0 <= s["reality_check_p_best_rule"] <= 1 and s["n_romano_wolf"] <= s["n_raw"] + 24
    with pytest.raises(ValueError):
        multitest.correct_rules(res["ret"], res["pos"], res["tests"], benchmark="x")


# ---- dashboard ----
@pytest.fixture
def no_network(monkeypatch):
    """Dashboard tests must never hit the network (its default source is live) nor reuse another test's cache."""
    st = pytest.importorskip("streamlit")
    st.cache_data.clear()
    def offline(*a, **k):
        raise data.FetchError("offline (test)")
    monkeypatch.setattr(data, "fetch_prices", offline)
    monkeypatch.setattr(data, "fetch_rf", offline)
    yield
    st.cache_data.clear()


def test_dashboard_runs_headless(no_network):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../btcta/app.py", default_timeout=120).run()
    at.sidebar.radio[0].set_value("Demo (synthetic)").run()   # default source is live; keep the test offline
    assert not at.exception
    assert len(at.tabs) == 6 and len(at.metric) >= 4


# ---- live fetching (offline: fake HTTP) ----
import io, json as _json, urllib.error


def _payload(n=300, close=None):
    ts = [1_600_000_000 + 86400 * i for i in range(n)]
    return {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [{"close": close or [100 + i for i in range(n)]}]}}], "error": None}}


class _Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _opener(payload, calls):
    def op(req, timeout=0):
        calls.append(req.full_url)
        return _Resp(_json.dumps(payload).encode())
    return op


def test_parse_yahoo_drops_nulls_and_sorts():
    c = [100.0, None, 102.0] + [101.0] * 3
    s = data.parse_yahoo_chart(_payload(6, c))
    assert len(s) == 5 and s.index.is_monotonic_increasing and s.iloc[0] == 100.0


def test_parse_yahoo_errors():
    with pytest.raises(data.FetchError):
        data.parse_yahoo_chart({"chart": {"result": None, "error": {"description": "Not Found"}}}, "X")
    with pytest.raises(data.FetchError):
        data.parse_yahoo_chart({"chart": {"result": [{"timestamp": [], "indicators": {"quote": [{"close": []}]}}]}})


def test_fetch_uses_cache_then_stale_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    calls = []
    s = data.fetch_prices("BTC-AUD", opener=_opener(_payload(), calls))
    assert len(s) == 300 and len(calls) == 1 and "BTC-AUD" in calls[0]
    data.fetch_prices("BTC-AUD", opener=_opener(_payload(), calls))
    assert len(calls) == 1                                    # served from fresh cache
    def boom(req, timeout=0): raise urllib.error.URLError("offline")
    with pytest.warns(UserWarning):
        assert len(data.fetch_prices("BTC-AUD", cache_hours=0, opener=boom)) == 300   # stale cache fallback
    with pytest.raises(data.FetchError):
        data.fetch_prices("BTC-EUR", opener=boom)             # no cache -> clear error


def test_fetch_rejects_bad_symbol_and_allows_zero_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        data.fetch_prices("BTC AUD&x=1")
    calls = []
    rf = data.fetch_prices("^IRX", positive=False, opener=_opener(_payload(10, [0.0, 4.0] * 5), calls))
    assert rf.mean() == 2.0


def test_cli_symbol_path_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    p = data.synthetic_prices(600)
    fake = lambda sym, start, **k: p
    monkeypatch.setattr(data, "fetch_prices", fake)
    monkeypatch.setattr(data, "fetch_rf", lambda start, **k: 0.03)
    out = tmp_path / "r.html"
    cli.main(["run", "--symbol", "BTC-AUD", "--market-symbol", "URTH", "--fetch-rf", "--mt-boot", "0", "--out", str(out)])
    assert out.exists() and "risk_adjusted&#x27;: True" in out.read_text()


def test_dashboard_live_failure_shows_error_not_crash(no_network):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../btcta/app.py", default_timeout=60).run()
    assert not at.exception and len(at.sidebar.error) == 1


# ---- alerts ----
from btcta import alerts


def test_classify_hysteresis():
    assert alerts.classify(0.30) == "BULLISH" and alerts.classify(-0.30) == "BEARISH"
    assert alerts.classify(0.20, None) == "NEUTRAL"
    assert alerts.classify(0.20, "BULLISH") == "BULLISH"      # stays bullish above the exit threshold
    assert alerts.classify(0.05, "BULLISH") == "NEUTRAL"
    assert alerts.classify(-0.20, "BEARISH") == "BEARISH"
    assert alerts.classify(0.20, "BEARISH") == "NEUTRAL"
    with pytest.raises(ValueError):
        alerts.classify(0.0, None, enter=0.1, exit_=0.2)


def test_completed_days_drops_today_only():
    px = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2026-12-11", "2026-12-12", "2026-12-13"]))
    out = alerts.completed_days_only(px, now="2026-12-13 08:00:00+00:00")
    assert list(out.index.strftime("%d")) == ["11", "12"]


def _up_down():
    up = pd.Series(np.linspace(100, 300, 400), index=pd.date_range("2024-01-01", periods=400))
    down = pd.Series(np.linspace(300, 100, 400), index=up.index)
    return up, down


def test_evaluate_first_run_no_event_then_flip_event():
    up, down = _up_down()
    ev, st = alerts.evaluate("BTC-AUD", up, None)
    assert ev is None and st["regime"] == "BULLISH"
    ev, st2 = alerts.evaluate("BTC-AUD", up, st)
    assert ev is None                                           # same regime -> silent
    ev, st3 = alerts.evaluate("BTC-AUD", down, st)
    assert ev["from"] == "BULLISH" and ev["to"] == "BEARISH" and ev["rules_changed"] and st3["regime"] == "BEARISH"
    assert "BULLISH → BEARISH" in alerts.format_message(ev)


def test_webhook_formats_and_https_only():
    sent = []
    class R:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def op(req, timeout=0): sent.append(json.loads(req.data)); return R()
    alerts.send_webhook("https://hooks.example/x", "hi", "slack", opener=op)
    alerts.send_webhook("https://hooks.example/x", "hi", "discord", opener=op)
    assert sent == [{"text": "hi"}, {"content": "hi"}]
    with pytest.raises(ValueError):
        alerts.send_webhook("http://insecure", "hi")


def test_email_needs_smtp_host_and_sends():
    with pytest.raises(RuntimeError):
        alerts.send_email("a@b.c", "s", "t", env={})
    log = []
    class FakeSMTP:
        def __init__(self, host, port, timeout=0): log.append((host, port))
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def starttls(self): log.append("tls")
        def login(self, u, p): log.append(("login", u))
        def send_message(self, m): log.append(("msg", m["To"], m["Subject"]))
    alerts.send_email("a@b.c", "subj", "body", env={"SMTP_HOST": "h", "SMTP_USER": "u", "SMTP_PASSWORD": "p"}, smtp_cls=FakeSMTP)
    assert ("msg", "a@b.c", "subj") in log and "tls" in log


import json as json  # noqa: E402  (used by the webhook test above)


def test_cli_alert_flow_state_and_retry(tmp_path, monkeypatch, capsys):
    up, down = _up_down()
    series = {"cur": up}
    monkeypatch.setattr(data, "fetch_prices", lambda sym, start, **k: series["cur"])
    monkeypatch.setattr(alerts, "completed_days_only", lambda p, now=None: p)
    st = str(tmp_path / "s.json")
    base = ["alert", "--symbol", "BTC-AUD", "--state", st]
    assert cli.main(base) == 0 and "first run" in capsys.readouterr().out      # records baseline, no alert
    series["cur"] = down
    assert cli.main(base + ["--dry-run"]) == 0                                 # dry run: prints, doesn't save
    out = capsys.readouterr().out
    assert "BULLISH → BEARISH" in out and alerts.load_state(st)["BTC-AUD"]["regime"] == "BULLISH"
    # failing webhook: exit 1 and state NOT advanced, so the flip is retried next run
    def boom(*a, **k): raise OSError("down")
    monkeypatch.setattr(alerts, "send_webhook", boom)
    assert cli.main(base + ["--webhook", "https://x.example/h"]) == 1
    assert alerts.load_state(st)["BTC-AUD"]["regime"] == "BULLISH"
    sent = []
    monkeypatch.setattr(alerts, "send_webhook", lambda url, text, fmt: sent.append(text))
    assert cli.main(base + ["--webhook", "https://x.example/h"]) == 0
    assert len(sent) == 1 and alerts.load_state(st)["BTC-AUD"]["regime"] == "BEARISH"
    assert cli.main(base + ["--webhook", "https://x.example/h"]) == 0 and len(sent) == 1   # no repeat spam


def test_fetch_pair_direct_passthrough_and_derived_zar(monkeypatch):
    calls = []
    usd = pd.Series([100.0, 110.0, 120.0, 130.0], index=pd.to_datetime(["2026-12-07", "2026-12-08", "2026-12-12", "2026-12-13"]))
    fx = pd.Series([18.0, 19.0], index=pd.to_datetime(["2026-12-07", "2026-12-11"]))   # no weekend quotes
    def fake(sym, start, end=None, **k):
        calls.append(sym)
        return {"BTC-USD": usd, "ZAR=X": fx, "BTC-AUD": usd}[sym]
    monkeypatch.setattr(data, "fetch_prices", fake)
    assert data.fetch_pair("BTC-AUD", "2026-01-01").equals(usd) and calls == ["BTC-AUD"]
    zar = data.fetch_pair("BTC-ZAR", "2026-01-01")
    assert calls[1:] == ["BTC-USD", "ZAR=X"]
    assert zar.loc["2026-12-07"] == 100 * 18 and zar.loc["2026-12-08"] == 110 * 18        # ffilled FX
    assert zar.loc["2026-12-12"] == 120 * 19 and zar.loc["2026-12-13"] == 130 * 19


def test_github_issue_payload_and_validation():
    seen = {}
    class R:
        status = 201
        def read(self): return b'{"html_url": "https://github.com/o/r/issues/1"}'
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def op(req, timeout=0): seen["url"], seen["auth"], seen["body"] = req.full_url, req.get_header("Authorization"), json.loads(req.data); return R()
    url = alerts.send_github_issue("o/r", "tok", "t", "b", opener=op)
    assert url.endswith("/issues/1") and seen["url"] == "https://api.github.com/repos/o/r/issues"
    assert seen["auth"] == "Bearer tok" and seen["body"]["title"] == "t"
    with pytest.raises(RuntimeError):
        alerts.send_github_issue("", "tok", "t", "b")


def test_cli_github_issue_delivery_and_retry(tmp_path, monkeypatch):
    up, down = _up_down()
    cur = {"s": up}
    monkeypatch.setattr(data, "fetch_pair", lambda sym, start, **k: cur["s"])
    monkeypatch.setattr(alerts, "completed_days_only", lambda p, now=None: p)
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r"); monkeypatch.setenv("GITHUB_TOKEN", "t")
    st = str(tmp_path / "s.json"); base = ["alert", "--symbol", "BTC-AUD", "--state", st, "--github-issue"]
    assert cli.main(base) == 0
    cur["s"] = down
    def boom(*a, **k): raise OSError("github down")
    monkeypatch.setattr(alerts, "send_github_issue", boom)
    assert cli.main(base) == 1 and alerts.load_state(st)["BTC-AUD"]["regime"] == "BULLISH"   # retried next run
    issues = []
    monkeypatch.setattr(alerts, "send_github_issue", lambda repo, tok, title, body: issues.append(title) or "u")
    assert cli.main(base) == 0 and len(issues) == 1 and "BEARISH" in issues[0]
    assert cli.main(base) == 0 and len(issues) == 1
