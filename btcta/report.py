"""Self-contained HTML report."""
from __future__ import annotations
import html
import pandas as pd


def _svg_lines(df: pd.DataFrame, w: int = 860, h: int = 260) -> str:
    colors = ["#888", "#1b6ef3"]
    lo, hi = float(df.min().min()), float(df.max().max())
    n = len(df)
    def pt(i, v):
        return f"{40 + i * (w - 50) / max(n - 1, 1):.1f},{h - 20 - (v - lo) / (hi - lo + 1e-12) * (h - 40):.1f}"
    lines = []
    for c, col in zip(df.columns, colors):
        step = max(1, n // 400)
        pts = " ".join(pt(i, v) for i, v in list(enumerate(df[c].values))[::step])
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6" points="{pts}"/>')
    legend = "".join(f'<text x="{50 + 120 * i}" y="14" fill="{col}" font-size="12">{html.escape(c)}</text>'
                     for i, (c, col) in enumerate(zip(df.columns, colors)))
    axis = (f'<text x="2" y="{h - 20}" font-size="10" fill="#666">{lo:.2f}</text>'
            f'<text x="2" y="30" font-size="10" fill="#666">{hi:.2f}</text>'
            f'<text x="40" y="{h - 4}" font-size="10" fill="#666">{df.index[0]:%Y-%m-%d}</text>'
            f'<text x="{w - 90}" y="{h - 4}" font-size="10" fill="#666">{df.index[-1]:%Y-%m-%d}</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="100%">{legend}{axis}{"".join(lines)}</svg>'


def _fmt(df: pd.DataFrame, pct_cols=(), digits=3) -> str:
    d = df.copy()
    for c in pct_cols:
        d[c] = (d[c] * 100).map("{:.2f}%".format)
    return d.to_html(float_format=lambda v: f"{v:.{digits}f}", na_rep="–", border=0, classes="t")


def build_report(title: str, summary: dict, tests: pd.DataFrame, bt: pd.DataFrame, curves: pd.DataFrame,
                 signals: pd.DataFrame, summary_risk: dict | None, wf: dict | None, mt: dict | None, params: dict) -> str:
    def sumrows(s: dict) -> str:
        return "".join(f"<tr><td>{k.replace('_', ' ')}</td><td>{v:.4f}</td></tr>" if isinstance(v, float)
                       else f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in s.items())
    cons = signals.attrs.get("consensus", 0.0)
    verdict = "bullish" if cons > 0.25 else "bearish" if cons < -0.25 else "mixed / neutral"
    risk = ""
    if summary_risk:
        risk = (f"<h2>After removing the time-varying risk premium</h2><p>Same tests on returns in excess of the "
                f"dynamic-CAPM equilibrium return (paper §5.2.4). Compare with the raw table above: profits that "
                f"shrink here were compensation for risk.</p><table class='t'>{sumrows(summary_risk)}</table>")
    mthtml = ""
    if mt:
        s_ = mt["summary"]
        mthtml = (f"<h2>Multiple-testing correction (24 rules)</h2><p>Out of {s_['rules']} rules, <b>{s_['n_raw']}</b> look significant "
                  f"at 5% unadjusted, but only <b>{s_['n_bonferroni']}</b> survive Bonferroni, <b>{s_['n_holm']}</b> Holm, "
                  f"<b>{s_['n_bh_fdr']}</b> Benjamini-Hochberg (FDR) and <b>{s_['n_romano_wolf']}</b> the bootstrap Romano-Wolf "
                  f"stepdown (benchmark: {s_['benchmark']}). White's Reality Check p-value for the best rule "
                  f"({s_['best_rule']}): <b>{s_['reality_check_p_best_rule']:.3f}</b> &mdash; the chance that the best of 24 looks this good by luck. "
                  f"Bonferroni/Holm/BH adjust the Kho buy&minus;sell spread p-values (one-sided); Romano-Wolf adjusts strategy-minus-benchmark returns after costs.</p>"
                  + _fmt(mt["table"].drop(columns=[c for c in mt["table"] if c.startswith("reject_")]), digits=4))
    wfhtml = ""
    if wf:
        wfhtml = ("<h2>Walk-forward (out-of-sample) test</h2><p>Each fold picks the best rule on the training window only, "
                  "then trades it on the next unseen window. A big gap between in-sample and out-of-sample Sharpe means the rule "
                  "selection is overfitting.</p>" + _svg_lines(wf["curves"][["buy&hold", "walk-forward"]]) +
                  f"<table class='t'>{sumrows(wf['summary'])}</table>" +
                  _fmt(wf["comparison"], pct_cols=['total_return','ann_return','ann_vol','max_drawdown']) +
                  "<details><summary>Fold detail</summary>" + _fmt(wf["folds"].assign(
                      **{c: wf["folds"][c].dt.strftime("%Y-%m-%d") for c in ["train_start","train_end","test_start","test_end"]}).set_index("test_start")) + "</details>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>
body{{font:14px/1.5 system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 1em;color:#222}}
table.t{{border-collapse:collapse;font-size:12px;margin:.5em 0}}table.t td,table.t th{{padding:3px 8px;border-bottom:1px solid #ddd;text-align:right}}
table.t th:first-child,table.t td:first-child{{text-align:left}}.box{{background:#f4f7fb;border-left:4px solid #1b6ef3;padding:.6em 1em;margin:1em 0}}
.warn{{background:#fff7e6;border-left-color:#e69500}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Parameters: {html.escape(str(params))}</p>
<div class="box"><b>Today's rule consensus: {cons:+.2f} ({verdict}).</b> +1 = all 24 rules say buy, −1 = all say sell.</div>
<h2>Strategy vs buy &amp; hold</h2>{_svg_lines(curves)}
<h2>Headline results (paper-style)</h2><table class="t">{sumrows(summary)}</table>
{risk}\n{mthtml}\n{wfhtml}\n<h2>Backtest metrics (after costs)</h2>{_fmt(bt, pct_cols=['total_return','ann_return','ann_vol','max_drawdown'])}
<h2>Per-rule tests</h2><p>t_buy/t_sell: BBL t-stats vs unconditional mean. kho_a1: buy−sell spread (daily log return), Newey-West t. b_buy/b_sell: momentum regression.</p>
{_fmt(tests, digits=4)}
<h2>Current signals</h2>{signals.to_html(index=False, border=0, classes='t')}
<div class="box warn"><b>Not investment advice.</b> Statistical significance in-sample does not imply future profit. The paper itself finds profits shrink after risk adjustment (and vanish for BTC/ZAR). Multiple-testing across 24 rules inflates false positives.</div>
</body></html>"""
