"""Consensus-flip alerts. Designed to be run on a schedule (cron / GitHub Actions): each run compares the
current regime with the one stored last time and notifies only when it changed.

Regimes come from the consensus score (mean of the 24 rule signals, -1..+1) with hysteresis so a score
hovering near a threshold doesn't send a stream of alerts: you enter BULLISH at >= +enter, and only leave it
when the score drops below +exit (mirror image for BEARISH).
"""
from __future__ import annotations
import json
import os
import smtplib
import urllib.request
from email.message import EmailMessage
import pandas as pd
from . import data, rules

STATE_FILE = os.path.join(data.CACHE_DIR, "alert_state.json")


def classify(consensus: float, prev: str | None = None, enter: float = 0.25, exit_: float = 0.10) -> str:
    if enter <= exit_:
        raise ValueError("enter threshold must exceed exit threshold")
    if consensus >= enter:
        return "BULLISH"
    if consensus <= -enter:
        return "BEARISH"
    if prev == "BULLISH" and consensus >= exit_:
        return "BULLISH"
    if prev == "BEARISH" and consensus <= -exit_:
        return "BEARISH"
    return "NEUTRAL"


def completed_days_only(prices: pd.Series, now: pd.Timestamp | None = None) -> pd.Series:
    """Drop today's still-forming candle (crypto trades 24/7, so the latest row is intraday) to avoid flapping."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    today = (now.tz_convert("UTC").tz_localize(None) if now.tzinfo else now).normalize()
    return prices[prices.index < today]


def evaluate(name: str, prices: pd.Series, prev: dict | None, enter: float = 0.25, exit_: float = 0.10) -> tuple[dict | None, dict]:
    """Returns (event or None, new_state). An event is produced only when the regime changed vs `prev`."""
    sig = rules.current_signals(prices)
    cons = float(sig.attrs["consensus"])
    regime = classify(cons, prev["regime"] if prev else None, enter, exit_)
    per_rule = dict(zip(sig.rule, sig.signal))
    state = {"regime": regime, "consensus": cons, "date": str(prices.index[-1].date()),
             "close": float(prices.iloc[-1]), "signals": per_rule}
    event = None
    if prev is not None and prev["regime"] != regime:
        changed = [r for r, s in per_rule.items() if prev.get("signals", {}).get(r) not in (None, s)]
        event = {"name": name, "from": prev["regime"], "to": regime, "consensus": cons, "prev_consensus": prev["consensus"],
                 "date": state["date"], "close": state["close"], "rules_changed": changed,
                 "buys": sum(s == "BUY" for s in per_rule.values()), "sells": sum(s == "SELL" for s in per_rule.values())}
    return event, state


def format_message(ev: dict) -> str:
    arrow = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "⚪"}[ev["to"]]
    return (f"{arrow} {ev['name']}: consensus flipped {ev['from']} → {ev['to']}\n"
            f"Score {ev['prev_consensus']:+.2f} → {ev['consensus']:+.2f} ({ev['buys']} buy / {ev['sells']} sell of 24 rules) "
            f"· close {ev['close']:,.2f} on {ev['date']}\n"
            f"{len(ev['rules_changed'])} rules changed signal. Research signal, not investment advice.")


def load_state(path: str = STATE_FILE) -> dict:
    try:
        return json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state: dict, path: str = STATE_FILE) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(state, open(tmp, "w"), indent=1)
    os.replace(tmp, path)  # atomic: a crash can't leave a corrupt state file


def send_webhook(url: str, text: str, fmt: str = "slack", opener=urllib.request.urlopen, timeout: int = 15) -> None:
    if not url.startswith("https://"):
        raise ValueError("Webhook URL must be https://")
    body = {"slack": {"text": text}, "discord": {"content": text}, "json": {"message": text}}[fmt]
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with opener(req, timeout=timeout) as r:
        if getattr(r, "status", 200) >= 300:
            raise RuntimeError(f"Webhook returned HTTP {r.status}")


def send_email(to: str, subject: str, text: str, env=os.environ, smtp_cls=smtplib.SMTP) -> None:
    host = env.get("SMTP_HOST")
    if not host:
        raise RuntimeError("Set SMTP_HOST (and SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM) to send email")
    msg = EmailMessage()
    msg["To"], msg["Subject"] = to, subject
    msg["From"] = env.get("SMTP_FROM") or env.get("SMTP_USER") or "btcta@localhost"
    msg.set_content(text)
    with smtp_cls(host, int(env.get("SMTP_PORT", 587)), timeout=20) as s:
        s.starttls()
        if env.get("SMTP_USER"):
            s.login(env["SMTP_USER"], env.get("SMTP_PASSWORD", ""))
        s.send_message(msg)


def send_github_issue(repo: str, token: str, title: str, body: str, opener=urllib.request.urlopen, timeout: int = 20) -> str:
    """Open an issue via the REST API (in GitHub Actions: GITHUB_REPOSITORY + the built-in GITHUB_TOKEN, no user secret)."""
    if not repo or "/" not in repo or not token:
        raise RuntimeError("--github-issue needs GITHUB_REPOSITORY (owner/name) and GITHUB_TOKEN in the environment")
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/issues", json.dumps({"title": title, "body": body, "labels": ["consensus-flip"]}).encode(),
                                 {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "Content-Type": "application/json"})
    with opener(req, timeout=timeout) as r:
        if getattr(r, "status", 201) >= 300:
            raise RuntimeError(f"GitHub returned HTTP {r.status}")
        return json.loads(r.read().decode()).get("html_url", "")
