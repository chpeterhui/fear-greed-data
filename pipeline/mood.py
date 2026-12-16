#!/usr/bin/env python3
"""Computes the app's own daily market mood scores (0-100) and writes mood.json.

Stocks: six signals from FRED (Federal Reserve Bank of St. Louis), each compared with its own
recent history, averaged and gently pulled toward 50.
Crypto: five signals from Kraken's public market data, averaged with fixed scales.

Usage: python3 pipeline/mood.py --out mood.json [--previous mood.json] [--raw-dir DIR]
Only derived 0-100 scores are published, never the underlying price series.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FEED_VERSION = 1
METHOD = "2026.12"

# ---------------------------------------------------------------- fetching


def http_get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            # FRED drops connections from unfamiliar User-Agents, so keep Python's default.
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - network errors of every kind get retried
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1} for {url}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt * 2)
    raise RuntimeError("unreachable")


class Fetcher:
    """Downloads raw series, optionally saving or reading them from a folder (for tests)."""

    def __init__(self, raw_dir: Path | None = None, offline: bool = False):
        self.raw_dir, self.offline = raw_dir, offline

    def get(self, name: str, url: str) -> bytes:
        path = self.raw_dir / name if self.raw_dir else None
        if self.offline and path:
            return path.read_bytes()
        data = http_get(url)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data

    def fred(self, series: str, start: dt.date) -> pd.Series:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start.isoformat()}"
        df = pd.read_csv(io.BytesIO(self.get(f"{series}.csv", url)))
        df.columns = ["date", "v"]
        df["v"] = pd.to_numeric(df["v"], errors="coerce")
        df = df.dropna()
        return pd.Series(df["v"].values, index=pd.to_datetime(df["date"]), name=series)

    def kraken(self, pair: str, today: dt.date) -> pd.DataFrame:
        url = f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval=1440"
        body = json.loads(self.get(f"{pair}.json", url))
        if body.get("error"):
            raise RuntimeError(f"Kraken {pair}: {body['error']}")
        key = next(k for k in body["result"] if k != "last")
        df = pd.DataFrame(body["result"][key], columns="t o h l c vw v n".split())
        df.index = pd.to_datetime(df["t"].astype(int), unit="s")
        df = df[["c", "v"]].astype(float)
        return df[df.index.date < today]  # drop today's unfinished candle

    def funding(self, symbol: str) -> pd.Series:
        url = f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol={symbol}"
        rates = json.loads(self.get(f"funding_{symbol}.json", url))["rates"]
        df = pd.DataFrame(rates)
        idx = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        return pd.Series(df["relativeFundingRate"].astype(float).values, index=idx)


# ---------------------------------------------------------------- scoring helpers


def rank_score(s: pd.Series, window: int) -> pd.Series:
    """Percentile of today's reading among the last `window` readings, 0-100."""
    return s.rolling(window, min_periods=min(window, 120)).rank(pct=True) * 100


def z_score(s: pd.Series, window: int) -> pd.Series:
    """Normal-curve position of today's reading versus the last `window` readings, 0-100."""
    mp = min(window, 120)
    z = (s - s.rolling(window, min_periods=mp).mean()) / s.rolling(window, min_periods=mp).std()
    return z.apply(lambda v: 50 * (1 + math.erf(v / math.sqrt(2))) if pd.notna(v) else np.nan)


def tanh_score(s: pd.Series, scale: float) -> pd.Series:
    """Fixed mapping: 0 maps to 50, +scale to about 88, -scale to about 12."""
    return 50 + 50 * np.tanh(s / scale)


def pct(v: float) -> str:
    return f"{abs(v) * 100:.1f}%"


def history(s: pd.Series, days: int = 366) -> list[dict]:
    s = s.dropna()
    s = s[s.index >= s.index[-1] - pd.Timedelta(days=days)]
    return [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 1)} for d, v in s.items()]


def signal(key, title, score_series, detail, explanation):
    v = score_series.dropna()
    return {"key": key, "title": title,
            "score": round(float(v.iloc[-1]), 1) if len(v) else None,
            "detail": detail, "explanation": explanation}


# ---------------------------------------------------------------- stocks

STOCKS_MODEL = json.loads((Path(__file__).parent / "stocks_model.json").read_text())


def blend(inputs: dict, model: dict) -> pd.Series:
    """Weighted sum of rank and normal-curve scores of `inputs` over several windows."""
    cols = {}
    for name in model["features"]:
        key, spec = name.rsplit("_", 1)
        window = int(spec[1:])
        cols[name] = (rank_score if spec[0] == "p" else z_score)(inputs[key], window)
    x = pd.DataFrame(cols).ffill()
    z = (x - np.array(model["mean"])) / np.array(model["std"])
    return (z * np.array(model["weights"])).sum(axis=1, min_count=len(cols)) + model["intercept"]



def stocks(f: Fetcher, today: dt.date) -> dict:
    start = today - dt.timedelta(days=365 * 5)
    sp = f.fred("SP500", start)
    idx = sp.index
    vix, vxv, y10, hy, baa, nas, rvx, usd = (
        f.fred(s, start).reindex(idx).ffill()
        for s in ("VIXCLS", "VXVCLS", "DGS10", "BAMLH0A0HYM2", "BAA10Y", "NASDAQCOM", "RVXCLS", "DTWEXBGS"))

    ma125 = sp.rolling(125).mean()
    hi52, lo52 = sp.rolling(252).max(), sp.rolling(252).min()
    vix50 = vix.rolling(50).mean()
    bond20 = -8 * (y10 - y10.shift(20)) / 100 + y10 / 100 * 20 / 252  # 10y Treasury return proxy
    stock20 = sp.pct_change(20)

    raw = {
        "momentum": sp / ma125 - 1,
        "strength": (sp - lo52) / (hi52 - lo52),
        "volatility": -(vix / vix50 - 1),
        "volcurve": -(vix / vxv),
        "safehaven": stock20 - bond20,
        "junk": -hy,
    }
    scores = {
        "momentum": z_score(raw["momentum"], 63),
        "strength": z_score(raw["strength"], 378),
        "volatility": z_score(raw["volatility"], 504),
        "volcurve": rank_score(raw["volcurve"], 504),
        "safehaven": rank_score(raw["safehaven"], 126),
        "junk": z_score(raw["junk"], 63),
    }
    # The headline score blends a wider set of the same kind of readings with fixed weights
    # (stocks_model.json, calibrated once on 2021-2026 history; see README).
    model_inputs = {
        "momentum": raw["momentum"], "strength": raw["strength"], "volatility": raw["volatility"],
        "volcurve": raw["volcurve"], "safehaven": raw["safehaven"],
        "baa": -baa, "nasdaq": nas / nas.rolling(125).mean() - 1,
        "smallvol": -(rvx / rvx.rolling(50).mean() - 1), "dollar": -usd.pct_change(20),
        "mom50": sp / sp.rolling(50).mean() - 1, "ret5": sp.pct_change(5),
    }
    composite = blend(model_inputs, STOCKS_MODEL).clip(0, 100)

    last = lambda s: float(s.dropna().iloc[-1])  # noqa: E731
    m, pos = last(raw["momentum"]), last(raw["strength"])
    v, v50, v3 = last(vix), last(vix50), last(vxv)
    gap = last(stock20) - last(bond20)
    typical_pos = float(raw["strength"].dropna().iloc[-378:].mean())
    hy_gap = last(hy) / float(hy.dropna().iloc[-63:].mean()) - 1
    # Details show only our own derived figures (percent differences), never a third-party index level.
    sigs = [
        signal("momentum", "Market momentum", scores["momentum"],
               f"S&P 500 is {pct(m)} {'above' if m >= 0 else 'below'} its 125-day average",
               "How far the S&P 500 sits above or below its average of the last 125 trading days."),
        signal("strength", "Price strength", scores["strength"],
               f"S&P 500 is at {pos * 100:.0f}% of its 52-week range (typically {typical_pos * 100:.0f}%)",
               "Where the S&P 500 sits between its lowest and highest close of the past year, compared "
               "with where it has usually been over the last 18 months."),
        signal("volatility", "Market volatility", scores["volatility"],
               f"Expected volatility is {pct(v / v50 - 1)} {'above' if v >= v50 else 'below'} its 50-day average",
               "Expected volatility (the VIX) compared with its own 50-day average. Higher means more fear."),
        signal("volcurve", "Near-term stress", scores["volcurve"],
               f"Short-term expected volatility is {pct(v / v3 - 1)} {'above' if v >= v3 else 'below'} the 3-month level",
               "When short-term expected volatility rises above longer-term, traders are paying up for "
               "protection right now."),
        signal("safehaven", "Safe haven demand", scores["safehaven"],
               f"Stocks {'beat' if gap >= 0 else 'trailed'} Treasuries by {abs(gap) * 100:.1f} pts over 20 days",
               "Stock returns minus 10-year Treasury returns over the last 20 trading days."),
        signal("junk", "Junk bond demand", scores["junk"],
               f"High-yield spreads are {pct(hy_gap)} {'wider' if hy_gap >= 0 else 'narrower'} than their 3-month average",
               "The extra yield investors demand to hold high-yield bonds. A wider spread means more fear."),
    ]
    return {"score": round(last(composite), 1), "asOf": composite.dropna().index[-1].strftime("%Y-%m-%d"),
            "history": history(composite), "signals": sigs}


# ---------------------------------------------------------------- crypto


def crypto(f: Fetcher, today: dt.date) -> dict:
    btc, eth, sol = (f.kraken(p, today) for p in ("XBTUSD", "ETHUSD", "SOLUSD"))
    c = btc["c"]
    idx = c.index
    lr = np.log(c).diff()
    fund = f.funding("PF_XBTUSD").resample("D").mean().rolling(7, min_periods=3).mean().reindex(idx)

    rel = lambda s: s / s.rolling(90).mean() - 1  # noqa: E731
    hi, lo = c.rolling(365, min_periods=200).max(), c.rolling(365, min_periods=200).min()
    raw = {
        "momentum": rel(c),
        "breadth": (rel(eth["c"]).reindex(idx) + rel(sol["c"]).reindex(idx)) / 2,
        "strength": (c - lo) / (hi - lo),
        "funding": fund,
        "volatility": -(lr.rolling(30).std() / lr.rolling(90).std()),
    }
    scores = {
        "momentum": tanh_score(raw["momentum"], 0.3),
        "breadth": tanh_score(raw["breadth"], 0.3),
        "strength": raw["strength"] * 100,
        "funding": tanh_score(raw["funding"], 2e-5),
        "volatility": z_score(raw["volatility"], 365),
    }
    weights = {"momentum": 1, "breadth": 1, "strength": 1, "funding": 0.5, "volatility": 0.5}
    df = pd.concat(scores, axis=1)
    w = pd.DataFrame({k: df[k].notna() * wt for k, wt in weights.items()})
    composite = (df.fillna(0) * pd.Series(weights)).sum(axis=1) / w.sum(axis=1)
    composite = (composite.ewm(span=3).mean() - 5).clip(0, 100)

    last = lambda s: float(s.dropna().iloc[-1])  # noqa: E731
    m, b, pos = last(raw["momentum"]), last(raw["breadth"]), last(raw["strength"])
    fr = last(raw["funding"])
    volr = -last(raw["volatility"])
    sigs = [
        signal("momentum", "Bitcoin momentum", scores["momentum"],
               f"Bitcoin is {pct(m)} {'above' if m >= 0 else 'below'} its 90-day average",
               "How far Bitcoin's price sits above or below its 90-day average."),
        signal("breadth", "Market breadth", scores["breadth"],
               f"Ether and Solana are {pct(b)} {'above' if b >= 0 else 'below'} their 90-day averages",
               "Whether large coins beyond Bitcoin are rising or falling too."),
        signal("strength", "Price strength", scores["strength"],
               f"Bitcoin is at {pos * 100:.0f}% of its 1-year range",
               "Where Bitcoin sits between its lowest and highest close of the past year."),
        signal("funding", "Derivatives", scores["funding"],
               "Funding is " + ("positive: more traders are betting on gains" if fr >= 0
                                else "negative: more traders are betting on losses"),
               "Perpetual futures funding over the last 7 days. Traders pay to hold the popular side."),
        signal("volatility", "Volatility", scores["volatility"],
               f"30-day volatility is {volr:.2f}× its 90-day level",
               "Recent price swings compared with the last three months. Sudden turbulence means fear."),
    ]
    return {"score": round(last(composite), 1), "asOf": composite.dropna().index[-1].strftime("%Y-%m-%d"),
            "history": history(composite), "signals": sigs}


# ---------------------------------------------------------------- main


def validate(section: dict, today: dt.date, max_age_days: int) -> None:
    assert 0 <= section["score"] <= 100, "score out of range"
    age = (today - dt.date.fromisoformat(section["asOf"])).days
    assert age <= max_age_days, f"data is {age} days old"
    assert len(section["history"]) > 200, "history too short"


def build(f: Fetcher, today: dt.date, previous: dict | None) -> dict:
    out = {"version": FEED_VERSION, "method": METHOD,
           "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "sources": ["FRED, Federal Reserve Bank of St. Louis", "Kraken"]}
    failures = 0
    for name, fn, max_age in (("stocks", stocks, 6), ("crypto", crypto, 3)):
        try:
            section = fn(f, today)
            validate(section, today, max_age)
            out[name] = section
            print(f"{name}: {section['score']} as of {section['asOf']}", file=sys.stderr)
        except Exception as e:  # noqa: BLE001 - keep the last good section instead
            failures += 1
            print(f"{name} FAILED: {e!r}", file=sys.stderr)
            if previous and name in previous:
                out[name] = previous[name]
    if failures == 2 or "stocks" not in out or "crypto" not in out:
        raise SystemExit("no usable data; mood.json left unchanged")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--previous")
    ap.add_argument("--raw-dir")
    ap.add_argument("--offline", action="store_true", help="read raw data from --raw-dir instead of the network")
    ap.add_argument("--today", help="YYYY-MM-DD, for tests")
    a = ap.parse_args()
    today = dt.date.fromisoformat(a.today) if a.today else dt.datetime.now(dt.timezone.utc).date()
    prev = None
    if a.previous and Path(a.previous).exists():
        prev = json.loads(Path(a.previous).read_text())
    feed = build(Fetcher(Path(a.raw_dir) if a.raw_dir else None, a.offline), today, prev)
    Path(a.out).write_text(json.dumps(feed, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
