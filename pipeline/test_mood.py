"""Offline tests for mood.py with synthetic data (no network). Run: python3 -m unittest pipeline/test_mood.py"""
import datetime as dt
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import mood  # noqa: E402

TODAY = dt.date(2026, 12, 14)


class FakeFetcher:
    """Random-walk series shaped like the real ones; `crash` makes the bull run turn into a slump."""

    def __init__(self, crash=False, broken=()):
        self.rng = np.random.default_rng(7)
        self.crash, self.broken = crash, set(broken)

    def _walk(self, start, n, drift, vol, freq, falls=True):
        days = pd.date_range(end=pd.Timestamp(TODAY) - pd.Timedelta(days=1), periods=n, freq=freq)
        steps = self.rng.normal(drift, vol, n)
        if self.crash and falls:  # prices drop hard and erratically over the last 40 days
            steps[-40:] = -2 * abs(steps[-40:]) - 0.01
        return pd.Series(start * np.exp(np.cumsum(steps)), index=days)

    def fred(self, series, start):
        if series in self.broken:
            raise ConnectionError(series)
        n = 1300
        base = {"SP500": (4000, 0.0004, 0.01), "VIXCLS": (18, 0, 0.05), "VXVCLS": (20, 0, 0.03),
                "DGS10": (4, 0, 0.01), "BAMLH0A0HYM2": (3.5, 0, 0.01), "BAA10Y": (2, 0, 0.01),
                "NASDAQCOM": (12000, 0.0005, 0.012), "RVXCLS": (22, 0, 0.05), "DTWEXBGS": (110, 0, 0.003)}[series]
        is_price = series in ("SP500", "NASDAQCOM")
        s = self._walk(base[0], n, base[1], base[2], "B", falls=is_price)
        jumps = {"VIXCLS": 2.2, "VXVCLS": 1.5, "BAMLH0A0HYM2": 1.6, "BAA10Y": 1.4, "RVXCLS": 2.0}
        if self.crash and series in jumps:  # fear gauges jump
            s.iloc[-40:] *= np.linspace(1, jumps[series], 40)
        return s

    def kraken(self, pair, today):
        if pair in self.broken:
            raise ConnectionError(pair)
        c = self._walk({"XBTUSD": 60000, "ETHUSD": 3000, "SOLUSD": 150}[pair], 720, 0.001, 0.03, "D")
        return pd.DataFrame({"c": c, "v": self.rng.uniform(1000, 2000, len(c))}, index=c.index)

    def funding(self, symbol):
        idx = pd.date_range(end=pd.Timestamp(TODAY), periods=24 * 365, freq="h")
        rate = -2e-5 if self.crash else 1e-5
        return pd.Series(self.rng.normal(rate, 5e-6, len(idx)), index=idx)


class MoodTests(unittest.TestCase):
    def test_builds_both_markets(self):
        feed = mood.build(FakeFetcher(), TODAY, None)
        self.assertEqual(feed["version"], 1)
        for name, n_signals in (("stocks", 6), ("crypto", 5)):
            m = feed[name]
            self.assertTrue(0 <= m["score"] <= 100)
            self.assertEqual(len(m["signals"]), n_signals)
            self.assertEqual(m["history"][-1]["value"], m["score"])
            dates = [p["date"] for p in m["history"]]
            self.assertEqual(dates, sorted(dates))
            for s in m["signals"]:
                self.assertTrue(s["detail"] and s["explanation"] and s["title"])
                self.assertNotIn("VIX", s["detail"])  # no raw third-party index levels in details
                self.assertTrue(s["score"] is None or 0 <= s["score"] <= 100)

    def test_crash_reads_as_fear(self):
        calm = mood.build(FakeFetcher(), TODAY, None)
        crash = mood.build(FakeFetcher(crash=True), TODAY, None)
        self.assertLess(crash["stocks"]["score"], 25)
        self.assertLess(crash["crypto"]["score"], 25)
        self.assertLess(crash["stocks"]["score"], calm["stocks"]["score"])

    def test_one_failing_market_keeps_previous_section(self):
        previous = mood.build(FakeFetcher(), TODAY, None)
        feed = mood.build(FakeFetcher(broken={"XBTUSD"}), TODAY, previous)
        self.assertEqual(feed["crypto"], previous["crypto"])
        self.assertIn("stocks", feed)

    def test_everything_failing_raises(self):
        with self.assertRaises(SystemExit):
            mood.build(FakeFetcher(broken={"SP500", "XBTUSD"}), TODAY, None)

    def test_stale_data_is_rejected(self):
        section = {"score": 40, "asOf": "2026-12-01", "history": [{}] * 300}
        with self.assertRaises(AssertionError):
            mood.validate(section, TODAY, 6)

    def test_scoring_helpers(self):
        s = pd.Series(np.arange(300, dtype=float))
        self.assertAlmostEqual(mood.rank_score(s, 100).iloc[-1], 100)
        self.assertAlmostEqual(mood.tanh_score(pd.Series([0.0]), 0.3).iloc[0], 50)
        z = mood.z_score(pd.Series(np.r_[np.zeros(150), np.ones(150)] + np.arange(300) * 1e-3), 120)
        self.assertTrue(0 <= z.dropna().min() and z.dropna().max() <= 100)


if __name__ == "__main__":
    unittest.main()
