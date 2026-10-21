"""Run: python -m unittest discover -s trade -p 'test_*.py' -v"""
import math
import unittest
from datetime import date, timedelta

import numpy as np

from pullback import (Bar, Config, barrier_trade, cluster_interval, detect,
                      matched_controls, net_return, select_events, validate, yahoo_bars)


def make_bars(closes):
    first = date(2020, 1, 1)
    return [Bar((first + timedelta(days=i)).isoformat(), c, c + .3, c - .3, c, 1000)
            for i, c in enumerate(closes)]


class CausalityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(atr_days=3, trend_days=5, reversal_atr=1,
                          min_impulse_atr=2, horizon=5)
        self.bars = make_bars([100] * 5 + [99, 98, 102, 106, 110, 114, 118, 122, 126,
                                         124, 122, 120, 118, 120, 122, 125, 127, 130, 135])

    def test_known_pattern_has_delayed_confirmation(self):
        pivots, signals, _, _ = detect(self.bars, self.cfg)
        self.assertTrue(pivots)
        self.assertTrue(any(s["candidate"] for s in signals))
        for p in pivots:
            self.assertGreater(p["confirmed_index"], p["pivot_index"])
        for s in signals:
            self.assertGreater(s["confirmation_delay_bars"], 0)

    def test_prefix_invariance_and_adversarial_future(self):
        full_p, full_s, _, _ = detect(self.bars, self.cfg)
        for cut in range(6, len(self.bars) + 1):
            p, s, _, _ = detect(self.bars[:cut], self.cfg)
            self.assertEqual(p, [v for v in full_p if v["confirmed_index"] < cut])
            self.assertEqual(s, [v for v in full_s if v["signal_index"] < cut])
        altered = self.bars[:21] + make_bars([10000, 1, 10000])
        # Detector uses only price/index, dates of the appended suffix are irrelevant here.
        p, s, _, _ = detect(altered, self.cfg)
        self.assertEqual([v for v in p if v["confirmed_index"] < 21],
                         [v for v in full_p if v["confirmed_index"] < 21])
        self.assertEqual([v for v in s if v["signal_index"] < 21],
                         [v for v in full_s if v["signal_index"] < 21])

    def test_many_prefixes_no_signal_repainting(self):
        bars = make_bars([100 + .1 * i + 8 * math.sin(i / 7) for i in range(250)])
        p, s, _, _ = detect(bars, self.cfg)
        self.assertGreater(len(s), 3)
        for cut in range(20, len(bars), 11):
            pp, ss, _, _ = detect(bars[:cut], self.cfg)
            self.assertEqual(pp, [v for v in p if v["confirmed_index"] < cut])
            self.assertEqual(ss, [v for v in s if v["signal_index"] < cut])


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(horizon=3)
        self.bars = make_bars([100] * 20)
        self.signal = {"signal_index": 0, "stop": 95}

    def test_next_open_and_costs(self):
        self.bars[1] = Bar(self.bars[1].date, 110, 112, 109, 111)
        s = dict(self.signal, signal_date=self.bars[0].date, candidate=True)
        e = select_events(self.bars, [s], self.cfg, "2020-01-01", "2021-01-01")[0]
        self.assertEqual(e["entry_date"], self.bars[1].date)
        self.assertEqual(e["entry_price"], 110)
        self.assertAlmostEqual(e["primary_net"], 100 * .999 / (110 * 1.001) - 1)

    def test_gap_stop_uses_open_not_stop(self):
        self.bars[2] = Bar(self.bars[2].date, 90, 92, 88, 91)
        result = barrier_trade(self.bars, self.signal, self.cfg)
        self.assertEqual(result["barrier_status"], "gap_stop")
        self.assertEqual(result["barrier_exit_price"], 90)

    def test_ambiguous_bar_assumes_stop_first(self):
        self.bars[1] = Bar(self.bars[1].date, 100, 112, 94, 103)
        result = barrier_trade(self.bars, self.signal, self.cfg)
        self.assertEqual(result["barrier_status"], "both_hit_stop_first")
        self.assertEqual(result["barrier_exit_price"], 95)

    def test_invalid_open_skips_barrier_but_not_primary_event(self):
        self.bars[1] = Bar(self.bars[1].date, 90, 94, 88, 93)
        self.assertEqual(barrier_trade(self.bars, self.signal, self.cfg)["barrier_status"],
                         "skip_open_below_stop")

    def test_nonoverlap_and_right_censoring(self):
        signals = [dict(self.signal, signal_index=i, signal_date=b.date, candidate=True)
                   for i, b in enumerate(self.bars)]
        events = select_events(self.bars, signals, self.cfg, "2020-01-01", "2020-01-11")
        self.assertEqual([e["signal_index"] for e in events], [0, 3, 6])
        for a, b in zip(events, events[1:]):
            self.assertGreater(b["entry_date"], a["exit_date"])
        self.assertTrue(all(e["exit_date"] < "2020-01-11" for e in events))

    def test_cost_always_reduces_return(self):
        self.assertLess(net_return(100, 100, self.cfg), 0)
        self.assertLess(net_return(100, 120, self.cfg), .2)


class DataAndStatisticsTests(unittest.TestCase):
    def test_yahoo_adjusts_all_prices_consistently(self):
        payload = {"chart": {"result": [{"timestamp": [1577836800], "indicators": {
            "quote": [{"open": [100], "high": [120], "low": [90], "close": [110], "volume": [1000]}],
            "adjclose": [{"adjclose": [55]}]}}]}}
        b = yahoo_bars(payload)[0]
        self.assertEqual((b.open, b.high, b.low, b.close), (50, 60, 45, 55))

    def test_data_rejects_duplicates_nan_and_bad_ohlc(self):
        b = make_bars([100])[0]
        for bars in ([b, b], [Bar(b.date, 100, 99, 98, 100)], [Bar(b.date, float("nan"), 101, 99, 100)]):
            with self.assertRaises(ValueError):
                validate(bars)

    def test_cluster_interval_reproducible_and_small_sample_suppressed(self):
        qs = [f"202{i}Q{j}" for i in (0, 1) for j in (1, 2, 3, 4)]
        events = [{"signal_date": f"202{i}-{m:02d}-01", "x": .02}
                  for i in (0, 1) for m in (1, 4, 7, 10)]
        a = cluster_interval(events, "x", qs, 100, 42)
        self.assertEqual(a, cluster_interval(events, "x", qs, 100, 42))
        np.testing.assert_allclose(a, [.02, .02])
        self.assertIsNone(cluster_interval(events[:2], "x", qs, 100, 42))

    def test_controls_respect_period_trend_and_volatility_bin(self):
        bars = make_bars([100] * 30)
        events = [{"signal_index": 5, "signal_date": bars[5].date, "primary_net": .1}]
        atr = np.full(30, 3.)
        sma = np.full(30, 99.)
        cfg = Config(horizon=5)
        matched_controls(bars, events, [], atr, sma, cfg, "2020-01-01", "2020-01-11")
        self.assertEqual(events[0]["control_n"], 5)
        self.assertAlmostEqual(events[0]["control_mean"], net_return(100, 100, cfg))
        self.assertGreater(events[0]["excess_vs_control"], .1)


if __name__ == "__main__":
    unittest.main()
