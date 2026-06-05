"""
====================================================================
  MOMENTUM STRATEGY - FINAL 1-HOUR VERSION  (the keeper)
====================================================================
Built across many backtests. This is the best balanced version.

WHAT IT DOES:
  - REGIME: reads the market's trend from QQQ (daily 200-MA, +/-2% buffer).
      QQQ above its MA  -> "up"   regime -> take LONGS only
      QQQ below its MA  -> "down" regime -> take SHORTS only
      (Using the MARKET's regime, not each stock's own, was a key fix.)
  - TRIGGER: 1-hour MACD cross (up for longs, down for shorts).
  - CONFIRM: 15-minute MACD must agree at entry (bullish for a long /
      bearish for a short) - this entry-timing filter was a big win.
  - EXIT (hybrid, whichever first):
      * the 1-hour MACD crosses back against you, OR
      * a -1% stop.
      No fixed profit target -> winners run until momentum rolls over.

WHY 1-HOUR: best BALANCE of per-trade edge vs trade frequency vs costs.
  (15m: too many trades, edge eaten by costs. 2H: best per-trade but too
   few trades. 1H clears costs comfortably AND trades often enough.)

KNOWN CAVEATS (read before trusting / trading):
  - Tested on 6 stocks over one bull (2024-25) and one bear (2022) period.
    NOT yet validated across many years / choppy periods / many stocks.
  - Bear-period results in some runs were corrupted by Alpaca rate-limiting;
    verify bear data loads cleanly before trusting downturn numbers.
  - Backtest does NOT include CFD overnight financing or FX/spread costs.
    Real per-trade edge is LOWER than shown. Plug in real costs to be sure.
  - Optimal STOP is regime-dependent: ~1% (or ATR) in bull, ~0.6% in bear.
  - SANITY CHECK: real per-trade edge here is fractions of a % to a few %.
    Any double-digit avg-win/return = BROKEN DATA, never a real result.
====================================================================
"""

import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from alpaca_trade_api.rest import REST

# ============================================================
# YOUR DETAILS - fill in privately (never paste keys publicly)
# ============================================================
ALPACA_KEY = "PK3W7ISEYEFJG6ST5J53YJZRV2"
ALPACA_SECRET = "F3UFiHEfvCq9T1fBJThmPfw2woAmUg1EXeYUoucMNwkv"

# ============================================================
# SETTINGS
# ============================================================
STOCKS = ["NVDA", "GOOGL", "MU", "AMZN", "AVGO", "AMD"]
# Stock notes from testing: NVDA/MU/AVGO/AMD trend well; AMZN choppier.
# AVGO superb in bull, weaker in bear. AMD the most consistent all-rounder.

STOP_PCT = 1.0            # -1% hard stop (the hybrid exit's stop leg)
MAX_HOLD_BARS = 200       # safety force-close (200 one-hour bars)
REGIME_MA = 200           # daily MA for the market regime
REGIME_BUFFER = 0.02      # 2% buffer so the regime doesn't flip on noise
MARKET_PROXY = "QQQ"      # market regime read from QQQ (tech index)

PERIODS = {
    "BULL (2024-2025)": ("2024-01-01", "2025-12-31"),
    "BEAR (2022)":      ("2022-01-01", "2022-12-31"),
}

api = REST(ALPACA_KEY, ALPACA_SECRET, base_url="https://paper-api.alpaca.markets")


# ---------- indicators ----------
def calculate_macd(prices, fast=12, slow=26, signal=9):
    ef = prices.ewm(span=fast, adjust=False).mean()
    es = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ef - es
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    ru = gain.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rd = loss.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    return 100 - (100 / (1 + ru/rd))


# ---------- market regime from QQQ ----------
def get_market_regime(start, end):
    lookback = (datetime.strptime(start, "%Y-%m-%d")
                - timedelta(days=REGIME_MA + 150)).strftime("%Y-%m-%d")
    daily = api.get_bars(MARKET_PROXY, "1Day", start=lookback, end=end, feed="iex").df
    if daily is None or daily.empty:
        return {}
    daily = daily.copy()
    daily["ma"] = daily["close"].rolling(REGIME_MA).mean()
    daily = daily.dropna(subset=["ma"])
    upper = (daily["ma"] * (1 + REGIME_BUFFER)).values
    lower = (daily["ma"] * (1 - REGIME_BUFFER)).values
    closes = daily["close"].values
    regimes, cur = [], ("up" if closes[0] >= daily["ma"].iloc[0] else "down")
    for i in range(len(daily)):
        if closes[i] > upper[i]:
            cur = "up"
        elif closes[i] < lower[i]:
            cur = "down"
        regimes.append(cur)
    return {ix.date(): r for ix, r in zip(daily.index, regimes)}


# ---------- one trade with the hybrid exit ----------
def run_trade(df1h, macd, sig, pos, direction):
    entry = df1h["close"].iloc[pos]
    stop = entry * (1 - STOP_PCT/100) if direction == "long" else entry * (1 + STOP_PCT/100)
    end = min(pos + 1 + MAX_HOLD_BARS, len(df1h))
    for j in range(pos + 1, end):
        if direction == "long":
            if df1h["low"].iloc[j] <= stop:                      # stop leg
                return -STOP_PCT
            if macd.iloc[j-1] >= sig.iloc[j-1] and macd.iloc[j] < sig.iloc[j]:  # MACD leg
                return 100 * (df1h["close"].iloc[j] / entry - 1)
        else:
            if df1h["high"].iloc[j] >= stop:
                return -STOP_PCT
            if macd.iloc[j-1] <= sig.iloc[j-1] and macd.iloc[j] > sig.iloc[j]:
                return 100 * (entry / df1h["close"].iloc[j] - 1)
    last = df1h["close"].iloc[end-1]
    return 100*(last/entry - 1) if direction == "long" else 100*(entry/last - 1)


# ---------- backtest one stock ----------
def backtest_stock(df1h, df15, regime_map, use_rsi_veto=False):
    macd1, sig1 = calculate_macd(df1h["close"])
    rsi1 = calculate_rsi(df1h["close"])
    above = macd1 > sig1
    cross_up = above & (~above.shift(1).fillna(False))
    cross_dn = (~above) & (above.shift(1).fillna(False))

    macd15, sig15 = calculate_macd(df15["close"])
    bull15 = macd15 > sig15
    idx15 = df15.index
    regime = pd.Series(df1h.index.date, index=df1h.index).map(regime_map)

    def confirm15(ts, want_bull):
        loc = idx15.searchsorted(ts, side="right") - 1   # no lookahead
        return loc >= 0 and bool(bull15.iloc[loc]) == want_bull

    returns, longs, shorts = [], 0, 0
    for ix in df1h.index[cross_up]:
        pos = df1h.index.get_loc(ix)
        if pos + 2 < len(df1h) and regime.iloc[pos] == "up" and confirm15(ix, True):
            if use_rsi_veto and rsi1.iloc[pos] > 80:   # skip extreme-overbought longs
                continue
            returns.append(run_trade(df1h, macd1, sig1, pos, "long")); longs += 1
    for ix in df1h.index[cross_dn]:
        pos = df1h.index.get_loc(ix)
        if pos + 2 < len(df1h) and regime.iloc[pos] == "down" and confirm15(ix, False):
            if use_rsi_veto and rsi1.iloc[pos] < 20:   # skip extreme-oversold shorts
                continue
            returns.append(run_trade(df1h, macd1, sig1, pos, "short")); shorts += 1
    return returns, longs, shorts


def summarize(returns, label):
    if not returns:
        print(f"    {label}: no trades")
        return
    a = np.array(returns)
    wins = a[a > 0]
    wr = 100 * len(wins) / len(a)
    aw = wins.mean() if len(wins) else 0
    al = a[a <= 0].mean() if (a <= 0).any() else 0
    ratio = (aw / abs(al)) if (al != 0) else float("nan")
    print(f"    {label}: {len(a)} trades | win {wr:.1f}% | avg win +{aw:.2f}% | "
          f"avg loss {al:.2f}% | payoff {ratio:.2f}:1 | AVG/TRADE {a.mean():+.3f}%")
    # sanity flag
    if aw > 15:
        print("      *** WARNING: avg win >15% is almost certainly BROKEN DATA, "
              "not a real result. Check the data loaded fully. ***")


if __name__ == "__main__":
    if ALPACA_KEY == "your key here":
        print("Add your Alpaca keys at the top, then run again.")
    else:
        print("RSI LIGHT-VETO TEST: current strategy vs +RSI veto on extremes")
        print("Veto: skip longs if 1H RSI>80, skip shorts if 1H RSI<20 (extremes only)\n")
        for period_name, (start, end) in PERIODS.items():
            print("=" * 64)
            print(f"PERIOD: {period_name}")
            print("=" * 64)
            market = get_market_regime(start, end)
            if not market:
                print("  Could not load QQQ regime data."); continue

            base_agg, veto_agg = [], []
            for stock in STOCKS:
                try:
                    df1h = api.get_bars(stock, "1Hour", start=start, end=end, feed="iex").df
                    time.sleep(0.5)
                    df15 = api.get_bars(stock, "15Min", start=start, end=end, feed="iex").df
                    time.sleep(0.5)
                    if df1h is None or df1h.empty or df15 is None or df15.empty:
                        print(f"    {stock}: missing/empty data - skipped"); continue
                    rb, _, _ = backtest_stock(df1h, df15, market, use_rsi_veto=False)
                    rv, _, _ = backtest_stock(df1h, df15, market, use_rsi_veto=True)
                    base_agg.extend(rb); veto_agg.extend(rv)
                except Exception as e:
                    print(f"    {stock}: ERROR - {e}")

            print()
            summarize(base_agg, "CURRENT (no veto)  ")
            summarize(veto_agg, "RSI VETO (skip extremes)")
            if base_agg and veto_agg:
                cut = len(base_agg) - len(veto_agg)
                print(f"    -> RSI veto removed {cut} trades "
                      f"({100*cut/len(base_agg):.1f}% of sample)")
            print()
        print("Reference (these stocks, these periods): bull ~+0.69%/trade,")
        print("bear ~+0.38%/trade. Remember: gross, before costs. Validate on")
        print("more stocks/years before trusting. Double-digit numbers = bad data.")