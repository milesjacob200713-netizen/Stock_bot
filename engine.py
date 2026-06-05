"""
Improved momentum backtest engine.

Builds on the original 1-hour MACD strategy (regime from QQQ, 15m confirmation,
hybrid MACD/stop exit) and adds the accuracy upgrades:

  * REALISTIC COSTS  - commission, slippage, spread (per side) and overnight
                       financing are subtracted from every trade, so the
                       per-trade edge shown is net, not the optimistic gross.
  * ATR STOPS        - volatility-scaled stops as an alternative to the fixed %.
  * MORE FILTERS     - optional volume filter + RSI veto + fully configurable
                       MACD / RSI / ATR periods (the tuning knobs).
  * VALIDATION       - optional out-of-sample split reports in-sample vs held-out
                       performance separately, so you can see overfitting.
  * METRICS          - equity curve, total return, max drawdown, Sharpe,
                       profit factor and a full trade log.

Every tunable lives in BacktestConfig, so the web form (or a CLI) fully drives it.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from data import DataClient


# ============================================================
# CONFIG - every input variable the strategy understands
# ============================================================
@dataclass
class BacktestConfig:
    # --- universe / data ---
    stocks: list = field(default_factory=lambda: ["NVDA", "GOOGL", "MU", "AMZN", "AVGO", "AMD"])
    start: str = "2024-01-01"
    end: str = "2025-12-31"
    market_proxy: str = "QQQ"
    feed: str = "iex"
    entry_tf: str = "1Hour"        # the trigger timeframe
    confirm_tf: str = "15Min"      # the entry-timing confirmation timeframe

    # --- market regime (read from market_proxy) ---
    regime_ma: int = 200
    regime_buffer: float = 0.02

    # --- indicators ---
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    atr_period: int = 14

    # --- entry filters ---
    use_rsi_veto: bool = False
    rsi_long_veto: float = 80.0    # skip longs when RSI above this
    rsi_short_veto: float = 20.0   # skip shorts when RSI below this
    use_volume_filter: bool = False
    volume_ma: int = 20
    volume_mult: float = 1.0       # require volume > mult * volume MA at entry

    # --- exit ---
    stop_type: str = "fixed"       # "fixed" (percent) or "atr"
    stop_pct: float = 1.0
    atr_mult: float = 1.5
    use_take_profit: bool = False
    take_profit_pct: float = 2.0
    max_hold_bars: int = 200

    # --- costs (percent) ---
    commission_pct: float = 0.0    # per side
    slippage_pct: float = 0.02     # per side
    spread_pct: float = 0.01       # per side (half-spread)
    financing_daily_pct: float = 0.02   # per overnight held, on notional

    # --- capital / position sizing ---
    starting_capital: float = 10000.0
    position_pct: float = 20.0     # % of equity put into each position (shared cash)
    max_concurrent: int = 5        # cap on positions open at the same time

    # --- validation ---
    oos_split: float = 0.0         # fraction of the date range held out (0 = off)


# ============================================================
# INDICATORS
# ============================================================
def macd(prices, fast, slow, signal):
    ef = prices.ewm(span=fast, adjust=False).mean()
    es = prices.ewm(span=slow, adjust=False).mean()
    line = ef - es
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig


def rsi(prices, period):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    ru = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rd = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return 100 - (100 / (1 + ru / rd))


def atr(df, period):
    h, l, c = df["high"], df["low"], df["close"]
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


# ============================================================
# MARKET REGIME  (up -> longs only, down -> shorts only)
# ============================================================
def market_regime(client, cfg):
    lookback = (datetime.strptime(cfg.start, "%Y-%m-%d")
                - timedelta(days=cfg.regime_ma + 150)).strftime("%Y-%m-%d")
    daily = client.get_bars(cfg.market_proxy, "1Day", lookback, cfg.end, cfg.feed)
    if daily is None or daily.empty:
        return {}
    daily = daily.copy()
    daily["ma"] = daily["close"].rolling(cfg.regime_ma).mean()
    daily = daily.dropna(subset=["ma"])
    if daily.empty:
        return {}

    upper = (daily["ma"] * (1 + cfg.regime_buffer)).values
    lower = (daily["ma"] * (1 - cfg.regime_buffer)).values
    closes = daily["close"].values
    regimes, cur = [], ("up" if closes[0] >= daily["ma"].iloc[0] else "down")
    for i in range(len(daily)):
        if closes[i] > upper[i]:
            cur = "up"
        elif closes[i] < lower[i]:
            cur = "down"
        regimes.append(cur)
    # Map each trading day to the regime known as of the PRIOR day's close.
    # An intraday entry on day D must not peek at D's own (not-yet-final) close,
    # which is what regimes[D] is built from. So day D uses regimes[D-1].
    dates = [ix.date() for ix in daily.index]
    regime_map = {dates[i]: regimes[i - 1] for i in range(1, len(dates))}
    if dates:
        regime_map.setdefault(dates[0], regimes[0])  # first day has no prior; best-effort
    return regime_map


# ============================================================
# TRADE SIMULATION (hybrid exit + costs)
# ============================================================
def _make_trade(df, pos, j, entry, exit_price, direction, reason, cfg):
    entry_time = df.index[pos]
    exit_time = df.index[j]
    if direction == "long":
        gross = 100 * (exit_price / entry - 1)
    else:
        gross = 100 * (entry / exit_price - 1)

    nights = max((exit_time.date() - entry_time.date()).days, 0)
    cost = (2 * (cfg.commission_pct + cfg.slippage_pct + cfg.spread_pct)
            + cfg.financing_daily_pct * nights)
    return {
        "symbol": None,  # filled in by caller
        "direction": direction,
        "entry_time": entry_time,
        "exit_time": exit_time,
        "entry_price": float(entry),
        "exit_price": float(exit_price),
        "bars_held": int(j - pos),
        "nights": int(nights),
        "exit_reason": reason,
        "gross_pct": float(gross),
        "cost_pct": float(cost),
        "net_pct": float(gross - cost),
    }


def _run_trade(df, macd_line, sig_line, atr_series, pos, direction, cfg):
    entry = df["close"].iloc[pos]

    # stop distance: ATR-scaled or a fixed percent of price
    if cfg.stop_type == "atr" and not np.isnan(atr_series.iloc[pos]):
        stop_dist = cfg.atr_mult * atr_series.iloc[pos]
    else:
        stop_dist = entry * cfg.stop_pct / 100.0

    if direction == "long":
        stop = entry - stop_dist
        tp = entry * (1 + cfg.take_profit_pct / 100) if cfg.use_take_profit else None
    else:
        stop = entry + stop_dist
        tp = entry * (1 - cfg.take_profit_pct / 100) if cfg.use_take_profit else None

    has_open = "open" in df.columns
    end = min(pos + 1 + cfg.max_hold_bars, len(df))
    for j in range(pos + 1, end):
        lo, hi, cl = df["low"].iloc[j], df["high"].iloc[j], df["close"].iloc[j]
        op = df["open"].iloc[j] if has_open else cl
        if direction == "long":
            if lo <= stop:
                # a gap-down opens past the stop -> you fill at the (worse) open
                return _make_trade(df, pos, j, entry, min(stop, op), direction, "stop", cfg)
            if tp is not None and hi >= tp:
                # a gap-up opens past the target -> fill at the (better) open
                return _make_trade(df, pos, j, entry, max(tp, op), direction, "target", cfg)
            if macd_line.iloc[j - 1] >= sig_line.iloc[j - 1] and macd_line.iloc[j] < sig_line.iloc[j]:
                return _make_trade(df, pos, j, entry, cl, direction, "macd", cfg)
        else:
            if hi >= stop:
                # a gap-up against a short opens past the stop -> fill at the worse open
                return _make_trade(df, pos, j, entry, max(stop, op), direction, "stop", cfg)
            if tp is not None and lo <= tp:
                return _make_trade(df, pos, j, entry, min(tp, op), direction, "target", cfg)
            if macd_line.iloc[j - 1] <= sig_line.iloc[j - 1] and macd_line.iloc[j] > sig_line.iloc[j]:
                return _make_trade(df, pos, j, entry, cl, direction, "macd", cfg)

    # ran out of time -> force close at the last available bar
    last = df["close"].iloc[end - 1]
    return _make_trade(df, pos, end - 1, entry, last, direction, "time", cfg)


# ============================================================
# BACKTEST ONE STOCK
# ============================================================
def backtest_stock(symbol, df_entry, df_confirm, regime_map, cfg):
    close = df_entry["close"]
    macd_line, sig_line = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    rsi_series = rsi(close, cfg.rsi_period)
    atr_series = atr(df_entry, cfg.atr_period)

    above = macd_line > sig_line
    prev_above = above.shift(1, fill_value=False)   # keeps dtype bool (pandas-3 safe)
    cross_up = above & (~prev_above)
    cross_dn = (~above) & prev_above

    cmacd, csig = macd(df_confirm["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    confirm_bull = cmacd > csig
    cidx = df_confirm.index

    regime = pd.Series(df_entry.index.date, index=df_entry.index).map(regime_map)

    if cfg.use_volume_filter and "volume" in df_entry:
        vol_ma = df_entry["volume"].rolling(cfg.volume_ma).mean()
        vol_ok = df_entry["volume"] > cfg.volume_mult * vol_ma
    else:
        vol_ok = pd.Series(True, index=df_entry.index)

    def confirm(ts, want_bull):
        loc = cidx.searchsorted(ts, side="right") - 1   # no look-ahead
        return loc >= 0 and bool(confirm_bull.iloc[loc]) == want_bull

    trades = []
    n = len(df_entry)

    for ix in df_entry.index[cross_up]:
        pos = df_entry.index.get_loc(ix)
        if pos + 2 < n and regime.iloc[pos] == "up" and confirm(ix, True) and bool(vol_ok.iloc[pos]):
            if cfg.use_rsi_veto and rsi_series.iloc[pos] > cfg.rsi_long_veto:
                continue
            t = _run_trade(df_entry, macd_line, sig_line, atr_series, pos, "long", cfg)
            t["symbol"] = symbol
            trades.append(t)

    for ix in df_entry.index[cross_dn]:
        pos = df_entry.index.get_loc(ix)
        if pos + 2 < n and regime.iloc[pos] == "down" and confirm(ix, False) and bool(vol_ok.iloc[pos]):
            if cfg.use_rsi_veto and rsi_series.iloc[pos] < cfg.rsi_short_veto:
                continue
            t = _run_trade(df_entry, macd_line, sig_line, atr_series, pos, "short", cfg)
            t["symbol"] = symbol
            trades.append(t)

    return trades


# ============================================================
# METRICS
# ============================================================
def _empty_metrics(starting_capital=0.0):
    return {
        "trades": 0, "trades_taken": 0, "trades_skipped": 0,
        "longs": 0, "shorts": 0, "win_rate": 0.0,
        "avg_win": 0.0, "avg_loss": 0.0, "payoff": None, "profit_factor": None,
        "avg_trade_net": 0.0, "avg_trade_gross": 0.0, "avg_cost": 0.0,
        "total_return": 0.0, "max_drawdown": 0.0, "sharpe": None,
        "final_equity": float(starting_capital), "broken_data_warning": False,
        "equity_curve": [],
    }


def simulate_portfolio(trades, starting_capital, position_pct, max_concurrent):
    """Event-driven portfolio: every position draws from ONE shared cash balance,
    is sized at `position_pct` of current equity, and at most `max_concurrent` can
    be open at once. Trades that overlap in time therefore compete for the same
    capital instead of each compounding the full balance (which was the old bug
    that wildly inflated returns).

    Returns (equity_points, final_equity, max_drawdown_pct, taken, skipped).
    Equity is marked on each exit, since realized P&L only changes the balance
    when a position closes.
    """
    cap = max_concurrent if (max_concurrent and max_concurrent > 0) else len(trades)
    frac = max(position_pct, 0.0) / 100.0

    # entry/exit events in time order; exits (0) before entries (1) on the same
    # timestamp so capital freed by a close can be redeployed on that bar.
    events = []
    for i, t in enumerate(trades):
        events.append((t["entry_time"], 1, i))
        events.append((t["exit_time"], 0, i))
    events.sort(key=lambda e: (e[0], e[1]))

    cash = float(starting_capital)
    open_pos = {}                      # trade idx -> invested cost basis
    pts, peak, max_dd = [], float(starting_capital), 0.0
    taken = skipped = 0

    def equity():
        return cash + sum(open_pos.values())

    for ts, kind, i in events:
        if kind == 1:                  # entry
            if len(open_pos) >= cap:
                skipped += 1
                continue
            alloc = min(equity() * frac, cash)
            if alloc <= 0:             # no free cash -> can't take it
                skipped += 1
                continue
            cash -= alloc
            open_pos[i] = alloc
            taken += 1
            continue                   # equity unchanged at entry; nothing to plot
        # exit
        if i in open_pos:
            invested = open_pos.pop(i)
            cash += invested * (1 + trades[i]["net_pct"] / 100.0)
        eq = equity()
        pts.append((ts, eq))
        peak = max(peak, eq)
        if peak > 0:
            max_dd = min(max_dd, (eq - peak) / peak)

    return pts, equity(), 100.0 * max_dd, taken, skipped


def compute_metrics(trades, starting_capital, position_pct=100.0, max_concurrent=1):
    if not trades:
        return _empty_metrics(starting_capital)

    df = pd.DataFrame(trades).sort_values("entry_time").reset_index(drop=True)
    net = df["net_pct"].values
    gross = df["gross_pct"].values

    wins = net[net > 0]
    losses = net[net <= 0]
    win_rate = 100 * len(wins) / len(net)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    payoff = (avg_win / abs(avg_loss)) if avg_loss != 0 else None
    profit_factor = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else None

    # realistic equity curve: positions share one cash balance and compete for it
    # (see simulate_portfolio). Marked on exits, in chronological order.
    pts, final_equity, max_dd, taken, skipped = simulate_portfolio(
        trades, starting_capital, position_pct, max_concurrent)
    total_return = 100 * (final_equity / starting_capital - 1) if starting_capital else 0.0

    if pts:
        start_t = df["entry_time"].min()
        equity_curve = [{"t": start_t.isoformat(), "v": float(starting_capital)}]
        equity_curve += [{"t": t.isoformat(), "v": float(v)} for t, v in pts]
    else:
        equity_curve = []

    # annualized Sharpe (per-trade based — a signal-quality measure, independent
    # of position sizing)
    span_days = (df["exit_time"].max() - df["entry_time"].min()).days or 1
    trades_per_year = len(net) / (span_days / 365.25)
    std = float(net.std(ddof=1)) if len(net) > 1 else 0.0
    sharpe = (float(net.mean()) / std * np.sqrt(trades_per_year)) if std > 0 else None

    return {
        "trades": int(len(net)),
        "trades_taken": int(taken),
        "trades_skipped": int(skipped),
        "longs": int((df["direction"] == "long").sum()),
        "shorts": int((df["direction"] == "short").sum()),
        "win_rate": float(win_rate),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "profit_factor": float(profit_factor) if profit_factor is not None else None,
        "avg_trade_net": float(net.mean()),
        "avg_trade_gross": float(gross.mean()),
        "avg_cost": float(df["cost_pct"].mean()),
        "total_return": float(total_return),
        "max_drawdown": float(max_dd),
        "sharpe": float(sharpe) if sharpe is not None else None,
        "final_equity": float(final_equity),
        # sanity flag from the original strategy notes
        "broken_data_warning": bool(avg_win > 15),
        "equity_curve": equity_curve,
    }


def _split_date(start, end, oos_split):
    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()
    days = (e - s).days
    return s + timedelta(days=int(days * (1 - oos_split)))


# ============================================================
# RUN THE WHOLE BACKTEST
# ============================================================
def run_backtest(cfg, client, progress=None):
    """Run the full backtest. `progress(done, total, message)` is called as the
    run advances so a UI can show a live progress bar."""
    def report(done, total, msg):
        if progress:
            try:
                progress(done, total, msg)
            except Exception:
                pass  # progress reporting must never break a run

    total = len(cfg.stocks) + 1   # regime load + one step per stock
    report(0, total, f"Loading market regime ({cfg.market_proxy})...")

    regime_map = market_regime(client, cfg)
    if not regime_map:
        return {"error": f"Could not load regime data for {cfg.market_proxy}. "
                         "Check your keys, the date range, and the feed."}

    all_trades, per_stock, errors = [], {}, {}
    completed = 1
    report(completed, total, "Market regime loaded.")
    for i, sym in enumerate(cfg.stocks):
        report(completed, total, f"Backtesting {sym}  ({i + 1}/{len(cfg.stocks)})...")
        try:
            df_entry = client.get_bars(sym, cfg.entry_tf, cfg.start, cfg.end, cfg.feed)
            df_confirm = client.get_bars(sym, cfg.confirm_tf, cfg.start, cfg.end, cfg.feed)
            if df_entry is None or df_entry.empty or df_confirm is None or df_confirm.empty:
                errors[sym] = "missing / empty data"
            else:
                trades = backtest_stock(sym, df_entry, df_confirm, regime_map, cfg)
                all_trades.extend(trades)
                per_stock[sym] = compute_metrics(
                    trades, cfg.starting_capital, cfg.position_pct, cfg.max_concurrent)
        except Exception as e:
            errors[sym] = str(e)
        completed += 1
        report(completed, total, f"Finished {sym}.")

    report(total, total, "Computing metrics...")
    overall = compute_metrics(
        all_trades, cfg.starting_capital, cfg.position_pct, cfg.max_concurrent)

    # out-of-sample validation split
    oos = None
    if cfg.oos_split and 0 < cfg.oos_split < 1 and all_trades:
        cutoff = _split_date(cfg.start, cfg.end, cfg.oos_split)
        is_trades = [t for t in all_trades if t["entry_time"].date() < cutoff]
        oos_trades = [t for t in all_trades if t["entry_time"].date() >= cutoff]
        oos = {
            "cutoff": cutoff.isoformat(),
            "in_sample": compute_metrics(
                is_trades, cfg.starting_capital, cfg.position_pct, cfg.max_concurrent),
            "out_of_sample": compute_metrics(
                oos_trades, cfg.starting_capital, cfg.position_pct, cfg.max_concurrent),
        }

    report(total, total, "Done.")
    return {
        "config": asdict(cfg),
        "overall": overall,
        "per_stock": per_stock,
        "oos": oos,
        "errors": errors,
        "trades": all_trades,
    }
