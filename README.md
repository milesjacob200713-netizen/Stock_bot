# Momentum Backtester

A web-driven backtester for the 1-hour MACD momentum strategy (market regime from
QQQ, 15-minute entry confirmation, hybrid MACD/stop exit). Set every parameter in a
browser form, run the backtest, and read the results off a dashboard.

## What's new vs the original script

- **Web UI** — configure and run from a form; view an equity curve, stat cards,
  per-stock breakdown, and a full trade log. (`app.py`, `templates/`)
- **Realistic costs** — commission, slippage, half-spread (per side) and overnight
  financing are subtracted from every trade, so the per-trade edge shown is *net*.
- **ATR stops** — volatility-scaled stops as an alternative to the fixed % stop.
- **More filters / tuning knobs** — optional volume filter, RSI veto, and fully
  configurable MACD / RSI / ATR periods and timeframes.
- **Out-of-sample validation** — hold out the tail of the date range and compare
  in-sample vs out-of-sample to spot overfitting.
- **Reliable data** — `data.py` retries with backoff and caches every request to
  `cache/`, so re-runs are instant and never re-trigger Alpaca's rate limiter
  (the cause of the original's corrupted bear-period results).
- **Secrets in `.env`** — keys are no longer hard-coded in source.

## Setup

```powershell
pip install -r requirements.txt
copy .env.example .env      # then edit .env and paste your Alpaca keys
```

> Your old keys were moved into `.env` so it runs immediately — but since they were
> previously in plain text, **rotate them in the Alpaca dashboard**.

## Run

```powershell
python app.py
```

Then open <http://127.0.0.1:5000>, set your parameters, and click **Run backtest**.
The first run fetches data from Alpaca (~10–60s); repeat runs are served from cache.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Flask web app: form → run → dashboard |
| `engine.py` | Strategy, costs, metrics, validation (all params in `BacktestConfig`) |
| `data.py` | Cached, retry-wrapped Alpaca bar fetching |
| `templates/` | `index.html` (form), `results.html` (dashboard) |
| `static/style.css` | Dashboard styling |
| `backtest_rsiveto80 - Copy.py` | The original script (kept for reference) |

## Reality check

Gross figures are before costs; net includes the cost model above. Per-trade edge on
this kind of strategy is fractions of a % to a few %. Any double-digit average win
means **broken/incomplete data**, not a real result — the dashboard flags it.
