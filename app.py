"""
Flask web app for the momentum backtester.

  GET  /                    -> parameter form (every input variable, pre-filled)
  POST /run                 -> starts a backtest in the background, returns {job_id}
  GET  /progress/<job_id>   -> JSON progress (drives the live progress bar)
  GET  /results/<job_id>    -> the dashboard for a finished run
  GET  /download/<job_id>.csv -> that run's full trade log

Run it:   python app.py    then open http://127.0.0.1:5000
"""

import io
import csv
import os
import uuid
import threading
from collections import OrderedDict

from dotenv import load_dotenv
from flask import (Flask, render_template, request, Response, jsonify,
                   redirect, url_for)

from data import DataClient
from engine import BacktestConfig, run_backtest

load_dotenv()

# Anchor templates/static to this file so the app works no matter what working
# directory it's launched from (e.g. `python -c "import app; app.app.run()"`).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, "templates"),
            static_folder=os.path.join(BASE_DIR, "static"))

# In-memory job registry. Fine for a local single-user tool.
JOBS = OrderedDict()
JOBS_LOCK = threading.Lock()
MAX_JOBS = 20


# ---------- helpers ----------
def build_client(feed):
    key = os.getenv("ALPACA_KEY")
    secret = os.getenv("ALPACA_SECRET")
    base = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    if not key or not secret or key == "your_key_here":
        return None
    return DataClient(key, secret, base_url=base, feed=feed)


def parse_config(form):
    """Turn the submitted form into a BacktestConfig (with safe fallbacks)."""
    cfg = BacktestConfig()

    def num(name, default, cast=float):
        v = (form.get(name) or "").strip()
        if v == "":
            return default
        try:
            return cast(v)
        except ValueError:
            return default

    def flag(name):
        return form.get(name) in ("on", "true", "1", "yes")

    def text(name, default):
        v = (form.get(name) or "").strip()
        return v if v else default

    stocks = [s.strip().upper()
              for s in (form.get("stocks") or "").replace("\n", ",").split(",")
              if s.strip()]
    if stocks:
        cfg.stocks = stocks

    cfg.start = text("start", cfg.start)
    cfg.end = text("end", cfg.end)
    cfg.market_proxy = text("market_proxy", cfg.market_proxy).upper()
    cfg.feed = text("feed", cfg.feed)
    cfg.entry_tf = text("entry_tf", cfg.entry_tf)
    cfg.confirm_tf = text("confirm_tf", cfg.confirm_tf)

    cfg.regime_ma = num("regime_ma", cfg.regime_ma, int)
    cfg.regime_buffer = num("regime_buffer", cfg.regime_buffer)

    cfg.macd_fast = num("macd_fast", cfg.macd_fast, int)
    cfg.macd_slow = num("macd_slow", cfg.macd_slow, int)
    cfg.macd_signal = num("macd_signal", cfg.macd_signal, int)
    cfg.rsi_period = num("rsi_period", cfg.rsi_period, int)
    cfg.atr_period = num("atr_period", cfg.atr_period, int)

    cfg.use_rsi_veto = flag("use_rsi_veto")
    cfg.rsi_long_veto = num("rsi_long_veto", cfg.rsi_long_veto)
    cfg.rsi_short_veto = num("rsi_short_veto", cfg.rsi_short_veto)
    cfg.use_volume_filter = flag("use_volume_filter")
    cfg.volume_ma = num("volume_ma", cfg.volume_ma, int)
    cfg.volume_mult = num("volume_mult", cfg.volume_mult)

    cfg.stop_type = text("stop_type", cfg.stop_type)
    cfg.stop_pct = num("stop_pct", cfg.stop_pct)
    cfg.atr_mult = num("atr_mult", cfg.atr_mult)
    cfg.use_take_profit = flag("use_take_profit")
    cfg.take_profit_pct = num("take_profit_pct", cfg.take_profit_pct)
    cfg.max_hold_bars = num("max_hold_bars", cfg.max_hold_bars, int)

    cfg.commission_pct = num("commission_pct", cfg.commission_pct)
    cfg.slippage_pct = num("slippage_pct", cfg.slippage_pct)
    cfg.spread_pct = num("spread_pct", cfg.spread_pct)
    cfg.financing_daily_pct = num("financing_daily_pct", cfg.financing_daily_pct)

    cfg.starting_capital = num("starting_capital", cfg.starting_capital)
    cfg.position_pct = num("position_pct", cfg.position_pct)
    cfg.max_concurrent = num("max_concurrent", cfg.max_concurrent, int)
    cfg.oos_split = num("oos_split", cfg.oos_split)
    return cfg


def _trim_jobs():
    while len(JOBS) > MAX_JOBS:
        JOBS.popitem(last=False)


def _run_job(job_id, cfg, client):
    def progress(done, total, msg):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is not None:
                job["done"], job["total"], job["message"] = done, total, msg

    try:
        results = run_backtest(cfg, client, progress=progress)
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return
            if results.get("error"):
                job["status"], job["error"] = "error", results["error"]
            else:
                job["status"] = "done"
                job["results"] = results
                job["message"] = "Done."
                job["done"] = job["total"]
    except Exception as e:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is not None:
                job["status"], job["error"] = "error", str(e)


# ---------- Jinja filter: format numbers, blank out None/NaN ----------
@app.template_filter("num")
def _num_filter(v, dp=2):
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if f != f:  # NaN
        return "—"
    return f"{f:,.{dp}f}"


# ---------- routes ----------
@app.route("/__debug_paths")
def __debug_paths():
    import sys
    tdir = app.template_folder
    try:
        listing = os.listdir(tdir)
    except Exception as e:
        listing = f"listdir error: {e!r}"
    return jsonify({
        "app_file": __file__,
        "base_dir": BASE_DIR,
        "cwd": os.getcwd(),
        "template_folder": tdir,
        "template_folder_exists": os.path.isdir(tdir),
        "template_listing": listing,
        "results_isfile": os.path.isfile(os.path.join(tdir, "results.html")),
        "argv": sys.argv,
    })


@app.route("/")
def index():
    return render_template("index.html", cfg=BacktestConfig(),
                           keys_ok=build_client("iex") is not None)


@app.route("/run", methods=["POST"])
def run():
    cfg = parse_config(request.form)
    client = build_client(cfg.feed)
    if client is None:
        return jsonify({"error": "No Alpaca keys found. Add them to your .env file."}), 400

    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "running", "done": 0, "total": len(cfg.stocks) + 1,
            "message": "Starting...", "stocks": list(cfg.stocks),
            "error": None, "results": None,
        }
        _trim_jobs()
    threading.Thread(target=_run_job, args=(job_id, cfg, client), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/progress/<job_id>")
def progress(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify({"status": "missing"}), 404
        done, total = job["done"], max(job["total"], 1)
        return jsonify({
            "status": job["status"],
            "done": done, "total": total,
            "percent": round(100 * done / total),
            "message": job["message"],
            "error": job["error"],
            "stocks": job["stocks"],
            "completed_syms": max(done - 1, 0),  # regime step is index 0
        })


@app.route("/results/<job_id>")
def results(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("results") is None:
        return redirect(url_for("index"))
    return render_template("results.html", r=job["results"],
                           cfg=job["results"]["config"], job_id=job_id)


@app.route("/download/<job_id>.csv")
def download_csv(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    results = job.get("results") if job else None
    if not results or not results.get("trades"):
        return Response("no trades to download", mimetype="text/plain")

    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["symbol", "direction", "entry_time", "exit_time", "entry_price",
                "exit_price", "bars_held", "nights", "exit_reason",
                "gross_pct", "cost_pct", "net_pct"])
    for t in results["trades"]:
        w.writerow([
            t["symbol"], t["direction"], t["entry_time"].isoformat(),
            t["exit_time"].isoformat(), round(t["entry_price"], 4),
            round(t["exit_price"], 4), t["bars_held"], t["nights"],
            t["exit_reason"], round(t["gross_pct"], 4),
            round(t["cost_pct"], 4), round(t["net_pct"], 4),
        ])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=trades.csv"})


if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)
