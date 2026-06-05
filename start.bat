@echo off
REM ============================================================
REM  Momentum Backtester - one-click launcher
REM  Double-click this file to start the web app.
REM ============================================================
setlocal
cd /d "%~dp0"

REM --- 1. make sure Python is available ---
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found on your PATH.
  echo Install Python 3 from https://www.python.org/downloads/ then re-run this.
  echo.
  pause
  exit /b 1
)

REM --- 2. install dependencies the first time (only if missing) ---
python -c "import flask, dotenv" >nul 2>nul
if errorlevel 1 (
  echo Installing dependencies ^(first run only^)...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] Dependency install failed - see the messages above.
    echo.
    pause
    exit /b 1
  )
)

REM --- 3. make sure keys exist ---
if not exist ".env" (
  echo [ERROR] No .env file found.
  echo Copy .env.example to .env and paste your Alpaca keys, then re-run this.
  echo.
  pause
  exit /b 1
)

REM --- 4. launch the server in its own window and open the browser ---
echo Starting Momentum Backtester...
start "Momentum Backtester" python app.py
timeout /t 3 >nul
start "" http://127.0.0.1:5000

echo.
echo  The server is running in the "Momentum Backtester" window.
echo  Your browser should open at http://127.0.0.1:5000
echo  To stop it, close that server window (or press Ctrl+C in it).
echo.
timeout /t 5 >nul
endlocal
