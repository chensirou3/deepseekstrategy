@echo off
cd /d "%~dp0"
mt5_live_runner.exe --execute --skip-seen --symbols AUDUSD,BTCUSD,ETHUSD,EURUSD,GBPUSD,NZDUSD,USDCAD,USDCHF,USDJPY,XAGUSD,XAUUSD --interval-seconds 300
