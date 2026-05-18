@echo off
cd /d "%~dp0"
python mt5_live_runner_news_memory.py --execute --skip-seen --interval-seconds 300
pause
