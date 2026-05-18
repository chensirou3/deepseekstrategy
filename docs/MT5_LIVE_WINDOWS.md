# Windows MT5 Live Trading

`live_mt5_windows/` contains the Windows-side MT5 live/shadow trading tools.

## Programs

```text
mt5_live_runner.py                  Original 1h technical-only live runner.
mt5_live_runner_news_memory.py       1h batch news + macro + memory long/short runner.
mt5_live_healthcheck.py              Environment and MT5 connectivity check.
send_mt5_discord_report.py           Chinese Discord status report.
install_server_tasks.ps1             Windows Scheduled Task installer.
start_live_shadow.bat                Original runner shadow mode.
start_live_execute.bat               Original runner execute mode.
start_news_memory_shadow.bat         News/memory runner shadow mode.
start_news_memory_execute.bat        News/memory runner execute mode.
run_healthcheck.bat                  Manual health check.
send_report_once.bat                 Send one Discord report.
.env.example                         Environment variable template.
```

## Environment

Create a private file at:

```text
live_runtime\.env
```

Example:

```text
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_MODEL=deepseek-v4-pro
ALPHAVANTAGE_API_KEY=your_alphavantage_api_key
MT5_LOGIN=0
MT5_PASSWORD=your_mt5_password
MT5_SERVER=Exness-MT5Trial5
MT5_TERMINAL_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
DISCORD_WEBHOOK_URL=your_discord_webhook_url
ECONOMIC_CALENDAR_PROVIDER_URL=
OPTIONS_DATA_PROVIDER_URL=
ETF_FLOW_PROVIDER_URL=
```

Never commit `live_runtime\.env`, logs, reports, cache files, account passwords, API keys, or webhook URLs.

## News/Memory Runner

The current advanced live runner is:

```powershell
python mt5_live_runner_news_memory.py --execute --skip-seen --interval-seconds 300
```

Use shadow mode first:

```powershell
.\start_news_memory_shadow.bat
```

Use execute mode only after checking account, symbols, and logs:

```powershell
.\start_news_memory_execute.bat
```

The runner checks every 300 seconds, but only makes one batch decision for a newly closed 1h MT5 candle.

## Decision Inputs

The news/memory runner sends one batch request for all configured symbols. The model receives:

- MT5 candles: `15m`, `1h`, `4h`, `1d`
- Technical features: EMA, MACD, RSI, Bollinger Bands, ATR, ADX, KAMA, returns, volatility, breakout labels, volume surge
- Blue/Yellow Ladder features: fast/slow EMA high-low bands, EMA100/EMA200, band position, slopes, bias, structure
- Alpha Vantage news sentiment
- Alpha Vantage macro indicators: Fed effective rate, CPI, inflation, unemployment, nonfarm payrolls, real GDP, retail sales, durable goods
- US Treasury curve: 3M, 2Y, 5Y, 10Y, 30Y and curve spreads
- Market risk: DXY and VIX via Yahoo chart data
- CFTC COT positioning for gold, silver, US dollar index, major FX, and bitcoin
- Crypto market/on-chain proxy data via CoinGecko
- Compressed memory from previous portfolio and symbol decisions
- Explicit unavailable-data slots for sources that are not configured yet

## Decision Output

The model must return one decision per symbol:

```json
{
  "symbol": "BTCUSD",
  "side": "sell",
  "target_position_fraction": -0.2,
  "confidence": 0.85,
  "thesis": "...",
  "evidence": ["..."],
  "risk_flags": ["..."],
  "news_note": "...",
  "invalidation_condition": "...",
  "memory_note": "...",
  "decision_audit": {
    "technical_score": -0.6,
    "news_score": -0.2,
    "macro_score": -0.3,
    "cot_score": 0.1,
    "memory_score": -0.4,
    "risk_score": 0.3,
    "final_score": -0.5,
    "main_driver": "technical",
    "conflicts": ["..."],
    "why_not_opposite": "...",
    "what_would_change_my_mind": ["..."]
  }
}
```

`target_position_fraction` is signed:

- Positive means long exposure.
- Negative means short exposure.
- Zero means flat.

## Risk Controls

Current built-in limits:

```text
max_position_fraction      0.20 per symbol
max_total_exposure         1.00 total absolute notional exposure
min_confidence_for_entry   0.70
max_atr_pct_for_entry      0.08
min_position_change        0.05
```

The account may have high broker leverage, but the runner sizes orders by notional exposure against account equity.

## Logs

Runtime logs are written under:

```text
live_logs\
```

Important files:

```text
mt5_news_memory_runs.jsonl
mt5_news_memory_decisions.jsonl
mt5_news_memory_audit.jsonl
mt5_news_memory_batch_responses.jsonl
mt5_news_memory_errors.jsonl
mt5_news_memory_snapshots.jsonl
mt5_macro_snapshots.jsonl
```

State is written under:

```text
live_runtime\mt5_news_memory_state.json
```

These files are runtime artifacts and should not be committed.

## Operational Checks

Before execute mode:

- Confirm no other local or server live runner is active.
- Confirm MT5 is logged into the intended account.
- Confirm unexpected old positions are closed or intentionally retained.
- Run shadow mode for at least one closed 1h candle.
- Check `mt5_news_memory_errors.jsonl`.
- Check `mt5_news_memory_audit.jsonl` to verify the model is producing structured audit fields.

To stop a manually started process:

```powershell
Stop-Process -Id <PID>
```

If running via Windows Scheduled Task, stop the task instead:

```powershell
Stop-ScheduledTask -TaskName "AgentTrading-LiveRunner"
```
