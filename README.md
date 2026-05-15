# DeepSeek Strategy / Agent Trading Lab

基于 DeepSeek API 的量化多 Agent 研究项目。当前仓库重点是无新闻版本的研究闭环：

- 读取服务器上的只读行情数据
- 清洗并标准化 OHLCV
- 生成技术指标和结构化特征
- 构造 Agent 可读状态
- 使用 DeepSeek 进行逐 K 线或组合级决策
- 执行研究型回测、风控检查、审计记录和 Discord 监控
- 提供 Windows MT5 实盘测试源码

本仓库不是一个可直接用于真实资金自动交易的生产系统。当前实盘相关代码仍属于小资金/模拟/灰度测试阶段。

## 当前架构

```text
source market data (read-only)
  -> data cleaning
  -> technical features
  -> aligned multi-timeframe state
  -> DeepSeek technical / memory agent
  -> risk guard
  -> research execution simulator
  -> audit, reports, Discord monitor
```

核心模块：

- `src/agent_trading_lab/data/`：数据目录扫描、清洗、校验
- `src/agent_trading_lab/features/`：技术指标、Ladder 结构指标、多周期对齐
- `src/agent_trading_lab/agents/`：规则 Agent、DeepSeek Agent、batch memory Agent
- `src/agent_trading_lab/memory/`：分层记忆状态
- `src/agent_trading_lab/risk/`：确定性风控闸门
- `src/agent_trading_lab/backtest/`：研究型事件回测循环
- `src/agent_trading_lab/llm/`：DeepSeek OpenAI-compatible API 封装
- `live_mt5_windows/`：Windows + MT5 实盘测试源码

## 不提交的内容

`.gitignore` 默认排除：

- `.env`、API key、MT5 密码、Discord webhook
- `data/processed/`、`data/features/`、`data/audit/`、`data/cache/`
- `logs/`、`reports/`、历史归档
- `.venv/`、`__pycache__/`
- Windows 打包产物、EXE、运行时状态

原始行情数据应放在服务器外部只读目录，例如 `/home/chensirou/data`，不要提交到 GitHub。

## 安装

```bash
git clone git@github.com:chensirou3/deepseekstrategy.git
cd deepseekstrategy

python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

创建环境变量文件：

```bash
cp .env.example .env
```

`.env` 示例：

```bash
DEEPSEEK_API_KEY=
```

不要提交 `.env`。

## 数据准备

主配置文件在 `configs/` 下。服务器上原始数据目录由配置项控制：

```toml
[source.market_csv]
root = "/home/chensirou/data"
read_only = true
```

运行无新闻数据准备：

```bash
PYTHONPATH=src python scripts/run_no_news_preparation.py \
  --config configs/full_market_no_news.toml
```

这会生成项目内派生数据：

- `data/processed/market_bars/`
- `data/features/technical/`
- `data/features/aligned/`
- `data/labels/future_returns/`
- `data/state/latest_state.json`
- `reports/data_quality/`

这些输出默认不提交。

## 技术指标

当前技术特征包括：

- returns / log returns
- SMA / EMA
- MACD / MACD histogram / slope
- RSI / RSI zone
- Bollinger Band position / width
- ATR / ATR percent
- ADX / +DI / -DI
- KAMA / KAMA distance
- volatility regime
- volume z-score / volume surge
- breakout support/resistance
- gap/tradability state
- Blue/Yellow Ladder EMA high/low bands

Ladder 指标字段包括：

- `ladder_fast_upper/lower` = EMA(high/low, 25)
- `ladder_slow_upper/lower` = EMA(high/low, 90)
- `ladder_ema100/ema200`
- `ladder_bias`
- `ladder_price_zone`
- `ladder_structure`
- `ladder_ema100_200_regime`
- 到快/慢上下轨和 EMA100/EMA200 的距离
- 快/慢梯宽度和中线斜率
- `ladder_uptrend`
- `ladder_downtrend`

## 运行回测

普通 4h batch：

```bash
EXP=deepseek_v4pro_2023_$(date -u +%Y%m%dT%H%M%SZ)_4h_11symbols_batch

PYTHONPATH=src python scripts/run_research_loop.py \
  --config configs/full_market_no_news_4h_batch.toml \
  --agent deepseek_batch \
  --timeframe 4h \
  --context-timeframe 4h \
  --start 2023-01-01 \
  --end 2023-12-31 \
  --experiment-id "$EXP" \
  --max-live-calls-per-run -1 \
  --progress-path "reports/experiments/${EXP}_progress.jsonl" \
  --progress-every 10
```

带记忆的 4h batch：

```bash
EXP=deepseek_v4pro_2023_$(date -u +%Y%m%dT%H%M%SZ)_4h_11symbols_batch_memory

PYTHONPATH=src python scripts/run_research_loop.py \
  --config configs/full_market_no_news_4h_batch_memory.toml \
  --agent deepseek_batch_memory \
  --timeframe 4h \
  --context-timeframe 4h \
  --start 2023-01-01 \
  --end 2023-12-31 \
  --experiment-id "$EXP" \
  --max-live-calls-per-run -1 \
  --progress-path "reports/experiments/${EXP}_progress.jsonl" \
  --progress-every 10
```

2022 去加密货币压力测试：

```bash
scripts/launch_2022_no_crypto_memory.sh
```

该脚本会同时启动：

- 2022 no-crypto memory long-only
- 2022 no-crypto memory long-short

## 监控

生成 Discord 报告：

```bash
PYTHONPATH=src scripts/send_discord_backtest_report.py
```

需要环境变量：

```bash
DISCORD_WEBHOOK_URL=
```

脚本会自动把长报告切成多条消息，避免 Discord 2000 字符限制。

查看进程：

```bash
ps -p <PID> -o pid,etime,stat,rss,cmd
```

查看最新进度：

```bash
tail -n 5 reports/experiments/<experiment_id>_progress.jsonl
```

## Windows MT5 实盘测试

源码位于 `live_mt5_windows/`。

主要文件：

- `mt5_live_runner.py`：MT5 实盘/影子模式主循环
- `mt5_live_healthcheck.py`：环境检查
- `send_mt5_discord_report.py`：中文 Discord 状态报告
- `install_server_tasks.ps1`：Windows 计划任务安装
- `start_live_shadow.bat`：影子模式
- `start_live_execute.bat`：真实执行模式

详见 `docs/MT5_LIVE_WINDOWS.md`。

## 文档

- `docs/TECHNICAL_MANUAL.md`：完整技术细节和使用方式
- `docs/DATA_POLICY.md`：数据读写边界
- `docs/RESEARCH_LOOP.md`：研究型回测循环
- `docs/SCHEMAS.md`：核心数据对象
- `docs/DEEPSEEK_SETUP.md`：DeepSeek 配置

## 测试

```bash
PYTHONPATH=src pytest
```

测试不应依赖真实 API key。涉及 DeepSeek 的真实调用应通过显式脚本启动。

## 风险说明

- 历史回测结果不代表未来收益。
- LLM 可能受训练数据、提示词、采样、API 版本变化影响。
- 当前回测为研究执行模型，不等价于真实 MT5 成交。
- 实盘前必须独立验证保证金、滑点、点差、最小手数和最大风险。
- 不要同时在本机和服务器以 `--execute` 模式运行 MT5 实盘程序。
