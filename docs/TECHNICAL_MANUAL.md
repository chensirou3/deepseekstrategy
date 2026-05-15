# DeepSeek Strategy 技术手册

本文档描述当前项目的工程结构、数据流、回测方式、Agent 设计、风控、监控和 Windows MT5 实盘测试方式。

## 1. 项目定位

本项目是一个基于大模型的量化交易研究系统。当前阶段主要目标不是直接构建全自动生产交易机器人，而是建立一个可验证、可回放、可扩展的研究闭环。

当前已实现：

- 无新闻数据准备
- 多周期行情和技术指标特征
- DeepSeek API 调用封装
- 单标的 agent、组合 batch agent、组合 batch memory agent
- long-only 与 long-short 研究回测
- 确定性风控闸门
- 审计日志、进度日志、结果摘要
- Discord 回测监控
- Windows MT5 实盘/影子测试源码

当前尚未完整实现：

- 新闻/宏观/期权/利率等事件流接入
- Supervisor + 多专家 Agent 的完整生产编排
- 真实券商级执行审计
- 严格生产级容灾、幂等订单状态机和资金保护系统

## 2. 数据原则

项目遵守以下数据原则：

- 原始数据只读，不在项目中修改。
- 所有派生数据写入项目目录下的 `data/` 子目录。
- 所有回测决策只允许看到当前时点及过去数据。
- future returns 和 MFE/MAE 标签只用于事后评估，不进入 agent 输入。
- 回测和实盘特征计算应保持一致。
- 所有时间戳默认使用 UTC。

默认原始数据目录：

```text
/home/chensirou/data
```

配置位置：

```toml
[source.market_csv]
root = "/home/chensirou/data"
read_only = true
```

## 3. 目录结构

```text
configs/                         配置文件
docs/                            项目文档
scripts/                         命令行入口和启动脚本
src/agent_trading_lab/           Python 包源码
tests/                           单元测试
live_mt5_windows/                Windows MT5 实盘测试源码
data/                            派生数据，默认不提交
logs/                            运行日志，默认不提交
reports/                         回测和监控输出，默认不提交
```

核心源码：

```text
src/agent_trading_lab/data/       数据清洗、校验、catalog
src/agent_trading_lab/features/   技术特征和多周期对齐
src/agent_trading_lab/labels/     未来收益标签，仅用于评估
src/agent_trading_lab/state/      agent-readable state snapshot
src/agent_trading_lab/agents/     rule / DeepSeek / batch / memory agents
src/agent_trading_lab/llm/        DeepSeek API client
src/agent_trading_lab/memory/     分层记忆
src/agent_trading_lab/risk/       风控闸门
src/agent_trading_lab/backtest/   研究型回测循环
src/agent_trading_lab/audit/      实验 manifest
```

## 4. 数据准备流程

运行：

```bash
PYTHONPATH=src python scripts/run_no_news_preparation.py \
  --config configs/full_market_no_news.toml
```

流程：

1. `write_market_catalog`
   扫描只读原始数据，生成数据目录索引。
2. `clean_market_bars`
   标准化 symbol、timestamp、OHLCV、gap 信息。
3. `validate_processed_market`
   检查缺失、重复、时间顺序和异常。
4. `generate_technical_features`
   生成技术指标和结构化状态。
5. `build_aligned_features`
   将低周期行与高周期上下文做 asof 对齐。
6. `generate_future_return_labels`
   生成事后评估标签。
7. `write_portfolio_and_execution_setup`
   生成研究型执行约束。
8. `build_latest_state`
   生成 agent 状态样本。
9. `run_gap_aware_backtest`
   运行确定性 plumbing backtest。

## 5. 技术特征

基础特征：

- `return_1/3/6/12`
- `log_return_1`
- `return_zscore`
- `sma_fast/sma_slow`
- `ema_fast/ema_slow`
- `ema_fast_slope_6/ema_slow_slope_6`
- `macd/macd_signal/macd_hist/macd_hist_slope_3`
- `rsi/rsi_zone`
- `bb_mid/bb_upper/bb_lower/bb_width_pct/bb_position`
- `atr/atr_pct`
- `plus_di/minus_di/adx`
- `kama/kama_distance_pct/price_above_kama`
- `volatility/volatility_regime`
- `volume_zscore/volume_surge`
- `rolling_resistance/rolling_support`
- `distance_to_resistance_pct/distance_to_support_pct`
- `breakout_up/breakout_down/breakout_direction`
- `trend_state`
- `data_quality_state`

### Blue/Yellow Ladder

Ladder 指标来自 TradingView Pine 逻辑：

```text
fast upper = EMA(high, 25)
fast lower = EMA(low, 25)
slow upper = EMA(high, 90)
slow lower = EMA(low, 90)
EMA100 = EMA(close, 100)
EMA200 = EMA(close, 200)
```

项目中生成：

- `ladder_fast_upper`
- `ladder_fast_lower`
- `ladder_slow_upper`
- `ladder_slow_lower`
- `ladder_ema100`
- `ladder_ema200`
- `ladder_fast_width_pct`
- `ladder_slow_width_pct`
- `ladder_fast_mid`
- `ladder_slow_mid`
- `ladder_fast_mid_slope_6`
- `ladder_slow_mid_slope_6`
- `ladder_distance_to_fast_upper_pct`
- `ladder_distance_to_fast_lower_pct`
- `ladder_distance_to_slow_upper_pct`
- `ladder_distance_to_slow_lower_pct`
- `ladder_distance_to_ema100_pct`
- `ladder_distance_to_ema200_pct`
- `ladder_uptrend`
- `ladder_downtrend`
- `ladder_price_zone`
- `ladder_bias`
- `ladder_ema100_200_regime`
- `ladder_structure`

这些字段会进入 DeepSeek agent 的压缩输入。

## 6. Agent 输入

每个 symbol 的状态结构：

```json
{
  "timestamp": "...",
  "market": {
    "open": 0,
    "high": 0,
    "low": 0,
    "close": 0,
    "volume": 0
  },
  "technical": {},
  "context_technical": {},
  "portfolio_stub": {
    "position_fraction": 0,
    "position_age_bars": 0,
    "entry_cooldown_bars_remaining": 0,
    "cash_fraction": 1,
    "total_equity": 10000,
    "total_exposure_fraction": 0
  }
}
```

整体状态：

```json
{
  "schema_version": "0.1",
  "mode": "research_loop_no_news",
  "primary_timeframe": "4h",
  "context_timeframe": "4h",
  "generated_at_data_time": "...",
  "symbols": {},
  "memory": {},
  "notes": []
}
```

## 7. DeepSeek Agent

Agent 类型：

- `rule`
- `deepseek`
- `deepseek_batch`
- `deepseek_batch_memory`
- `deepseek_dry_run`

### 单标的 DeepSeek

每个 symbol 每根 K 线单独请求一次。模拟真实逐标的决策，但成本和时间很高。

### Batch DeepSeek

把所有标的一次性放入同一个请求，让模型做组合内横向比较。

### Batch Memory DeepSeek

在 batch 基础上加入 `memory`：

- portfolio memory
- symbol memory
- recent decisions
- bias
- thesis
- invalidation condition
- watch levels
- risk notes

记忆不是外部事实来源，只是压缩后的历史上下文。

## 8. DeepSeek API

配置：

```toml
[model.deepseek]
base_url = "https://api.deepseek.com"
model = "deepseek-v4-pro"
api_key_env = "DEEPSEEK_API_KEY"
timeout_seconds = 600
max_retries = 10
retry_backoff_seconds = 2.0
retry_max_backoff_seconds = 60.0
cache_enabled = false
```

Client 记录：

- served model
- token usage
- prompt cache hits/misses
- reasoning tokens
- latency
- retry count
- retry errors

LLM 调用日志：

```text
logs/llm_calls/<experiment_id>.jsonl
```

## 9. 风控

风控是确定性代码，不交给模型临场决定。

主要限制：

- `max_position_fraction`
- `max_total_exposure_fraction`
- `min_confidence_for_entry`
- `max_atr_pct_for_entry`
- gap 后禁止/限制入场
- 最小持仓 K 线数
- 入场 cooldown
- 最小调仓比例

交易语义：

- `buy`：增加或保持多头
- `sell`：在允许做空时增加或保持空头
- `hold`：保持当前仓位
- `reduce`：降低绝对仓位
- `flat`：清仓

## 10. 回测执行

研究回测入口：

```bash
PYTHONPATH=src python scripts/run_research_loop.py ...
```

回测事件循环：

1. 对齐当前 timestamp 的所有 symbol。
2. 构造 `AgentState`。
3. 调用 agent。
4. 解析目标仓位。
5. 通过 risk guard。
6. 用下一根 K 线收益模拟 PnL。
7. 扣除 fee 和 slippage。
8. 记录 decision/equity/position/audit。
9. 更新 memory。
10. 写 progress JSONL。

输出：

```text
data/audit/<experiment_id>_decisions.parquet
data/audit/<experiment_id>_equity.parquet
data/audit/<experiment_id>_positions.parquet
data/audit/<experiment_id>_memory.parquet
reports/backtest/<experiment_id>_summary.json
reports/experiments/<experiment_id>_progress.jsonl
reports/experiments/<experiment_id>.json
```

## 11. 常用回测命令

2023 4h memory long-only：

```bash
EXP=deepseek_v4pro_2023_$(date -u +%Y%m%dT%H%M%SZ)_4h_11symbols_batch_memory

PYTHONPATH=src python scripts/run_research_loop.py \
  --config configs/full_market_no_news_4h_batch_memory.toml \
  --agent deepseek_batch_memory \
  --timeframe 4h \
  --context-timeframe 4h \
  --start 2023-01-01 \
  --end 2023-12-31 \
  --limit-rows 0 \
  --stride 1 \
  --experiment-id "$EXP" \
  --max-live-calls-per-run -1 \
  --progress-path "reports/experiments/${EXP}_progress.jsonl" \
  --progress-every 10
```

2022 去加密货币压力测试：

```bash
scripts/launch_2022_no_crypto_memory.sh
```

## 12. Discord 回测监控

脚本：

```bash
scripts/send_discord_backtest_report.py
```

需要：

```bash
DISCORD_WEBHOOK_URL=
```

功能：

- 显示进程状态
- 显示 step / ETA / data time
- 显示 return
- 显示 current drawdown
- 显示 max drawdown so far
- 显示 LLM calls / cache hits
- 自动拆分长消息

注意：

- `Current DD` 是当前回撤，会变小。
- `Max DD so far` 是历史最大回撤，不应改善，只会保持或变差。

## 13. 当前实验经验

已观察到：

- 2020 全标的 4h 结果强烈受 BTC/ETH 和贵金属顺风影响。
- 2023 全标的 4h batch 普通版本盈利但最大回撤较深。
- 2023 memory long-only 当前风险收益明显优于普通 batch。
- long-short 不一定优于 long-only。
- 1h 单标的逐请求成本高、速度慢，同窗口未明显优于 4h。
- 去掉 BTC/ETH 后的 2022 压力测试更适合判断策略真实质量。

## 14. Windows MT5 实盘测试

见 `docs/MT5_LIVE_WINDOWS.md`。

核心原则：

- 默认 shadow 模式，不下单。
- `--execute` 才真实执行。
- 以 MT5 K 线更新时间为准。
- 当前策略按 1h 基准决策，可读取 15m / 1h / 4h / 1d 数据。
- 必须避免本地和服务器同时 `--execute`。

## 15. 安全

绝不提交：

- DeepSeek API key
- MT5 密码
- Discord webhook
- `.env`
- 实盘状态文件
- 交易日志
- 账户日志

如果误提交，需要立即：

1. 删除文件并重写历史。
2. 轮换密钥。
3. 重新生成 webhook。
4. 检查 GitHub secret scanning。

## 16. 测试

```bash
PYTHONPATH=src pytest
```

测试范围：

- agent interface
- DeepSeek client 基础行为
- 特征和标签形状
- research loop controls
- deterministic technical agent

真实 API 回测不是单元测试，应通过明确脚本启动。
