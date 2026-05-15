# DeepSeek batched full testing

Use `scripts/run_deepseek_batched_research.py` for large no-news DeepSeek tests. It splits the run by timeframe, symbol, and row chunk. Each chunk writes independent audit, equity, positions, summary, and manifest files.

The runner is resumable: pass `--resume` to skip batches whose summary already exists.

## Validation batch

```bash
cd ~/projects/agent_trading_lab
. .venv/bin/activate
PYTHONPATH=src python scripts/run_deepseek_batched_research.py \
  --config configs/full_market_no_news.toml \
  --run-prefix deepseek_validation \
  --symbols BTCUSD \
  --timeframes 1h \
  --rows-per-symbol 3 \
  --batch-size 3 \
  --max-live-calls-per-run 3 \
  --max-batches 1
```

## Broad 1h no-news run

```bash
PYTHONPATH=src python scripts/run_deepseek_batched_research.py \
  --config configs/full_market_no_news.toml \
  --run-prefix deepseek_full_no_news_1h_11symbols_5000 \
  --timeframes 1h \
  --rows-per-symbol 5000 \
  --batch-size 25 \
  --max-live-calls-per-run 25 \
  --resume
```

## Four-timeframe run

```bash
PYTHONPATH=src python scripts/run_deepseek_batched_research.py \
  --config configs/full_market_no_news.toml \
  --run-prefix deepseek_full_no_news_alltf_11symbols_5000 \
  --timeframes 15min,30min,1h,4h \
  --rows-per-symbol 5000 \
  --batch-size 25 \
  --max-live-calls-per-run 25 \
  --resume
```

Large runs can take a long time because each uncached state is a real model call. Cache files live under `data/cache/deepseek`.
