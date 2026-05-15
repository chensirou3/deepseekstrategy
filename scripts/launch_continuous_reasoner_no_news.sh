#!/usr/bin/env bash
set -euo pipefail

cd /home/chensirou/projects/agent_trading_lab

RUN_TAG="${1:-continuous_reasoner_no_news_$(date -u +%Y%m%dT%H%M%SZ)}"
ROWS_PER_SYMBOL="${ROWS_PER_SYMBOL:-5000}"
PROGRESS_EVERY="${PROGRESS_EVERY:-10}"
MAX_LIVE_CALLS_PER_RUN="${MAX_LIVE_CALLS_PER_RUN:--1}"

mkdir -p logs/backtests reports/experiments
. .venv/bin/activate
export PYTHONPATH=src

PID_FILE="logs/backtests/${RUN_TAG}_pids.txt"
LATEST_FILE="logs/backtests/continuous_reasoner_no_news_latest.txt"
{
  echo "run_tag=${RUN_TAG}"
  echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "rows_per_symbol=${ROWS_PER_SYMBOL}"
  echo "progress_every=${PROGRESS_EVERY}"
  echo "max_live_calls_per_run=${MAX_LIVE_CALLS_PER_RUN}"
} > "${PID_FILE}"

for TF in 15min 30min 1h 4h; do
  EXPERIMENT_ID="${RUN_TAG}_${TF}_11symbols_${ROWS_PER_SYMBOL}"
  LOG_PATH="logs/backtests/${EXPERIMENT_ID}.log"
  PROGRESS_PATH="reports/experiments/${EXPERIMENT_ID}_progress.jsonl"
  nohup python scripts/run_research_loop.py \
    --config configs/full_market_no_news.toml \
    --agent deepseek \
    --timeframe "${TF}" \
    --limit-rows "${ROWS_PER_SYMBOL}" \
    --experiment-id "${EXPERIMENT_ID}" \
    --max-live-calls-per-run "${MAX_LIVE_CALLS_PER_RUN}" \
    --progress-path "${PROGRESS_PATH}" \
    --progress-every "${PROGRESS_EVERY}" \
    > "${LOG_PATH}" 2>&1 &
  PID="$!"
  echo "${TF} pid=${PID} experiment=${EXPERIMENT_ID} log=${LOG_PATH} progress=${PROGRESS_PATH}" | tee -a "${PID_FILE}"
done

{
  echo "run_tag=${RUN_TAG}"
  echo "pid_file=${PID_FILE}"
  echo "updated_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "${LATEST_FILE}"

echo "pid_file=${PID_FILE}"
