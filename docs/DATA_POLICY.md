# Data Policy

## Read-only external sources

The following server paths are external sources and must not be modified by this project:

- `/home/chensirou/data`
- `/home/chensirou/autoqunt/data`

The project may read these paths and write derived artifacts only under
`/home/chensirou/projects/agent_trading_lab`.

## Derived data

Derived data is reproducible and can be regenerated:

- `data/processed`: standardized bars
- `data/features`: technical and future event features
- `data/state`: compact agent-readable snapshots
- `data/audit`: decisions, replay traces, baseline outputs
- `reports`: validation and backtest summaries

## Time and leakage rules

- Store timestamps in UTC.
- Keep source timestamps intact and record transformations.
- Rolling features must use only current and past bars.
- Trading decisions must execute after the feature timestamp, not on the same bar close.
- Do not fit scalers, thresholds, or rankings on the full test period.
