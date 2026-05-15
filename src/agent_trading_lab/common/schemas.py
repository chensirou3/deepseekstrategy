from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class MarketBar(BaseModel):
    timestamp: datetime
    symbol: str
    timeframe: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    source: str
    spread: float | None = None
    spread_mean: float | None = None
    quality_flag: str | None = None


class TechnicalFeatureRow(BaseModel):
    timestamp: datetime
    symbol: str
    timeframe: str
    return_1: float | None = None
    return_3: float | None = None
    return_6: float | None = None
    ema_fast: float | None = None
    ema_slow: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    rsi: float | None = None
    bb_upper: float | None = None
    bb_mid: float | None = None
    bb_lower: float | None = None
    atr: float | None = None
    volatility: float | None = None
    volume_zscore: float | None = None
    breakout_up: bool | None = None
    breakout_down: bool | None = None


class NewsEvent(BaseModel):
    event_id: str
    published_at: datetime
    source: str
    title: str
    content: str | None = None
    related_symbols: list[str] = Field(default_factory=list)
    event_type: str | None = None
    sentiment: Literal["bullish", "bearish", "neutral", "uncertain"] | None = None
    importance: float | None = Field(default=None, ge=0, le=1)
    cluster_id: str | None = None


class PortfolioSnapshot(BaseModel):
    timestamp: datetime
    cash: float
    total_equity: float
    position_symbol: str | None = None
    position_size: float | None = None
    avg_entry_price: float | None = None
    unrealized_pnl: float | None = None
    realized_pnl: float | None = None
    leverage: float | None = None
    margin_used: float | None = None


class AgentAuditLog(BaseModel):
    timestamp: datetime
    experiment_id: str
    agent_name: str
    input_snapshot_id: str
    input_summary: str | None = None
    output_decision: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    action_taken: str
    blocked_by_risk: bool = False
    risk_reason: str | None = None
    realized_outcome: float | None = None



class TechnicalState(BaseModel):
    close: float | None = None
    return_1: float | None = None
    return_3: float | None = None
    return_6: float | None = None
    return_12: float | None = None
    ema_fast: float | None = None
    ema_slow: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    rsi: float | None = None
    rsi_zone: str | None = None
    bb_position: float | None = None
    atr_pct: float | None = None
    adx: float | None = None
    kama_distance_pct: float | None = None
    volatility_regime: str | None = None
    volume_zscore: float | None = None
    volume_surge: bool | None = None
    breakout_direction: str | None = None
    trend_state: str | None = None
    data_quality_state: str | None = None
    tradable_after_gap: bool | None = None


class MarketState(BaseModel):
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: float | None = None


class SymbolAgentState(BaseModel):
    timestamp: datetime
    market: MarketState
    technical: dict[str, object]
    context_technical: dict[str, object] | None = None
    events: dict[str, object] | None = None
    portfolio_stub: dict[str, object] = Field(default_factory=dict)


class AgentState(BaseModel):
    schema_version: str
    mode: str
    primary_timeframe: str
    context_timeframe: str
    generated_at_data_time: datetime | None = None
    symbols: dict[str, SymbolAgentState]
    memory: dict[str, object] | None = None
    notes: list[str] = Field(default_factory=list)


class TradeIntent(BaseModel):
    timestamp: datetime
    symbol: str
    side: Literal["buy", "sell", "hold", "reduce", "flat"]
    target_position_fraction: float = Field(ge=-1, le=1)
    confidence: float | None = Field(default=None, ge=0, le=1)
    thesis: str | None = None
    source_agent: str
    risk_flags: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)


class RiskGuardDecision(BaseModel):
    timestamp: datetime
    symbol: str
    permission: Literal["allow", "reduce", "deny"]
    max_position_fraction: float = Field(ge=0, le=1)
    reason: str
    hard_constraints_triggered: list[str] = Field(default_factory=list)


class ExecutionDraft(BaseModel):
    timestamp: datetime
    symbol: str
    side: Literal["buy", "sell", "hold"]
    order_type: str
    target_position_fraction: float = Field(ge=-1, le=1)
    fee_bps: float
    slippage_bps: float
    status: Literal["draft", "approved", "blocked"] = "draft"
