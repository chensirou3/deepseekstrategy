from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import json

import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.schemas import AgentState, ExecutionDraft, RiskGuardDecision, TradeIntent
from agent_trading_lab.risk.guard import check_entry


@dataclass(frozen=True)
class TechnicalScore:
    score: float
    confidence: float
    evidence: list[str]
    risk_flags: list[str]


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _text(value: Any) -> str:
    return "" if value is None else str(value)


class RuleBasedTechnicalAgent:
    """First no-news Technical Agent.

    This is intentionally deterministic. It validates the state contract and
    creates auditable `TradeIntent` records. The scoring method can later be
    replaced by a DeepSeek-backed decision module without changing downstream
    risk/execution contracts.
    """

    name = "technical_agent.rule_based_v1"

    def __init__(self, config: dict):
        self.config = config
        self.agent_config = config.get("agents", {}).get("technical", {})
        self.entry_threshold = float(self.agent_config.get("entry_score_threshold", 0.35))
        self.reduce_threshold = float(self.agent_config.get("reduce_score_threshold", -0.20))
        self.min_confidence = float(self.agent_config.get("minimum_confidence", 0.20))
        self.max_confidence = float(self.agent_config.get("max_confidence", 0.85))
        self.max_position = float(config.get("risk", {}).get("max_position_fraction", 0.2))
        self.block_bad_quality = bool(self.agent_config.get("block_if_data_quality_not_normal", True))

    def score_symbol(self, technical: dict[str, Any], context: dict[str, Any] | None) -> TechnicalScore:
        score = 0.0
        evidence: list[str] = []
        risk_flags: list[str] = []

        trend = _text(technical.get("trend_state"))
        if trend == "bullish":
            score += 0.25
            evidence.append("primary trend_state bullish")
        elif trend == "bearish":
            score -= 0.25
            evidence.append("primary trend_state bearish")
        elif trend == "range":
            score -= 0.05
            evidence.append("primary trend_state range")

        context = context or {}
        context_trend = _text(context.get("trend_state"))
        if context_trend == "bullish":
            score += 0.18
            evidence.append("context trend_state bullish")
        elif context_trend == "bearish":
            score -= 0.18
            evidence.append("context trend_state bearish")
        elif context_trend == "range":
            score -= 0.04
            evidence.append("context trend_state range")

        macd_hist = _num(technical.get("macd_hist"))
        macd_slope = _num(technical.get("macd_hist_slope_3"))
        if macd_hist > 0:
            score += 0.12
            evidence.append("MACD histogram positive")
        elif macd_hist < 0:
            score -= 0.12
            evidence.append("MACD histogram negative")
        if macd_slope > 0:
            score += 0.05
            evidence.append("MACD histogram rising")
        elif macd_slope < 0:
            score -= 0.05
            evidence.append("MACD histogram falling")

        rsi = _num(technical.get("rsi"), 50.0)
        rsi_zone = _text(technical.get("rsi_zone"))
        if rsi_zone == "strong":
            score += 0.08
            evidence.append("RSI strong zone")
        elif rsi_zone == "weak":
            score -= 0.08
            evidence.append("RSI weak zone")
        elif rsi_zone == "oversold":
            score += 0.04
            evidence.append("RSI oversold rebound candidate")
        elif rsi_zone == "overbought":
            score -= 0.08
            evidence.append("RSI overbought")
        if rsi > 82:
            risk_flags.append("rsi_extreme_overbought")

        if bool(technical.get("price_above_kama")):
            score += 0.08
            evidence.append("price above KAMA")
        else:
            score -= 0.08
            evidence.append("price below KAMA")

        kama_distance = _num(technical.get("kama_distance_pct"))
        if kama_distance > 0.05:
            risk_flags.append("price_extended_above_kama")
            score -= 0.04
        elif kama_distance < -0.05:
            risk_flags.append("price_extended_below_kama")

        breakout = _text(technical.get("breakout_direction"))
        if breakout == "up":
            score += 0.12
            evidence.append("upside breakout")
        elif breakout == "down":
            score -= 0.12
            evidence.append("downside breakout")

        adx = _num(technical.get("adx"))
        if adx >= 25 and score > 0:
            score += 0.06
            evidence.append("ADX confirms trend strength")
        elif adx >= 25 and score < 0:
            score -= 0.06
            evidence.append("ADX confirms downside trend")
        elif adx < 18:
            score -= 0.04
            evidence.append("ADX low/ranging")

        bb_position = _num(technical.get("bb_position"), 0.5)
        if bb_position > 1.05:
            score -= 0.04
            risk_flags.append("above_bollinger_upper")
        elif bb_position < -0.05:
            score -= 0.03
            risk_flags.append("below_bollinger_lower")

        volatility = _text(technical.get("volatility_regime"))
        if volatility == "high":
            risk_flags.append("high_volatility_regime")
            score *= 0.85
        elif volatility == "low":
            score *= 0.95

        if bool(technical.get("volume_surge")):
            evidence.append("volume surge")
            if breakout == "up":
                score += 0.04
            elif breakout == "down":
                score -= 0.04

        quality = _text(technical.get("data_quality_state"))
        if self.block_bad_quality and quality and quality != "normal":
            risk_flags.append(f"data_quality_{quality}")
            score = min(score, 0.0)

        if technical.get("tradable_after_gap") is False:
            risk_flags.append("not_tradable_after_gap")
            score = min(score, 0.0)

        score = max(-1.0, min(1.0, score))
        confidence = min(self.max_confidence, max(self.min_confidence, abs(score)))
        return TechnicalScore(score=score, confidence=confidence, evidence=evidence, risk_flags=risk_flags)

    def make_intent(self, symbol: str, state: dict[str, Any]) -> TradeIntent:
        technical = state.get("technical", {}) or {}
        context = state.get("context_technical") or {}
        scored = self.score_symbol(technical, context)
        timestamp = pd.Timestamp(state["timestamp"]).to_pydatetime()

        if scored.score >= self.entry_threshold:
            side = "buy"
            target = min(self.max_position, self.max_position * scored.confidence / self.max_confidence)
        elif scored.score <= self.reduce_threshold:
            side = "reduce"
            target = 0.0
        else:
            side = "hold"
            target = 0.0

        thesis = self._build_thesis(symbol, scored)
        return TradeIntent(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            target_position_fraction=float(target),
            confidence=float(scored.confidence),
            thesis=thesis,
            source_agent=self.name,
            risk_flags=scored.risk_flags,
            evidence=scored.evidence,
            metadata={"technical_score": scored.score, "mode": self.agent_config.get("mode", "rule_based_v1")},
        )

    def _build_thesis(self, symbol: str, scored: TechnicalScore) -> str:
        direction = "long bias" if scored.score >= self.entry_threshold else "risk-off/neutral"
        evidence = "; ".join(scored.evidence[:5]) or "no strong technical evidence"
        flags = "; risk flags: " + ", ".join(scored.risk_flags) if scored.risk_flags else ""
        return f"{symbol} {direction}; score={scored.score:.3f}; {evidence}{flags}"

    def decide(self, state: AgentState) -> list[TradeIntent]:
        intents: list[TradeIntent] = []
        for symbol, symbol_state in sorted(state.symbols.items()):
            intents.append(self.make_intent(symbol, symbol_state.model_dump(mode="python")))
        return intents


def load_agent_state(path: Path) -> AgentState:
    return AgentState.model_validate_json(path.read_text(encoding="utf-8"))


def _risk_row_from_intent_state(symbol_state: dict[str, Any]) -> dict[str, Any]:
    technical = dict(symbol_state.get("technical", {}) or {})
    return technical


def run_technical_agent(config: dict, state_path: Path | None = None) -> dict[str, Path]:
    state_path = state_path or resolve_project_path(config["outputs"].get("state_dir", "data/state")) / "latest_state.json"
    state = load_agent_state(state_path)
    from agent_trading_lab.agents.factory import build_technical_agent

    agent_type = str(config.get("agents", {}).get("active_technical_agent", "rule"))
    agent = build_technical_agent(config, agent_type)
    intents = agent.decide(state)

    execution = config.get("execution", {})
    fee_bps = float(execution.get("fee_bps", 0.0))
    slippage_bps = float(execution.get("slippage_bps", 0.0))
    order_type = str(execution.get("order_type", "market_next_bar"))

    rich_rows: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    draft_rows: list[dict[str, Any]] = []
    for intent in intents:
        symbol_state = state.symbols[intent.symbol].model_dump(mode="python")
        risk_row = _risk_row_from_intent_state(symbol_state)
        desired = intent.target_position_fraction if intent.side == "buy" else 0.0
        risk_decision = check_entry(risk_row, config, desired)
        permission = "allow" if risk_decision.allowed else "deny"
        risk_model = RiskGuardDecision(
            timestamp=intent.timestamp,
            symbol=intent.symbol,
            permission=permission,
            max_position_fraction=float(risk_decision.max_position_fraction),
            reason=risk_decision.reason,
            hard_constraints_triggered=list(risk_decision.hard_constraints_triggered),
        )
        draft_side = "buy" if intent.side == "buy" and risk_decision.allowed else "hold"
        draft = ExecutionDraft(
            timestamp=intent.timestamp,
            symbol=intent.symbol,
            side=draft_side,
            order_type=order_type,
            target_position_fraction=float(risk_decision.max_position_fraction if draft_side == "buy" else 0.0),
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            status="approved" if draft_side == "buy" else ("blocked" if intent.side == "buy" else "draft"),
        )
        rich_rows.append({
            "intent": intent.model_dump(mode="json"),
            "risk_decision": risk_model.model_dump(mode="json"),
            "execution_draft": draft.model_dump(mode="json"),
        })
        flat_rows.append({
            "timestamp": intent.timestamp.isoformat(),
            "symbol": intent.symbol,
            "source_agent": intent.source_agent,
            "side": intent.side,
            "target_position_fraction": intent.target_position_fraction,
            "confidence": intent.confidence,
            "technical_score": intent.metadata.get("technical_score"),
            "thesis": intent.thesis,
            "risk_flags": ",".join(intent.risk_flags),
            "evidence": "; ".join(intent.evidence),
            "risk_permission": risk_model.permission,
            "risk_reason": risk_model.reason,
            "risk_max_position_fraction": risk_model.max_position_fraction,
            "execution_side": draft.side,
            "execution_status": draft.status,
        })
        draft_rows.append(draft.model_dump(mode="json"))

    audit_dir = resolve_project_path(config["outputs"].get("audit_dir", "data/audit"))
    execution_dir = resolve_project_path(config["outputs"].get("execution_dir", "data/execution"))
    reports_dir = resolve_project_path("reports/agents")
    audit_dir.mkdir(parents=True, exist_ok=True)
    execution_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = audit_dir / "technical_agent_decisions.jsonl"
    parquet_path = audit_dir / "technical_agent_decisions.parquet"
    drafts_path = execution_dir / "technical_agent_execution_drafts.parquet"
    report_path = reports_dir / "technical_agent_latest.json"

    jsonl_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rich_rows) + "\n", encoding="utf-8")
    pd.DataFrame(flat_rows).to_parquet(parquet_path, index=False)
    pd.DataFrame(draft_rows).to_parquet(drafts_path, index=False)
    report_path.write_text(json.dumps({"state_path": str(state_path), "decisions": rich_rows}, indent=2), encoding="utf-8")
    return {
        "jsonl": jsonl_path,
        "parquet": parquet_path,
        "execution_drafts": drafts_path,
        "report": report_path,
    }
