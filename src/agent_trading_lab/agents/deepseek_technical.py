from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import hashlib
import json

import pandas as pd

from agent_trading_lab.agents.technical import RuleBasedTechnicalAgent
from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.schemas import AgentState, TradeIntent
from agent_trading_lab.llm.deepseek import DeepSeekClient, DeepSeekClientError


class DeepSeekTechnicalAgent:
    name = "technical_agent.deepseek_v1"

    def __init__(self, config: dict, *, dry_run: bool | None = None, experiment_id: str | None = None):
        self.config = config
        self.agent_config = config.get("agents", {}).get("deepseek_technical", {})
        self.model_config = config.get("model", {}).get("deepseek", {})
        self.client = DeepSeekClient.from_env(config)
        self.dry_run = bool(self.agent_config.get("dry_run", False)) if dry_run is None else dry_run
        self.fallback = RuleBasedTechnicalAgent(config)
        self.max_position = float(config.get("risk", {}).get("max_position_fraction", 0.2))
        self.temperature = float(self.agent_config.get("temperature", 0.0))
        self.max_tokens = int(self.agent_config.get("max_tokens", 700))
        self.cache_enabled = bool(self.model_config.get("cache_enabled", True))
        self.cache_dir = resolve_project_path(self.model_config.get("cache_dir", "data/cache/deepseek"))
        self.max_live_calls = int(self.model_config.get("max_live_calls_per_run", 5))
        self.live_call_count = 0
        self.cache_hit_count = 0
        self.last_call_metadata: dict[str, Any] = {}
        self.experiment_id = experiment_id
        call_log_dir = resolve_project_path(self.model_config.get("call_log_dir", "logs/llm_calls"))
        log_name = experiment_id if experiment_id else "no_experiment"
        self.call_log_path = call_log_dir / f"{log_name}.jsonl"
        self.served_model_counts: dict[str, int] = {}

    def decide(self, state: AgentState) -> list[TradeIntent]:
        if not self.dry_run and not self.client.has_api_key:
            raise DeepSeekClientError("DeepSeek key is not configured. Put DEEPSEEK_API_KEY in .env or environment.")
        intents: list[TradeIntent] = []
        for symbol, symbol_state in sorted(state.symbols.items()):
            payload = symbol_state.model_dump(mode="json")
            if self.dry_run:
                intent = self.fallback.make_intent(symbol, payload)
                intent.source_agent = "technical_agent.deepseek_dry_run"
                intent.metadata["dry_run"] = True
                intent.metadata["model"] = self.client.settings.model
                intents.append(intent)
                continue
            try:
                intents.append(self._decide_symbol(symbol, payload))
            except DeepSeekClientError as exc:
                if bool(self.agent_config.get("fallback_on_error", False)):
                    intent = self.fallback.make_intent(symbol, payload)
                    intent.source_agent = "technical_agent.deepseek_fallback"
                    intent.risk_flags.append("deepseek_error")
                    intent.metadata["deepseek_error"] = str(exc)[:300]
                    intent.metadata["model"] = self.client.settings.model
                    intent.metadata["dry_run"] = False
                    intent.metadata["deepseek_call"] = dict(self.last_call_metadata)
                    intents.append(intent)
                    continue
                intents.append(self._hold_intent_on_error(symbol, payload, exc))
        return intents

    def _decide_symbol(self, symbol: str, symbol_state: dict[str, Any]) -> TradeIntent:
        timestamp = pd.Timestamp(symbol_state["timestamp"]).to_pydatetime()
        portfolio = symbol_state.get("portfolio_stub") or {}
        current_position = _as_float(portfolio.get("position_fraction"), 0.0)
        fee_bps = _as_float(self.config.get("execution", {}).get("fee_bps"), 0.0)
        slippage_bps = _as_float(self.config.get("execution", {}).get("slippage_bps"), 0.0)
        prompt_state = {
            "symbol": symbol,
            "timestamp": symbol_state["timestamp"],
            "market": symbol_state.get("market"),
            "technical": _compact(symbol_state.get("technical") or {}),
            "context_technical": _compact(symbol_state.get("context_technical") or {}),
            "portfolio": portfolio,
            "risk_constraints": self.config.get("risk", {}),
            "execution_constraints": self.config.get("execution", {}),
            "cost_model": {
                "fee_bps": fee_bps,
                "slippage_bps": slippage_bps,
                "one_way_cost_bps": fee_bps + slippage_bps,
            },
            "trade_semantics": {
                "target_position_fraction": "desired absolute long exposure after this decision",
                "buy": "increase or maintain long exposure only; do not use buy to reduce an existing position",
                "hold": "keep the current position unchanged",
                "reduce": "lower the current long exposure without adding risk",
                "flat": "exit to zero exposure",
            },
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a no-news technical trading agent. Use only the provided technical state. "
                    "Return strict JSON only. Do not request external data. Do not bypass risk constraints. "
                    "You are long-only. Be cost-aware and avoid changing position unless the technical edge "
                    "is strong enough to justify fees, slippage, and churn."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Analyze this symbol and emit a TradeIntent JSON object with keys: "
                    "side (buy|hold|reduce|flat), target_position_fraction (0..max), confidence (0..1), "
                    "thesis, evidence (array), risk_flags (array).\n"
                    f"Max position fraction: {self.max_position}.\n"
                    "Important semantics: hold keeps the current position, flat exits to zero, "
                    "reduce lowers existing exposure, and buy may only increase/maintain long exposure. "
                    "If there is already a position and the signal is still valid, prefer hold over buy/flat.\n"
                    f"State:\n{json.dumps(prompt_state, ensure_ascii=False)}"
                ),
            },
        ]
        obj = self._chat_json_cached(messages, symbol=symbol, bar_timestamp=symbol_state.get("timestamp"))
        call_metadata = dict(self.last_call_metadata)
        side = str(obj.get("side", "hold")).lower()
        if side not in {"buy", "hold", "reduce", "flat"}:
            side = "hold"
        raw_target = _as_float(
            obj.get("target_position_fraction"),
            current_position if side == "hold" else 0.0,
        )
        raw_target = max(0.0, min(self.max_position, raw_target))
        if side == "hold":
            target = current_position
        elif side == "reduce":
            target = min(current_position, raw_target)
        elif side == "flat":
            target = 0.0
        else:
            target = max(current_position, raw_target)
        target = max(0.0, min(self.max_position, target))
        confidence = max(0.0, min(1.0, _as_float(obj.get("confidence"), 0.0)))
        evidence = obj.get("evidence") if isinstance(obj.get("evidence"), list) else []
        risk_flags = obj.get("risk_flags") if isinstance(obj.get("risk_flags"), list) else []
        return TradeIntent(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            target_position_fraction=target,
            confidence=confidence,
            thesis=str(obj.get("thesis", ""))[:1000],
            source_agent=self.name,
            evidence=[str(x)[:300] for x in evidence],
            risk_flags=[str(x)[:120] for x in risk_flags],
            metadata={
                "model": self.client.settings.model,
                "dry_run": False,
                "current_position_fraction": current_position,
                "raw_target_position_fraction": raw_target,
                "deepseek_call": call_metadata,
            },
        )

    def _chat_json_cached(self, messages: list[dict[str, str]], *, symbol: str | None = None, bar_timestamp: Any = None) -> dict[str, Any]:
        cache_path = self._cache_path(messages)
        request_model = self.client.settings.model
        if self.cache_enabled and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            parsed = cached.get("parsed")
            if isinstance(parsed, dict):
                self.cache_hit_count += 1
                self.last_call_metadata = {
                    "cache_hit": True,
                    "cache_path": str(cache_path),
                    "live_call_count": self.live_call_count,
                    "cache_hit_count": self.cache_hit_count,
                    "model": request_model,
                    "request_model": request_model,
                    "served_model": cached.get("served_model"),
                    "cached_usage": cached.get("usage"),
                    "cached_latency_ms": cached.get("latency_ms"),
                }
                return parsed
        if self.max_live_calls >= 0 and self.live_call_count >= self.max_live_calls:
            self.last_call_metadata = {
                "cache_hit": False,
                "budget_exceeded": True,
                "live_call_count": self.live_call_count,
                "max_live_calls_per_run": self.max_live_calls,
                "model": request_model,
                "request_model": request_model,
            }
            self._append_call_log({
                "ts": datetime.now(timezone.utc).isoformat(),
                "experiment_id": self.experiment_id,
                "symbol": symbol,
                "bar_timestamp": str(bar_timestamp) if bar_timestamp is not None else None,
                "cache_hit": False,
                "budget_exceeded": True,
                "request_model": request_model,
                "live_call_count": self.live_call_count,
                "max_live_calls_per_run": self.max_live_calls,
            })
            raise DeepSeekClientError(f"DeepSeek live call budget exceeded: {self.max_live_calls}")
        self.live_call_count += 1
        try:
            parsed, meta = self.client.chat_json_ex(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        except DeepSeekClientError as exc:
            self._append_call_log({
                "ts": datetime.now(timezone.utc).isoformat(),
                "experiment_id": self.experiment_id,
                "symbol": symbol,
                "bar_timestamp": str(bar_timestamp) if bar_timestamp is not None else None,
                "cache_hit": False,
                "request_model": request_model,
                "error": str(exc)[:500],
                "live_call_count": self.live_call_count,
            })
            raise
        served_model = meta.get("served_model")
        if served_model:
            self.served_model_counts[served_model] = self.served_model_counts.get(served_model, 0) + 1
        self.last_call_metadata = {
            "cache_hit": False,
            "cache_path": str(cache_path) if self.cache_enabled else None,
            "live_call_count": self.live_call_count,
            "cache_hit_count": self.cache_hit_count,
            "model": request_model,
            "request_model": request_model,
            "served_model": served_model,
            "model_mismatch": meta.get("model_mismatch", False),
            "usage": meta.get("usage"),
            "latency_ms": meta.get("latency_ms"),
            "attempts": meta.get("attempts"),
            "retry_errors": meta.get("errors") or None,
            "http_status": meta.get("http_status"),
        }
        self._append_call_log({
            "ts": datetime.now(timezone.utc).isoformat(),
            "experiment_id": self.experiment_id,
            "symbol": symbol,
            "bar_timestamp": str(bar_timestamp) if bar_timestamp is not None else None,
            "cache_hit": False,
            "request_model": request_model,
            "served_model": served_model,
            "model_mismatch": meta.get("model_mismatch", False),
            "usage": meta.get("usage"),
            "latency_ms": meta.get("latency_ms"),
            "attempts": meta.get("attempts"),
            "retry_errors": meta.get("errors") or [],
            "http_status": meta.get("http_status"),
            "live_call_count": self.live_call_count,
        })
        if self.cache_enabled:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({
                "schema_version": 2,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "model": served_model or request_model,
                "request_model": request_model,
                "served_model": served_model,
                "model_mismatch": meta.get("model_mismatch", False),
                "usage": meta.get("usage"),
                "latency_ms": meta.get("latency_ms"),
                "attempts": meta.get("attempts"),
                "retry_errors": meta.get("errors") or [],
                "http_status": meta.get("http_status"),
                "parsed": parsed,
            }, indent=2), encoding="utf-8")
        return parsed

    def _append_call_log(self, row: dict[str, Any]) -> None:
        try:
            self.call_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.call_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass

    def _cache_path(self, messages: list[dict[str, str]]):
        payload = {
            "model": self.client.settings.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        stable = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(stable.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _hold_intent_on_error(self, symbol: str, symbol_state: dict[str, Any], exc: DeepSeekClientError) -> TradeIntent:
        portfolio = symbol_state.get("portfolio_stub") or {}
        current_position = _as_float(portfolio.get("position_fraction"), 0.0)
        timestamp = pd.Timestamp(symbol_state["timestamp"]).to_pydatetime()
        return TradeIntent(
            timestamp=timestamp,
            symbol=symbol,
            side="hold",
            target_position_fraction=current_position,
            confidence=0.0,
            thesis=f"{symbol} hold current exposure because DeepSeek request failed.",
            source_agent="technical_agent.deepseek_hold_on_error",
            evidence=[],
            risk_flags=["deepseek_error"],
            metadata={
                "model": self.client.settings.model,
                "dry_run": False,
                "current_position_fraction": current_position,
                "deepseek_error": str(exc)[:500],
                "deepseek_call": dict(self.last_call_metadata),
            },
        )


class DeepSeekBatchTechnicalAgent(DeepSeekTechnicalAgent):
    name = "technical_agent.deepseek_batch_v1"

    def __init__(self, config: dict, *, dry_run: bool | None = None, experiment_id: str | None = None):
        super().__init__(config, dry_run=dry_run, experiment_id=experiment_id)
        batch_cfg = config.get("agents", {}).get("deepseek_batch_technical", {})
        if "max_tokens" in batch_cfg:
            self.max_tokens = int(batch_cfg["max_tokens"])
        else:
            self.max_tokens = max(self.max_tokens, 9000)

    def decide(self, state: AgentState) -> list[TradeIntent]:
        if self.dry_run:
            return super().decide(state)
        if not self.client.has_api_key:
            raise DeepSeekClientError("DeepSeek key is not configured. Put DEEPSEEK_API_KEY in .env or environment.")

        symbols_payload: dict[str, Any] = {}
        current_positions: dict[str, float] = {}
        timestamps: dict[str, Any] = {}
        for symbol, symbol_state in sorted(state.symbols.items()):
            payload = symbol_state.model_dump(mode="json")
            portfolio = payload.get("portfolio_stub") or {}
            current_positions[symbol] = _as_float(portfolio.get("position_fraction"), 0.0)
            timestamps[symbol] = payload.get("timestamp")
            symbols_payload[symbol] = {
                "timestamp": payload.get("timestamp"),
                "market": payload.get("market"),
                "technical": _compact(payload.get("technical") or {}),
                "context_technical": _compact(payload.get("context_technical") or {}),
                "portfolio": portfolio,
            }

        prompt_state = {
            "timestamp": state.generated_at_data_time.isoformat() if state.generated_at_data_time else None,
            "primary_timeframe": state.primary_timeframe,
            "context_timeframe": state.context_timeframe,
            "symbols": symbols_payload,
            "portfolio": {
                "symbol_count": len(symbols_payload),
                "current_positions": current_positions,
                "total_current_exposure_fraction": sum(abs(v) for v in current_positions.values()),
            },
            "risk_constraints": self.config.get("risk", {}),
            "execution_constraints": self.config.get("execution", {}),
            "trade_semantics": {
                "long_only": True,
                "target_position_fraction": "desired absolute long exposure after this decision",
                "buy": "increase or maintain long exposure only",
                "hold": "keep the current position unchanged",
                "reduce": "lower the current long exposure without adding risk",
                "flat": "exit to zero exposure",
            },
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a no-news portfolio technical trading agent. Analyze all provided symbols in one pass. "
                    "Use only the provided market and technical state. Return strict JSON only. "
                    "You are long-only and cost-aware. Do not request external data."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Return a JSON object with keys: portfolio_view and decisions. "
                    "decisions must be an array with exactly one object per input symbol. "
                    "Each decision object must contain: symbol, side (buy|hold|reduce|flat), "
                    "target_position_fraction (0..max), confidence (0..1), thesis, evidence (array), "
                    "risk_flags (array). Compare symbols against each other and prefer the best risk-adjusted "
                    "opportunities, but every symbol still needs a decision. "
                    f"Max position fraction per symbol: {self.max_position}.\n"
                    f"State:\n{json.dumps(prompt_state, ensure_ascii=False)}"
                ),
            },
        ]
        try:
            obj = self._chat_json_cached(
                messages,
                symbol="__portfolio_batch__",
                bar_timestamp=state.generated_at_data_time,
            )
        except DeepSeekClientError as exc:
            self._append_call_log({
                "ts": datetime.now(timezone.utc).isoformat(),
                "experiment_id": self.experiment_id,
                "symbol": "__portfolio_batch__",
                "bar_timestamp": str(state.generated_at_data_time) if state.generated_at_data_time is not None else None,
                "cache_hit": False,
                "request_model": self.client.settings.model,
                "error": str(exc)[:500],
                "fallback": "hold_all_symbols",
                "live_call_count": self.live_call_count,
            })
            intents: list[TradeIntent] = []
            for symbol in sorted(symbols_payload):
                intents.append(TradeIntent(
                    timestamp=pd.Timestamp(timestamps[symbol]).to_pydatetime(),
                    symbol=symbol,
                    side="hold",
                    target_position_fraction=current_positions.get(symbol, 0.0),
                    confidence=0.0,
                    thesis="Hold current exposure because the portfolio batch DeepSeek request failed.",
                    source_agent="technical_agent.deepseek_batch_hold_on_error",
                    evidence=[],
                    risk_flags=["deepseek_batch_error"],
                    metadata={
                        "model": self.client.settings.model,
                        "dry_run": False,
                        "current_position_fraction": current_positions.get(symbol, 0.0),
                        "deepseek_error": str(exc)[:500],
                        "deepseek_call": dict(self.last_call_metadata),
                        "batch_mode": True,
                    },
                ))
            return intents
        call_metadata = dict(self.last_call_metadata)
        raw_decisions = obj.get("decisions")
        if not isinstance(raw_decisions, list):
            raise DeepSeekClientError("Batch model response missing decisions array")

        by_symbol: dict[str, dict[str, Any]] = {}
        for item in raw_decisions:
            if not isinstance(item, dict):
                continue
            symbol = str(item.get("symbol", "")).upper()
            if symbol in symbols_payload and symbol not in by_symbol:
                by_symbol[symbol] = item

        intents: list[TradeIntent] = []
        portfolio_view = obj.get("portfolio_view") if isinstance(obj.get("portfolio_view"), dict) else {}
        for symbol in sorted(symbols_payload):
            decision = by_symbol.get(symbol)
            if decision is None:
                decision = {
                    "symbol": symbol,
                    "side": "hold",
                    "target_position_fraction": current_positions.get(symbol, 0.0),
                    "confidence": 0.0,
                    "thesis": "Hold because the batch response omitted this symbol.",
                    "evidence": [],
                    "risk_flags": ["batch_missing_symbol"],
                }
            intents.append(self._intent_from_batch_decision(
                symbol,
                decision,
                timestamp=timestamps[symbol],
                current_position=current_positions.get(symbol, 0.0),
                call_metadata=call_metadata,
                portfolio_view=portfolio_view,
            ))
        return intents

    def _intent_from_batch_decision(
        self,
        symbol: str,
        obj: dict[str, Any],
        *,
        timestamp: Any,
        current_position: float,
        call_metadata: dict[str, Any],
        portfolio_view: dict[str, Any],
    ) -> TradeIntent:
        ts = pd.Timestamp(timestamp).to_pydatetime()
        allow_short = bool(self.config.get("execution", {}).get("allow_short", False))
        side = str(obj.get("side", "hold")).lower()
        if side == "sell" and not allow_short:
            side = "flat"
        if side not in {"buy", "sell", "hold", "reduce", "flat"}:
            side = "hold"
        raw_target = _as_float(
            obj.get("target_position_fraction"),
            current_position if side == "hold" else 0.0,
        )
        if allow_short:
            raw_target = max(-self.max_position, min(self.max_position, raw_target))
        else:
            raw_target = max(0.0, min(self.max_position, raw_target))
        if side == "hold":
            target = current_position
        elif side == "reduce":
            if current_position < 0:
                target = max(current_position, raw_target)
            else:
                target = min(current_position, max(0.0, raw_target))
        elif side == "flat":
            target = 0.0
        elif side == "sell":
            target = min(current_position, raw_target) if allow_short else 0.0
        else:
            target = max(current_position, raw_target)
        if allow_short:
            target = max(-self.max_position, min(self.max_position, target))
        else:
            target = max(0.0, min(self.max_position, target))
        confidence = max(0.0, min(1.0, _as_float(obj.get("confidence"), 0.0)))
        evidence = obj.get("evidence") if isinstance(obj.get("evidence"), list) else []
        risk_flags = obj.get("risk_flags") if isinstance(obj.get("risk_flags"), list) else []
        return TradeIntent(
            timestamp=ts,
            symbol=symbol,
            side=side,
            target_position_fraction=target,
            confidence=confidence,
            thesis=str(obj.get("thesis", ""))[:1000],
            source_agent=self.name,
            evidence=[str(x)[:300] for x in evidence],
            risk_flags=[str(x)[:120] for x in risk_flags],
            metadata={
                "model": self.client.settings.model,
                "dry_run": False,
                "current_position_fraction": current_position,
                "raw_target_position_fraction": raw_target,
                "deepseek_call": call_metadata,
                "portfolio_view": portfolio_view,
                "batch_mode": True,
            },
        )


class DeepSeekBatchMemoryTechnicalAgent(DeepSeekBatchTechnicalAgent):
    name = "technical_agent.deepseek_batch_memory_v1"
    uses_memory = True

    def __init__(self, config: dict, *, dry_run: bool | None = None, experiment_id: str | None = None):
        super().__init__(config, dry_run=dry_run, experiment_id=experiment_id)
        memory_cfg = config.get("agents", {}).get("deepseek_batch_memory_technical", {})
        if "max_tokens" in memory_cfg:
            self.max_tokens = int(memory_cfg["max_tokens"])
        self.last_memory_update: dict[str, Any] = {}

    def decide(self, state: AgentState) -> list[TradeIntent]:
        self.last_memory_update = {}
        if self.dry_run:
            return super().decide(state)
        if not self.client.has_api_key:
            raise DeepSeekClientError("DeepSeek key is not configured. Put DEEPSEEK_API_KEY in .env or environment.")

        symbols_payload: dict[str, Any] = {}
        current_positions: dict[str, float] = {}
        timestamps: dict[str, Any] = {}
        for symbol, symbol_state in sorted(state.symbols.items()):
            payload = symbol_state.model_dump(mode="json")
            portfolio = payload.get("portfolio_stub") or {}
            current_positions[symbol] = _as_float(portfolio.get("position_fraction"), 0.0)
            timestamps[symbol] = payload.get("timestamp")
            symbols_payload[symbol] = {
                "timestamp": payload.get("timestamp"),
                "market": payload.get("market"),
                "technical": _compact(payload.get("technical") or {}),
                "context_technical": _compact(payload.get("context_technical") or {}),
                "portfolio": portfolio,
            }

        prompt_state = {
            "timestamp": state.generated_at_data_time.isoformat() if state.generated_at_data_time else None,
            "primary_timeframe": state.primary_timeframe,
            "context_timeframe": state.context_timeframe,
            "symbols": symbols_payload,
            "memory": state.memory or {},
            "portfolio": {
                "symbol_count": len(symbols_payload),
                "current_positions": current_positions,
                "total_current_exposure_fraction": sum(abs(v) for v in current_positions.values()),
            },
            "risk_constraints": self.config.get("risk", {}),
            "execution_constraints": self.config.get("execution", {}),
            "trade_semantics": {
                "long_only": not bool(self.config.get("execution", {}).get("allow_short", False)),
                "allow_short": bool(self.config.get("execution", {}).get("allow_short", False)),
                "target_position_fraction": "desired signed exposure after this decision; positive is long, negative is short when shorts are allowed",
                "buy": "increase or maintain long exposure",
                "sell": "increase or maintain short exposure when allow_short is true; otherwise do not use sell",
                "hold": "keep the current position unchanged",
                "reduce": "lower absolute exposure without flipping direction",
                "flat": "exit to zero exposure",
                "memory": "use memory as historical context only; do not override current technical evidence or risk constraints",
            },
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a no-news portfolio technical trading agent with layered memory. "
                    "Analyze all provided symbols in one pass. Use only the provided market, technical, "
                    "portfolio, and memory state. Return strict JSON only. "
                    f"Short selling is {'allowed' if bool(self.config.get('execution', {}).get('allow_short', False)) else 'not allowed'}. "
                    "Be cost-aware. "
                    "Do not request external data. Memory is a compressed prior state, not a guarantee; "
                    "update it when current evidence changes."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Return a JSON object with keys: portfolio_view, decisions, memory_update.\n"
                    "portfolio_view must include: market_regime, dominant_theme, total_risk_assessment, summary.\n"
                    "decisions must be an array with exactly one object per input symbol. Each decision object "
                    "must contain: symbol, side (buy|sell|hold|reduce|flat), target_position_fraction (-max..max when shorts are allowed; otherwise 0..max), "
                    "confidence (0..1), thesis, evidence (array), risk_flags (array), invalidation_condition, "
                    "memory_note.\n"
                    "memory_update must contain: portfolio_memory and symbol_memory_updates. "
                    "portfolio_memory should update market_regime, dominant_theme, recent_portfolio_behavior, "
                    "risk_note, last_supervisor_summary. symbol_memory_updates should be an object keyed by symbol; "
                    "each symbol may update bias, bias_confidence, position_thesis, invalidation_condition, "
                    "watch_levels, risk_note. Keep all memory text compact and current.\n"
                    "Compare symbols against each other and prefer the best risk-adjusted opportunities, but every "
                    "symbol still needs a decision. Avoid churn when memory says a position thesis is intact and "
                    "current evidence has not invalidated it.\n"
                    f"Max position fraction per symbol: {self.max_position}.\n"
                    f"State:\n{json.dumps(prompt_state, ensure_ascii=False)}"
                ),
            },
        ]
        try:
            obj = self._chat_json_cached(
                messages,
                symbol="__portfolio_batch_memory__",
                bar_timestamp=state.generated_at_data_time,
            )
        except DeepSeekClientError as exc:
            self.last_memory_update = {
                "portfolio_memory": {
                    "risk_note": f"DeepSeek memory batch request failed; preserve prior memory. {str(exc)[:160]}",
                },
                "symbol_memory_updates": {},
            }
            self._append_call_log({
                "ts": datetime.now(timezone.utc).isoformat(),
                "experiment_id": self.experiment_id,
                "symbol": "__portfolio_batch_memory__",
                "bar_timestamp": str(state.generated_at_data_time) if state.generated_at_data_time is not None else None,
                "cache_hit": False,
                "request_model": self.client.settings.model,
                "error": str(exc)[:500],
                "fallback": "hold_all_symbols_memory_preserved",
                "live_call_count": self.live_call_count,
            })
            return [
                TradeIntent(
                    timestamp=pd.Timestamp(timestamps[symbol]).to_pydatetime(),
                    symbol=symbol,
                    side="hold",
                    target_position_fraction=current_positions.get(symbol, 0.0),
                    confidence=0.0,
                    thesis="Hold current exposure because the portfolio memory batch DeepSeek request failed.",
                    source_agent="technical_agent.deepseek_batch_memory_hold_on_error",
                    evidence=[],
                    risk_flags=["deepseek_batch_memory_error"],
                    metadata={
                        "model": self.client.settings.model,
                        "dry_run": False,
                        "current_position_fraction": current_positions.get(symbol, 0.0),
                        "deepseek_error": str(exc)[:500],
                        "deepseek_call": dict(self.last_call_metadata),
                        "batch_mode": True,
                        "memory_mode": True,
                    },
                )
                for symbol in sorted(symbols_payload)
            ]

        call_metadata = dict(self.last_call_metadata)
        raw_decisions = obj.get("decisions")
        if not isinstance(raw_decisions, list):
            raise DeepSeekClientError("Batch memory model response missing decisions array")

        memory_update = obj.get("memory_update") if isinstance(obj.get("memory_update"), dict) else {}
        self.last_memory_update = memory_update

        by_symbol: dict[str, dict[str, Any]] = {}
        for item in raw_decisions:
            if not isinstance(item, dict):
                continue
            symbol = str(item.get("symbol", "")).upper()
            if symbol in symbols_payload and symbol not in by_symbol:
                by_symbol[symbol] = item

        intents: list[TradeIntent] = []
        portfolio_view = obj.get("portfolio_view") if isinstance(obj.get("portfolio_view"), dict) else {}
        for symbol in sorted(symbols_payload):
            decision = by_symbol.get(symbol)
            if decision is None:
                decision = {
                    "symbol": symbol,
                    "side": "hold",
                    "target_position_fraction": current_positions.get(symbol, 0.0),
                    "confidence": 0.0,
                    "thesis": "Hold because the batch memory response omitted this symbol.",
                    "evidence": [],
                    "risk_flags": ["batch_memory_missing_symbol"],
                }
            intent = self._intent_from_batch_decision(
                symbol,
                decision,
                timestamp=timestamps[symbol],
                current_position=current_positions.get(symbol, 0.0),
                call_metadata=call_metadata,
                portfolio_view=portfolio_view,
            )
            intent.source_agent = self.name
            intent.metadata["memory_mode"] = True
            intent.metadata["memory_note"] = str(decision.get("memory_note", ""))[:500]
            intent.metadata["invalidation_condition"] = str(decision.get("invalidation_condition", ""))[:500]
            intents.append(intent)
        return intents


def _compact(features: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "close", "return_1", "return_3", "return_6", "return_12",
        "ema_fast", "ema_slow", "macd", "macd_signal", "macd_hist", "macd_hist_slope_3",
        "rsi", "rsi_zone", "bb_position", "atr_pct", "adx", "kama_distance_pct",
        "price_above_kama", "volatility_regime", "volume_zscore", "volume_surge",
        "breakout_direction", "trend_state", "data_quality_state", "tradable_after_gap",
        "ladder_bias", "ladder_price_zone", "ladder_structure", "ladder_ema100_200_regime",
        "ladder_fast_width_pct", "ladder_slow_width_pct", "ladder_fast_mid_slope_6",
        "ladder_slow_mid_slope_6", "ladder_distance_to_fast_upper_pct",
        "ladder_distance_to_fast_lower_pct", "ladder_distance_to_slow_upper_pct",
        "ladder_distance_to_slow_lower_pct", "ladder_distance_to_ema100_pct",
        "ladder_distance_to_ema200_pct", "ladder_uptrend", "ladder_downtrend",
    ]
    return {k: features.get(k) for k in keep if k in features}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default
