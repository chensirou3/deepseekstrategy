from datetime import datetime, timezone

from agent_trading_lab.agents.deepseek_technical import DeepSeekTechnicalAgent
from agent_trading_lab.agents.factory import build_technical_agent
from agent_trading_lab.common.schemas import AgentState
from agent_trading_lab.llm.deepseek import DeepSeekClientError, _extract_content, _parse_json_content


def _state() -> AgentState:
    return AgentState.model_validate({
        "schema_version": "0.1",
        "mode": "test",
        "primary_timeframe": "1h",
        "context_timeframe": "4h",
        "generated_at_data_time": datetime.now(timezone.utc),
        "symbols": {
            "TEST": {
                "timestamp": datetime.now(timezone.utc),
                "market": {"close": 100.0, "volume": 1.0},
                "technical": {
                    "trend_state": "bullish",
                    "macd_hist": 1.0,
                    "macd_hist_slope_3": 1.0,
                    "rsi": 60,
                    "rsi_zone": "strong",
                    "price_above_kama": True,
                    "kama_distance_pct": 0.01,
                    "breakout_direction": "up",
                    "adx": 30,
                    "bb_position": 0.8,
                    "volatility_regime": "normal",
                    "volume_surge": False,
                    "data_quality_state": "normal",
                    "tradable_after_gap": True,
                },
                "context_technical": {"trend_state": "bullish"},
                "events": None,
                "portfolio_stub": {},
            }
        },
    })


def test_factory_rule_agent_decides():
    agent = build_technical_agent({"risk": {"max_position_fraction": 0.2}}, "rule")
    intents = agent.decide(_state())
    assert len(intents) == 1
    assert intents[0].side == "buy"


def test_deepseek_dry_run_uses_same_contract():
    agent = DeepSeekTechnicalAgent({"risk": {"max_position_fraction": 0.2}}, dry_run=True)
    intents = agent.decide(_state())
    assert len(intents) == 1
    assert intents[0].source_agent == "technical_agent.deepseek_dry_run"


def test_deepseek_hold_preserves_existing_position_and_sends_portfolio():
    agent = DeepSeekTechnicalAgent({"risk": {"max_position_fraction": 0.2}}, dry_run=False)
    captured = {}

    def fake_chat_json(messages, **kwargs):
        captured["messages"] = messages
        return {
            "side": "hold",
            "target_position_fraction": 0.0,
            "confidence": 0.6,
            "thesis": "existing position remains valid",
            "evidence": [],
            "risk_flags": [],
        }

    agent._chat_json_cached = fake_chat_json
    symbol_state = _state().symbols["TEST"].model_dump(mode="json")
    symbol_state["portfolio_stub"] = {"position_fraction": 0.12, "position_age_bars": 3}

    intent = agent._decide_symbol("TEST", symbol_state)

    assert intent.side == "hold"
    assert intent.target_position_fraction == 0.12
    assert "portfolio" in captured["messages"][1]["content"]
    assert "hold keeps the current position" in captured["messages"][1]["content"]


def test_parse_json_content_with_fence():
    fence = chr(96) * 3
    parsed = _parse_json_content(f"{fence}json\n{{\"side\": \"hold\"}}\n{fence}")
    assert parsed["side"] == "hold"


def test_extract_content_rejects_null_body():
    try:
        _extract_content(None)
        assert False, "expected DeepSeekClientError"
    except DeepSeekClientError as exc:
        assert "null JSON body" in str(exc)


def test_deepseek_hold_on_error_preserves_position():
    agent = DeepSeekTechnicalAgent({"risk": {"max_position_fraction": 0.2}}, dry_run=False)
    symbol_state = _state().symbols["TEST"].model_dump(mode="json")
    symbol_state["portfolio_stub"] = {"position_fraction": 0.12, "position_age_bars": 3}

    intent = agent._hold_intent_on_error("TEST", symbol_state, DeepSeekClientError("boom"))

    assert intent.side == "hold"
    assert intent.target_position_fraction == 0.12
    assert intent.source_agent == "technical_agent.deepseek_hold_on_error"
    assert "deepseek_error" in intent.risk_flags
