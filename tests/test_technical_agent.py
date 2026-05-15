from datetime import datetime, timezone

from agent_trading_lab.agents.technical import RuleBasedTechnicalAgent


def test_rule_based_technical_agent_buy_signal():
    cfg = {
        "risk": {"max_position_fraction": 0.2},
        "agents": {"technical": {"entry_score_threshold": 0.35}},
    }
    agent = RuleBasedTechnicalAgent(cfg)
    state = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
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
            "volume_surge": True,
            "data_quality_state": "normal",
            "tradable_after_gap": True,
        },
        "context_technical": {"trend_state": "bullish"},
    }
    intent = agent.make_intent("TEST", state)
    assert intent.side == "buy"
    assert intent.target_position_fraction > 0
