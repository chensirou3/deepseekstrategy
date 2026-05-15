from agent_trading_lab.backtest.research_loop import _intent_target
from agent_trading_lab.risk.guard import check_entry


def test_buy_intent_cannot_reduce_existing_position():
    assert _intent_target("buy", 0.05, 0.12) == 0.12
    assert _intent_target("buy", 0.18, 0.12) == 0.18


def test_hold_and_flat_have_distinct_position_semantics():
    assert _intent_target("hold", 0.0, 0.12) == 0.12
    assert _intent_target("flat", 0.12, 0.12) == 0.0
    assert _intent_target("reduce", 0.04, 0.12) == 0.04


def test_risk_blocks_low_confidence_entries():
    decision = check_entry(
        {"atr_pct": 0.01, "tradable_after_gap": True},
        {"risk": {"max_position_fraction": 0.2, "min_confidence_for_entry": 0.7}},
        0.1,
        confidence=0.5,
        current_position_fraction=0.0,
    )
    assert not decision.allowed
    assert "confidence_below_entry_minimum" in decision.hard_constraints_triggered


def test_risk_blocks_entry_cooldown():
    decision = check_entry(
        {"atr_pct": 0.01, "tradable_after_gap": True},
        {"risk": {"max_position_fraction": 0.2}},
        0.1,
        confidence=0.9,
        current_position_fraction=0.0,
        cooldown_bars_remaining=2,
    )
    assert not decision.allowed
    assert "entry_cooldown_active" in decision.hard_constraints_triggered
