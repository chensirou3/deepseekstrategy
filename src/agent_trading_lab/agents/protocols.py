from __future__ import annotations

from typing import Protocol

from agent_trading_lab.common.schemas import AgentState, TradeIntent


class TechnicalAgentProtocol(Protocol):
    name: str

    def decide(self, state: AgentState) -> list[TradeIntent]:
        """Return trade intents for symbols available in the state."""
        ...
