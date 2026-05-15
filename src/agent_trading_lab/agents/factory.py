from __future__ import annotations

from agent_trading_lab.agents.deepseek_technical import (
    DeepSeekBatchMemoryTechnicalAgent,
    DeepSeekBatchTechnicalAgent,
    DeepSeekTechnicalAgent,
)
from agent_trading_lab.agents.protocols import TechnicalAgentProtocol
from agent_trading_lab.agents.technical import RuleBasedTechnicalAgent


def build_technical_agent(config: dict, agent_type: str = "rule", *, experiment_id: str | None = None) -> TechnicalAgentProtocol:
    normalized = agent_type.strip().lower()
    if normalized in {"rule", "rule_based", "rule_based_v1"}:
        return RuleBasedTechnicalAgent(config)
    if normalized in {"deepseek", "deepseek_v1"}:
        return DeepSeekTechnicalAgent(config, dry_run=False, experiment_id=experiment_id)
    if normalized in {"deepseek_batch", "deepseek_batch_v1", "batch"}:
        return DeepSeekBatchTechnicalAgent(config, dry_run=False, experiment_id=experiment_id)
    if normalized in {"deepseek_batch_memory", "deepseek_batch_memory_v1", "batch_memory"}:
        return DeepSeekBatchMemoryTechnicalAgent(config, dry_run=False, experiment_id=experiment_id)
    if normalized in {"deepseek_dry_run", "dry_run"}:
        return DeepSeekTechnicalAgent(config, dry_run=True, experiment_id=experiment_id)
    raise ValueError(f"Unknown technical agent type: {agent_type}")
