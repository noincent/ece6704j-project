from __future__ import annotations

from collections.abc import Iterator

from distributed_rag.policies.adaptive import AdaptiveScorePerBytePolicy
from distributed_rag.policies.base import TransferPolicy
from distributed_rag.policies.fixed_budget import FixedBudgetPolicy
from distributed_rag.policies.full import FullTransferPolicy
from distributed_rag.policies.oracle import OracleEvidenceAwarePolicy
from distributed_rag.schemas import Chunk, NetworkConfig, TransferDecision


def build_default_policies(fixed_budget_bytes: int) -> list[TransferPolicy]:
    return [
        FullTransferPolicy(),
        FixedBudgetPolicy(budget_bytes=fixed_budget_bytes),
        AdaptiveScorePerBytePolicy(),
        OracleEvidenceAwarePolicy(),
    ]


def study_decisions(
    policies: list[TransferPolicy],
    candidates: list[Chunk],
    network: NetworkConfig,
    support_ids: set[str],
) -> Iterator[TransferDecision]:
    """Keep corpus annotations and query labels out of deployable policy inputs."""
    passages = [c.model_copy(update={"is_gold_support": None}) for c in candidates]
    for policy in policies:
        if isinstance(policy, OracleEvidenceAwarePolicy):
            yield policy.select(passages, network, query_supporting_chunk_ids=support_ids)
        else:
            yield policy.select(passages, network)
