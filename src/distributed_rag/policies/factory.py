from __future__ import annotations

from distributed_rag.policies.adaptive import AdaptiveScorePerBytePolicy
from distributed_rag.policies.fixed_budget import FixedBudgetPolicy
from distributed_rag.policies.full import FullTransferPolicy
from distributed_rag.policies.oracle import OracleEvidenceAwarePolicy
from distributed_rag.policies.base import TransferPolicy


def build_default_policies(fixed_budget_bytes: int) -> list[TransferPolicy]:
    return [
        FullTransferPolicy(),
        FixedBudgetPolicy(budget_bytes=fixed_budget_bytes),
        AdaptiveScorePerBytePolicy(),
        OracleEvidenceAwarePolicy(),
    ]
