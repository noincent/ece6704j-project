from __future__ import annotations

from distributed_rag.policies.base import (
    TransferPolicy,
    estimate_transfer_time_s,
    select_within_budget,
)
from distributed_rag.schemas import Chunk, NetworkConfig, TransferDecision


class FixedBudgetPolicy(TransferPolicy):
    name = "fixed_budget"

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes = budget_bytes

    def select(
        self,
        candidates: list[Chunk],
        network: NetworkConfig,
        query_supporting_chunk_ids: set[str] | None = None,
    ) -> TransferDecision:
        selected, used = select_within_budget(candidates, self.budget_bytes)

        return TransferDecision(
            policy_name=self.name,
            selected_chunks=selected,
            total_bytes=used,
            estimated_transfer_time_s=estimate_transfer_time_s(used, network),
            metadata={"budget_bytes": self.budget_bytes},
        )
