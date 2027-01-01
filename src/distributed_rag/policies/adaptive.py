from __future__ import annotations

from fractions import Fraction

from distributed_rag.policies.base import (
    TransferPolicy,
    estimate_transfer_time_s,
    payload_budget_bytes,
    select_within_budget,
)
from distributed_rag.schemas import Chunk, NetworkConfig, TransferDecision


class AdaptiveScorePerBytePolicy(TransferPolicy):
    name = "adaptive_score_per_byte"

    def select(
        self,
        candidates: list[Chunk],
        network: NetworkConfig,
        query_supporting_chunk_ids: set[str] | None = None,
    ) -> TransferDecision:
        budget_bytes = payload_budget_bytes(network)

        def score_per_byte(chunk: Chunk) -> Fraction | float:
            score = chunk.retrieval_score or 0.0
            size = max(chunk.byte_size, 1)
            if network.budget_scope == "payload":
                return score / size  # Preserve the historical floating-point ordering.
            # Equal decimal densities (e.g. 0.3 / 3 and 0.1 / 1) must stay tied.
            return Fraction(str(score)) / size

        ranked = sorted(candidates, key=score_per_byte, reverse=True)

        selected, used = select_within_budget(ranked, budget_bytes)

        return TransferDecision(
            policy_name=self.name,
            selected_chunks=selected,
            total_bytes=used,
            estimated_transfer_time_s=estimate_transfer_time_s(used, network),
            metadata={"budget_bytes": budget_bytes, "budget_scope": network.budget_scope},
        )
