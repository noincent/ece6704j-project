from __future__ import annotations

from distributed_rag.policies.base import (
    TransferPolicy,
    estimate_transfer_time_s,
    payload_budget_bytes,
    select_within_budget,
)
from distributed_rag.schemas import Chunk, NetworkConfig, TransferDecision


class OracleEvidenceAwarePolicy(TransferPolicy):
    name = "oracle_evidence_aware"

    def select(
        self,
        candidates: list[Chunk],
        network: NetworkConfig,
        query_supporting_chunk_ids: set[str] | None = None,
    ) -> TransferDecision:
        support_ids = query_supporting_chunk_ids or set()
        budget_bytes = payload_budget_bytes(network)

        ranked = sorted(
            candidates,
            key=lambda c: (
                1 if c.chunk_id in support_ids else 0,
                (1 if c.chunk_id in support_ids else 0) / max(c.byte_size, 1),
                float(c.retrieval_score or 0.0),
            ),
            reverse=True,
        )

        selected, used = select_within_budget(ranked, budget_bytes)

        return TransferDecision(
            policy_name=self.name,
            selected_chunks=selected,
            total_bytes=used,
            estimated_transfer_time_s=estimate_transfer_time_s(used, network),
            metadata={
                "budget_bytes": budget_bytes,
                "budget_scope": network.budget_scope,
                "oracle": True,
            },
        )
