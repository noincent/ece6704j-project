from __future__ import annotations

from distributed_rag.policies.base import TransferPolicy, estimate_transfer_time_s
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
        budget_bytes = int((network.bandwidth_mbps * 1_000_000 / 8) * network.transfer_time_allowance_s)

        ranked = sorted(
            candidates,
            key=lambda c: (
                1 if c.chunk_id in support_ids else 0,
                (1 if c.chunk_id in support_ids else 0) / max(c.byte_size, 1),
                float(c.retrieval_score or 0.0),
            ),
            reverse=True,
        )

        selected: list[Chunk] = []
        used = 0
        for chunk in ranked:
            if used + chunk.byte_size > budget_bytes:
                continue
            selected.append(chunk)
            used += chunk.byte_size

        return TransferDecision(
            policy_name=self.name,
            selected_chunks=selected,
            total_bytes=used,
            estimated_transfer_time_s=estimate_transfer_time_s(used, network),
            metadata={"budget_bytes": budget_bytes, "oracle": True},
        )
