from __future__ import annotations

from distributed_rag.policies.base import TransferPolicy, estimate_transfer_time_s
from distributed_rag.schemas import Chunk, NetworkConfig, TransferDecision


class FullTransferPolicy(TransferPolicy):
    name = "full_transfer"

    def select(
        self,
        candidates: list[Chunk],
        network: NetworkConfig,
        query_supporting_chunk_ids: set[str] | None = None,
    ) -> TransferDecision:
        total_bytes = sum(c.byte_size for c in candidates)
        return TransferDecision(
            policy_name=self.name,
            selected_chunks=candidates,
            total_bytes=total_bytes,
            estimated_transfer_time_s=estimate_transfer_time_s(total_bytes, network),
        )
