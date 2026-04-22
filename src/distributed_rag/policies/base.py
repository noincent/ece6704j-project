from __future__ import annotations

from abc import ABC, abstractmethod

from distributed_rag.schemas import Chunk, NetworkConfig, TransferDecision


class TransferPolicy(ABC):
    name: str

    @abstractmethod
    def select(
        self,
        candidates: list[Chunk],
        network: NetworkConfig,
        query_supporting_chunk_ids: set[str] | None = None,
    ) -> TransferDecision:
        raise NotImplementedError


def estimate_transfer_time_s(total_bytes: int, network: NetworkConfig) -> float:
    bytes_per_second = (network.bandwidth_mbps * 1_000_000) / 8
    return (total_bytes + network.payload_overhead_bytes) / max(bytes_per_second, 1e-9)
