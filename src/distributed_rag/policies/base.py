from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal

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


def bytes_per_second(network: NetworkConfig) -> float:
    return network.bandwidth_mbps * 1_000_000 / 8


def wire_capacity_bytes(network: NetworkConfig) -> int:
    """Whole bytes available for a single transfer, including the envelope."""
    # A float such as 1.001 can otherwise lose a byte at the floor boundary.
    return int(
        Decimal(str(network.bandwidth_mbps))
        * 125_000
        * Decimal(str(network.transfer_time_allowance_s))
    )


def payload_budget_bytes(network: NetworkConfig) -> int:
    """Whole text bytes left after the fixed cost of one transfer, excluding RTT."""
    if network.budget_scope == "payload":
        # Reproduce the original floating-point calculation for historical runs.
        return int(bytes_per_second(network) * network.transfer_time_allowance_s)
    capacity = wire_capacity_bytes(network)
    if capacity < network.payload_overhead_bytes:
        raise ValueError(
            f"Transfer capacity ({capacity} bytes) cannot cover the configured "
            f"overhead ({network.payload_overhead_bytes} bytes)"
        )
    return capacity - network.payload_overhead_bytes


def estimate_transfer_time_s(total_bytes: int, network: NetworkConfig) -> float:
    return (total_bytes + network.payload_overhead_bytes) / bytes_per_second(network)


def select_within_budget(ranked: list[Chunk], budget_bytes: int) -> tuple[list[Chunk], int]:
    """Keep whole passages in the supplied order, skipping ones that no longer fit."""
    selected = []
    used = 0
    for chunk in ranked:
        size = chunk.byte_size
        if used + size <= budget_bytes:
            selected.append(chunk)
            used += size
    return selected, used
