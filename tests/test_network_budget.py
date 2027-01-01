from pathlib import Path

import pytest

from distributed_rag.policies.adaptive import AdaptiveScorePerBytePolicy
from distributed_rag.policies.base import payload_budget_bytes, wire_capacity_bytes
from distributed_rag.policies.fixed_budget import FixedBudgetPolicy
from distributed_rag.policies.oracle import OracleEvidenceAwarePolicy
from distributed_rag.schemas import Chunk, NetworkConfig
from distributed_rag.utils.config import load_network_profiles

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def chunk(size):
    return Chunk(chunk_id=str(size), text="x" * size, token_count=1)


@pytest.mark.parametrize(
    "policy", [FixedBudgetPolicy(325), AdaptiveScorePerBytePolicy(), OracleEvidenceAwarePolicy()]
)
def test_very_strict_utf8_boundary_and_empty_selection(policy):
    network = load_network_profiles(CONFIGS / "network_profiles.yaml")["very_strict"]
    exact = Chunk(chunk_id="exact", text="é" * 162 + "x", token_count=1)
    over = exact.model_copy(update={"text": exact.text + "x"})
    decision = policy.select([exact], network)
    assert decision.selected_chunks == [exact]
    assert decision.total_bytes == 325
    assert decision.estimated_transfer_time_s == pytest.approx(0.020)

    for candidates in ([over], []):
        empty = policy.select(candidates, network)
        assert empty.selected_chunks == []
        assert empty.total_bytes == 0
        # One 300-byte envelope is still sent.
        assert empty.estimated_transfer_time_s == pytest.approx(0.0096)


@pytest.mark.parametrize("policy", [AdaptiveScorePerBytePolicy(), OracleEvidenceAwarePolicy()])
def test_stress_profile_charges_overhead_once_and_retains_original_rule(policy):
    current = load_network_profiles(CONFIGS / "network_profiles.yaml")["very_strict"]
    legacy = load_network_profiles(CONFIGS / "network_profiles_historical.yaml")["very_strict"]
    # 625 bytes can cross the link, of which 300 are framing.
    assert wire_capacity_bytes(current) == wire_capacity_bytes(legacy) == 625
    assert payload_budget_bytes(current) == 325
    assert payload_budget_bytes(legacy) == 625
    decision = policy.select([chunk(500)], current)
    assert not decision.selected_chunks
    assert decision.estimated_transfer_time_s <= current.transfer_time_allowance_s
    full = policy.select([chunk(100), chunk(225), chunk(1)], current)
    assert full.total_bytes == 325
    assert full.estimated_transfer_time_s == pytest.approx(0.020)
    assert full.metadata["budget_scope"] == "wire"

    original = policy.select([chunk(500)], legacy)
    assert original.total_bytes == 500
    assert original.estimated_transfer_time_s == pytest.approx(0.0256)
    assert original.metadata["budget_scope"] == "payload"


def test_exactly_enough_for_overhead_vs_impossible_packet():
    network = NetworkConfig(bandwidth_mbps=0.008, transfer_time_allowance_s=0.3)
    assert payload_budget_bytes(network) == 0
    with pytest.raises(ValueError, match="cannot cover"):
        payload_budget_bytes(NetworkConfig(bandwidth_mbps=0.008, transfer_time_allowance_s=0.299))


@pytest.mark.parametrize(
    "params",
    [
        {"bandwidth_mbps": 0},
        {"bandwidth_mbps": float("inf")},
        {"payload_overhead_bytes": -1},
        {"transfer_time_allowance_s": -1},
        {"rtt_ms": -1},
        {"budget_scope": "unknown"},
    ],
)
def test_invalid_link_settings(params):
    with pytest.raises(ValueError):
        NetworkConfig.model_validate({"bandwidth_mbps": 1, **params})


def test_whole_byte_boundary_is_not_lost_to_float_rounding():
    network = NetworkConfig(
        bandwidth_mbps=0.008, transfer_time_allowance_s=1.001, payload_overhead_bytes=2
    )
    assert wire_capacity_bytes(network) == 1001
    assert payload_budget_bytes(network) == 999
    # Replay preserves the original float truncation as well as its text-only cap.
    legacy = network.model_copy(update={"budget_scope": "payload"})
    assert payload_budget_bytes(legacy) == 1000


def test_impossible_envelope_rejected_before_study_work(tmp_path):
    from distributed_rag.evaluation.offline_runner import run_offline_experiment
    from distributed_rag.services.client import run_distributed_experiment

    network = NetworkConfig(bandwidth_mbps=0.008, transfer_time_allowance_s=0.010)
    common = dict(queries_path=tmp_path / "missing", output_dir=tmp_path / "out", network=network)
    with pytest.raises(ValueError, match="cannot cover"):
        run_offline_experiment(
            **common,
            corpus_path=tmp_path,
            index_dir=tmp_path,
            embedding_model="unused",
            generator_model="unused",
        )
    with pytest.raises(ValueError, match="cannot cover"):
        run_distributed_experiment(**common, retriever_url="unused", generator_url="unused")
    assert not common["output_dir"].exists()
