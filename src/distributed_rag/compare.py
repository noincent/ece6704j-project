"""Compare whole-passage transfer policies on one ranked JSON input."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from decimal import Decimal
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from distributed_rag.evaluation.metrics import evidence_recall
from distributed_rag.policies.adaptive import AdaptiveScorePerBytePolicy
from distributed_rag.policies.base import payload_budget_bytes, wire_capacity_bytes
from distributed_rag.policies.fixed_budget import FixedBudgetPolicy
from distributed_rag.policies.full import FullTransferPolicy
from distributed_rag.policies.oracle import OracleEvidenceAwarePolicy
from distributed_rag.schemas import Chunk, NetworkConfig, TransferDecision
from distributed_rag.utils.config import load_network_profiles
from distributed_rag.utils.text import approx_token_count, byte_size_utf8

# The wheel bundles the same examples and profiles used by source checkouts.
PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE if (PACKAGE / "examples").is_dir() else PACKAGE.parents[1]
NonBlank = Annotated[str, Field(pattern=r"\S")]


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous inputs instead of silently taking the final field value."""
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"Duplicate JSON field {name!r}")
        fields[name] = value
    return fields


class Passage(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: NonBlank
    text: NonBlank
    score: FiniteFloat


class RankedInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    passages: list[Passage]
    supporting_ids: list[NonBlank] = Field(default_factory=list)
    question: str | None = None

    def chunks(self) -> list[Chunk]:
        if len({p.id for p in self.passages}) != len(self.passages):
            raise ValueError("Passage IDs must be unique")
        if len(set(self.supporting_ids)) != len(self.supporting_ids):
            raise ValueError("Supporting IDs must be unique")
        return [
            Chunk(
                chunk_id=p.id,
                text=p.text,
                token_count=approx_token_count(p.text),
                retrieval_score=p.score,
            )
            for p in self.passages
        ]


def compare(data: RankedInput, network: NetworkConfig) -> dict:
    candidates = data.chunks()
    budget = payload_budget_bytes(network)
    # Use the link budget for the retrieval-order baseline, unlike the course sweep.
    ordered = FixedBudgetPolicy(budget).select(candidates, network)
    greedy = AdaptiveScorePerBytePolicy().select(candidates, network)
    full = FullTransferPolicy().select(candidates, network)

    support = set(data.supporting_ids)
    pool = [chunk.chunk_id for chunk in candidates]

    def summarize(decision: TransferDecision) -> dict:
        ids = [chunk.chunk_id for chunk in decision.selected_chunks]
        selected = set(ids)
        dropped = [key for key in pool if key not in selected]
        milliseconds = Decimal(str(decision.estimated_transfer_time_s)) * 1000
        if milliseconds > sys.float_info.max:
            raise ValueError("Transfer time is too large to report in milliseconds")
        row = {
            "selected_ids": ids,
            "dropped_ids": dropped,
            "text_bytes": decision.total_bytes,
            "total_bytes": decision.total_bytes + network.payload_overhead_bytes,
            "transfer_ms": float(milliseconds),
        }
        if support:
            row["recall"] = evidence_recall(selected, support)
            row["lost_ids"] = [key for key in dropped if key in support]
        return row

    report = {
        "network": network.model_dump(),
        "capacity_bytes": wire_capacity_bytes(network),
        "text_budget_bytes": budget,
        "policies": {"retrieval_order": summarize(ordered), "score_per_byte": summarize(greedy)},
        "references": {"unconstrained": summarize(full)},
    }
    if support:
        report["supporting_ids"] = data.supporting_ids
        report["unretrieved_ids"] = sorted(support.difference(pool))
        oracle = OracleEvidenceAwarePolicy().select(candidates, network, support)
        report["references"]["label_aware"] = summarize(oracle)
    return report


def print_report(report: dict) -> None:
    link = report["network"]
    print(
        f"Simulated link  {link['bandwidth_mbps']:g} Mb/s for "
        f"{link['transfer_time_allowance_s'] * 1000:g} ms  |  "
        f"{report['capacity_bytes']} B capacity  |  "
        f"{link['payload_overhead_bytes']} B overhead  |  {report['text_budget_bytes']} B text"
    )
    if link["budget_scope"] == "payload":
        print("Historical replay charges overhead only in transfer time. Selections may run over.")

    labeled = "supporting_ids" in report
    if labeled:
        labels = (
            f"Supporting IDs  {json.dumps(report['supporting_ids'])}  |  "
            f"Missing from retrieval  {json.dumps(report['unretrieved_ids'])}"
        )
        print(textwrap.fill(labels, width=100, break_on_hyphens=False))
    names = {
        "retrieval_order": "Retrieval order",
        "score_per_byte": "Score per byte",
        "unconstrained": "Unconstrained",
        "label_aware": "Label-aware oracle",
    }
    rows = [*report["policies"].values(), *report["references"].values()]
    width = max(len("Selected IDs"), *(len(json.dumps(row["selected_ids"])) for row in rows))
    dropped_key = "lost_ids" if labeled else "dropped_ids"
    dropped_label = "Lost support" if labeled else "Dropped IDs"
    # Keep the compact table for small examples. Long ID lists get their own lines
    # so the unconstrained reference cannot push all the metrics off screen.
    wide = width + max(len(json.dumps(row[dropped_key])) for row in rows) > 40
    for group, title in [("policies", "Policies"), ("references", "References")]:
        if wide:
            print(f"\n{title}")
            for name, row in report[group].items():
                print(
                    f"{names[name]}  |  {row['text_bytes']} B text  |  {row['total_bytes']} B total"
                    f"  |  {row['transfer_ms']:.7g} ms"
                    + (f"  |  Recall {row['recall']:.2f}" if labeled else "")
                )
                for key, label in (("selected_ids", "Selected IDs"), (dropped_key, dropped_label)):
                    print(
                        textwrap.fill(
                            f"  {label}  {json.dumps(row[key])}",
                            width=100,
                            subsequent_indent="    ",
                            break_on_hyphens=False,
                        )
                    )
            continue
        print(
            f"\n{title:<18} {'Selected IDs':<{width}}  Text B  Total B   Time ms"
            + ("  Recall  Lost support" if labeled else "  Dropped IDs")
        )
        for name, row in report[group].items():
            ids = json.dumps(row["selected_ids"])
            print(
                f"{names[name]:<18} {ids:<{width}}  {row['text_bytes']:>6}  {row['total_bytes']:>7}"
                f"  {row['transfer_ms']:>8.7g}  "
                + (
                    f"{row['recall']:>6.2f}  {json.dumps(row['lost_ids'])}"
                    if labeled
                    else json.dumps(row["dropped_ids"])
                )
            )


def link_from_args(args: argparse.Namespace) -> NetworkConfig:
    if args.profile:
        profiles = load_network_profiles(ROOT / "configs/network_profiles.yaml")
        if args.profile not in profiles:
            raise ValueError(f"Unknown profile {args.profile!r}. Choose from {', '.join(profiles)}")
        settings = profiles[args.profile].model_dump()
    else:
        settings = {
            "bandwidth_mbps": 0.008,
            "transfer_time_allowance_s": 0.08,
            "payload_overhead_bytes": 16,
        }
    if args.bandwidth_mbps is not None:
        settings["bandwidth_mbps"] = args.bandwidth_mbps
    if args.milliseconds is not None:
        settings["transfer_time_allowance_s"] = float(Decimal(str(args.milliseconds)) / 1000)
    if args.overhead_bytes is not None:
        settings["payload_overhead_bytes"] = args.overhead_bytes
    if args.historical:
        settings["budget_scope"] = "payload"
    return NetworkConfig.model_validate(settings)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Defaults are 0.008 Mb/s, 80 ms and 16 B overhead. Flags override profile values.",
    )
    parser.add_argument("input", nargs="?", help="JSON file, '-' for stdin, or omit for demo")
    parser.add_argument("--profile", help="Named link profile such as very_strict")
    parser.add_argument("--bandwidth-mbps", type=float, help="Decimal megabits per second")
    parser.add_argument("--milliseconds", type=float, help="Serialization allowance in ms")
    parser.add_argument("--overhead-bytes", type=int, help="One envelope per transfer")
    parser.add_argument("--historical", action="store_true", help="Replay the text-only cap")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    args = parser.parse_args()
    try:
        path = ROOT / "examples/bridge.json" if args.input is None else args.input
        raw = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        data = RankedInput.model_validate(parsed)
        report = compare(data, link_from_args(args))
        if args.json:
            print(json.dumps(report, indent=2, allow_nan=False))
            return
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))

    if data.question:
        print(data.question)
    if args.input is None:
        print("Synthetic passages in retrieval order")
        for p in data.passages:
            print(f"{p.id}  {byte_size_utf8(p.text)} B  score {p.score:.2f}  {p.text}")
        print()
    print_report(report)


if __name__ == "__main__":
    main()
