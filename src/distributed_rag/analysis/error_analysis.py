from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from distributed_rag.analysis.common import analysis_output_dir, load_results_frame


def _query_policy_sets(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["query_id", "policy_name"]).reset_index(drop=True)


def run_error_analysis(
    path: str | Path,
    *,
    output_dir: str | Path | None = None,
    print_report: bool = True,
) -> Path:
    frame = load_results_frame(path)
    out_dir = analysis_output_dir(path, output_dir)
    report_path = out_dir / "error_analysis.md"

    if frame.empty:
        report_path.write_text("# Error analysis\n\nNo rows found.\n", encoding="utf-8")
        return report_path

    frame = _query_policy_sets(frame)
    by_query = frame.groupby("query_id", sort=False)

    same_evidence_queries = [
        query_id
        for query_id, group in by_query
        if group["selected_set_evidence_recall"].nunique() == 1
    ]
    adaptive_beats_full = frame.pivot(index="query_id", columns="policy_name", values="f1")
    adaptive_beats_full_queries = adaptive_beats_full.index[
        adaptive_beats_full.get("adaptive_score_per_byte", 0)
        > adaptive_beats_full.get("full_transfer", 0)
    ].tolist()
    oracle_not_beating_adaptive_queries = adaptive_beats_full.index[
        adaptive_beats_full.get("oracle_evidence_aware", 0)
        <= adaptive_beats_full.get("adaptive_score_per_byte", 0)
    ].tolist()
    retrieval_ceiling_queries = [
        query_id
        for query_id, group in by_query
        if group["candidate_pool_evidence_recall"].iloc[0] < 1.0
    ]
    prompt_drop_queries = [
        query_id
        for query_id, group in by_query
        if (group["final_prompt_evidence_recall"] < group["selected_set_evidence_recall"]).any()
    ]
    high_similarity_queries = []
    for query_id, group in by_query:
        overlaps = []
        for item in group["metadata.selected_set_jaccard_vs_policy"]:
            if isinstance(item, dict):
                overlaps.extend(float(v) for v in item.values())
        if overlaps and (sum(overlaps) / len(overlaps)) >= 0.9:
            high_similarity_queries.append(query_id)

    causes = []
    if retrieval_ceiling_queries:
        causes.append(
            f"- Retrieval ceiling: {len(retrieval_ceiling_queries)} "
            "queries had candidate_pool_evidence_recall < 1.0."
        )
    if prompt_drop_queries:
        causes.append(
            f"- Prompt trimming: {len(prompt_drop_queries)} "
            "queries lost gold evidence between selected set and final prompt."
        )
    if high_similarity_queries:
        causes.append(
            f"- Policy similarity: {len(high_similarity_queries)} "
            "queries had high selected-set overlap across policies."
        )
    if not causes:
        causes.append("- No single dominant bottleneck detected from the current heuristics.")

    report = "\n".join(
        [
            "# Error analysis",
            "",
            "## Scientific sanity check",
            *causes,
            "",
            "## Query buckets",
            f"- Queries where all policies had the same selected-set evidence recall: "
            f"{same_evidence_queries}",
            f"- Queries where adaptive beat full_transfer on F1: {adaptive_beats_full_queries}",
            f"- Queries where oracle did not beat adaptive: {oracle_not_beating_adaptive_queries}",
            f"- Queries where candidate-pool recall < 1.0: {retrieval_ceiling_queries}",
            f"- Queries where final-prompt recall dropped below selected-set recall: "
            f"{prompt_drop_queries}",
            "",
        ]
    )
    report_path.write_text(report, encoding="utf-8")

    details = {
        "same_evidence_queries": same_evidence_queries,
        "adaptive_beats_full_queries": adaptive_beats_full_queries,
        "oracle_not_beating_adaptive_queries": oracle_not_beating_adaptive_queries,
        "retrieval_ceiling_queries": retrieval_ceiling_queries,
        "prompt_drop_queries": prompt_drop_queries,
        "high_similarity_queries": high_similarity_queries,
    }
    (out_dir / "error_analysis.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    if print_report:
        print(report)
        print(f"Saved error analysis to {report_path}")
    return report_path
