from __future__ import annotations

from pathlib import Path

import pandas as pd

from distributed_rag.analysis.common import analysis_output_dir, load_results_frame, save_frame

SUMMARY_COLUMNS = [
    "policy_name",
    "n",
    "avg_total_bytes",
    "avg_candidate_pool_evidence_recall",
    "avg_selected_set_evidence_recall",
    "avg_final_prompt_evidence_recall",
    "avg_exact_match",
    "avg_f1",
    "avg_latency_s",
    "avg_transfer_latency_s",
    "avg_retrieval_latency_s",
    "avg_generation_latency_s",
    "avg_first_gold_chunk_rank",
    "avg_second_gold_chunk_rank",
    "both_gold_in_top_k_rate",
    "avg_selected_chunk_count",
    "avg_final_prompt_chunk_count",
    "avg_dropped_chunk_count",
    "avg_truncated_chunk_count",
    "avg_distractor_ratio_final_prompt",
    "avg_gold_evidence_token_share_final_prompt",
    "avg_prompt_token_count",
    "queries_with_prompt_drops_rate",
    "queries_with_prompt_truncation_rate",
    "avg_selected_set_jaccard_vs_other_policies",
]


def _mean_jaccard(series: pd.Series) -> float:
    values: list[float] = []
    for item in series.dropna():
        if isinstance(item, dict):
            values.extend(float(v) for v in item.values())
    if not values:
        return 1.0
    return sum(values) / len(values)


def summarize_results(
    path: str | Path,
    *,
    output_dir: str | Path | None = None,
    print_table: bool = True,
) -> pd.DataFrame:
    frame = load_results_frame(path)
    if frame.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    grouped = frame.groupby("policy_name", sort=False)
    summary = pd.DataFrame(
        {
            "policy_name": list(grouped.groups.keys()),
            "n": grouped.size().values,
            "avg_total_bytes": grouped["total_bytes"].mean().values,
            "avg_candidate_pool_evidence_recall": grouped["candidate_pool_evidence_recall"]
            .mean()
            .values,
            "avg_selected_set_evidence_recall": grouped["selected_set_evidence_recall"]
            .mean()
            .values,
            "avg_final_prompt_evidence_recall": grouped["final_prompt_evidence_recall"]
            .mean()
            .values,
            "avg_exact_match": grouped["exact_match"].mean().values,
            "avg_f1": grouped["f1"].mean().values,
            "avg_latency_s": grouped["latency_s"].mean().values,
            "avg_transfer_latency_s": grouped["transfer_latency_s"].mean().values,
            "avg_retrieval_latency_s": grouped["retrieval_latency_s"].mean().values,
            "avg_generation_latency_s": grouped["generation_latency_s"].mean().values,
            "avg_first_gold_chunk_rank": grouped["first_gold_chunk_rank"].mean().values,
            "avg_second_gold_chunk_rank": grouped["second_gold_chunk_rank"].mean().values,
            "both_gold_in_top_k_rate": grouped["both_gold_chunks_in_top_k"].mean().values,
            "avg_selected_chunk_count": grouped["selected_chunk_count"].mean().values,
            "avg_final_prompt_chunk_count": grouped["final_prompt_chunk_count"].mean().values,
            "avg_dropped_chunk_count": grouped["dropped_chunk_count"].mean().values,
            "avg_truncated_chunk_count": grouped["truncated_chunk_count"].mean().values,
            "avg_distractor_ratio_final_prompt": grouped["distractor_ratio_final_prompt"]
            .mean()
            .values,
            "avg_gold_evidence_token_share_final_prompt": grouped[
                "gold_evidence_token_share_final_prompt"
            ]
            .mean()
            .values,
            "avg_prompt_token_count": grouped["metadata.prompt_token_count"].mean().values,
            "queries_with_prompt_drops_rate": grouped["dropped_chunk_count"]
            .apply(lambda s: (s > 0).mean())
            .values,
            "queries_with_prompt_truncation_rate": grouped["truncated_chunk_count"]
            .apply(lambda s: (s > 0).mean())
            .values,
            "avg_selected_set_jaccard_vs_other_policies": grouped[
                "metadata.selected_set_jaccard_vs_policy"
            ]
            .apply(_mean_jaccard)
            .values,
        }
    )[SUMMARY_COLUMNS]

    out_dir = analysis_output_dir(path, output_dir)
    save_frame(summary, out_dir, "policy_summary")
    if print_table:
        print(summary.to_string(index=False))
        print(f"\nSaved summary to {out_dir}")
    return summary
