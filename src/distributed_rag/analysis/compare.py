from __future__ import annotations

from pathlib import Path

import pandas as pd

from distributed_rag.analysis.common import analysis_output_dir, save_frame
from distributed_rag.analysis.summary import summarize_results


def compare_experiments(
    left: str | Path,
    right: str | Path,
    *,
    left_label: str = "left",
    right_label: str = "right",
    output_dir: str | Path | None = None,
    print_table: bool = True,
) -> pd.DataFrame:
    left_summary = summarize_results(left, print_table=False)
    right_summary = summarize_results(right, print_table=False)

    merged = left_summary.merge(
        right_summary,
        on="policy_name",
        suffixes=(f"_{left_label}", f"_{right_label}"),
    )

    for metric in [
        "avg_candidate_pool_evidence_recall",
        "avg_selected_set_evidence_recall",
        "avg_final_prompt_evidence_recall",
        "avg_exact_match",
        "avg_f1",
        "avg_latency_s",
        "avg_total_bytes",
        "avg_selected_set_jaccard_vs_other_policies",
    ]:
        merged[f"delta_{metric}"] = (
            merged[f"{metric}_{right_label}"] - merged[f"{metric}_{left_label}"]
        )

    out_dir = analysis_output_dir(Path(left).parent if Path(left).is_file() else left, output_dir)
    save_frame(merged, out_dir, f"comparison_{left_label}_vs_{right_label}")
    if print_table:
        print(merged.to_string(index=False))
        print(f"\nSaved comparison to {out_dir}")
    return merged
