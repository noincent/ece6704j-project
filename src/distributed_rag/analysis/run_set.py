from __future__ import annotations

from pathlib import Path

import pandas as pd

from distributed_rag.analysis.common import save_frame
from distributed_rag.analysis.summary import summarize_results
from distributed_rag.utils.io import ensure_dir

RUN_SET_COLUMNS = [
    "run_label",
    "policy_name",
    "n",
    "avg_total_bytes",
    "avg_selected_set_jaccard_vs_other_policies",
    "avg_candidate_pool_evidence_recall",
    "avg_selected_set_evidence_recall",
    "avg_final_prompt_evidence_recall",
    "avg_selected_chunk_count",
    "avg_final_prompt_chunk_count",
    "avg_dropped_chunk_count",
    "avg_truncated_chunk_count",
    "avg_distractor_ratio_final_prompt",
    "avg_gold_evidence_token_share_final_prompt",
    "avg_prompt_token_count",
    "avg_exact_match",
    "avg_f1",
]


def _parse_run_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Run spec must be formatted as label=path: {spec}")
    label, path = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Run label cannot be empty: {spec}")
    return label, Path(path.strip())


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    rendered = frame.copy()
    for column in rendered.columns:
        if pd.api.types.is_numeric_dtype(rendered[column]):
            rendered[column] = rendered[column].map(
                lambda value: "" if pd.isna(value) else f"{float(value):.3f}"
            )
        else:
            rendered[column] = rendered[column].fillna("")
    widths = {
        column: max(len(str(column)), *(len(str(value)) for value in rendered[column]))
        for column in rendered.columns
    }
    header = (
        "| "
        + " | ".join(str(column).ljust(widths[column]) for column in rendered.columns)
        + " |"
    )
    separator = (
        "| "
        + " | ".join("-" * widths[column] for column in rendered.columns)
        + " |"
    )
    rows = [
        "| "
        + " | ".join(
            str(row[column]).ljust(widths[column]) for column in rendered.columns
        )
        + " |"
        for _, row in rendered.iterrows()
    ]
    return "\n".join([header, separator, *rows]) + "\n"


def summarize_run_set(
    run_specs: list[str],
    *,
    output_dir: str | Path,
    print_table: bool = True,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for spec in run_specs:
        label, path = _parse_run_spec(spec)
        summary = summarize_results(path, print_table=False)
        summary.insert(0, "run_label", label)
        frames.append(summary)

    combined = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=RUN_SET_COLUMNS)
    )
    combined = combined[RUN_SET_COLUMNS]

    out_dir = ensure_dir(output_dir)
    save_frame(combined, out_dir, "run_set_summary")
    markdown_path = out_dir / "run_set_summary.md"
    markdown_path.write_text(_markdown_table(combined))

    if print_table:
        print(combined.to_string(index=False))
        print(f"\nSaved run-set summary to {out_dir}")
    return combined
