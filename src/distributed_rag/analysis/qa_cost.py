from __future__ import annotations

from pathlib import Path

import pandas as pd

from distributed_rag.analysis.common import load_results_frame
from distributed_rag.utils.io import ensure_dir

SUMMARY_COLUMNS = [
    "run_label",
    "policy_name",
    "n",
    "avg_total_bytes",
    "avg_prompt_tokens",
    "avg_latency_s",
    "avg_retrieval_latency_s",
    "avg_transfer_latency_s",
    "avg_generation_latency_s",
    "raw_exact_match",
    "raw_f1",
    "normalized_exact_match",
    "normalized_f1",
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


def _truncate(text: str, limit: int = 220) -> str:
    clean = " ".join(str(text).split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _summarize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["run_label", "policy_name"], sort=False)
    summary = pd.DataFrame(
        {
            "run_label": [label for label, _ in grouped.groups],
            "policy_name": [policy for _, policy in grouped.groups],
            "n": grouped.size().values,
            "avg_total_bytes": grouped["total_bytes"].mean().values,
            "avg_prompt_tokens": grouped["metadata.prompt_token_count"].mean().values,
            "avg_latency_s": grouped["latency_s"].mean().values,
            "avg_retrieval_latency_s": grouped["retrieval_latency_s"].mean().values,
            "avg_transfer_latency_s": grouped["transfer_latency_s"].mean().values,
            "avg_generation_latency_s": grouped["generation_latency_s"].mean().values,
            "raw_exact_match": grouped["raw_exact_match"].mean().values,
            "raw_f1": grouped["raw_f1"].mean().values,
            "normalized_exact_match": grouped["normalized_exact_match"].mean().values,
            "normalized_f1": grouped["normalized_f1"].mean().values,
        }
    )
    return summary[SUMMARY_COLUMNS]


def _bucket_summary(frame: pd.DataFrame) -> pd.DataFrame:
    bucketed = frame.dropna(subset=["qa_error_bucket"]).copy()
    if bucketed.empty:
        return pd.DataFrame(
            columns=["run_label", "policy_name", "qa_error_bucket", "count", "fraction"]
        )
    counts = (
        bucketed.groupby(["run_label", "policy_name", "qa_error_bucket"], sort=False)
        .size()
        .reset_index(name="count")
    )
    totals = bucketed.groupby(["run_label", "policy_name"], sort=False).size()
    counts["fraction"] = counts.apply(
        lambda row: row["count"] / totals.loc[(row["run_label"], row["policy_name"])],
        axis=1,
    )
    return counts


def _examples_markdown(frame: pd.DataFrame, *, max_examples_per_bucket: int = 2) -> str:
    rows = []
    bucketed = frame.dropna(subset=["qa_error_bucket"]).sort_values(
        ["run_label", "qa_error_bucket", "policy_name", "query_id"]
    )
    for (_run_label, _bucket), group in bucketed.groupby(
        ["run_label", "qa_error_bucket"],
        sort=False,
    ):
        rows.append(group.head(max_examples_per_bucket))
    if not rows:
        return "# QA Error Examples\n\nNo examples available.\n"

    examples = pd.concat(rows, ignore_index=True)
    lines = [
        "# QA Error Examples",
        "",
        "Examples are selected from existing full-generation artifacts. Extracted answers are "
        "diagnostic and should not be read as human semantic judgments.",
        "",
    ]
    for _, row in examples.iterrows():
        lines.extend(
            [
                f"## {row['run_label']} / {row['qa_error_bucket']}",
                "",
                f"- Policy: `{row['policy_name']}`",
                f"- Query: `{row['query_id']}`",
                f"- Question: {_truncate(row['question'], 260)}",
                f"- Gold: `{row['gold_answer']}`",
                f"- Raw prediction: {_truncate(row['predicted_answer'])}",
                f"- Extracted prediction: `{_truncate(row['normalized_predicted_answer'], 160)}`",
                f"- Raw F1 / normalized F1: `{row['raw_f1']:.3f}` / `{row['normalized_f1']:.3f}`",
                "",
            ]
        )
    return "\n".join(lines)


def summarize_qa_cost(
    run_specs: list[str],
    *,
    output_dir: str | Path,
    print_table: bool = True,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for spec in run_specs:
        label, path = _parse_run_spec(spec)
        frame = load_results_frame(path)
        if frame.empty:
            continue
        frame.insert(0, "run_label", label)
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out_dir = ensure_dir(output_dir)

    summary = (
        _summarize_frame(combined)
        if not combined.empty
        else pd.DataFrame(columns=SUMMARY_COLUMNS)
    )
    summary.to_csv(out_dir / "qa_quality_cost_summary.csv", index=False)
    (out_dir / "qa_quality_cost_summary.md").write_text(
        _markdown_table(summary),
        encoding="utf-8",
    )

    buckets = (
        _bucket_summary(combined)
        if not combined.empty
        else pd.DataFrame(
            columns=["run_label", "policy_name", "qa_error_bucket", "count", "fraction"]
        )
    )
    buckets.to_csv(out_dir / "qa_error_buckets.csv", index=False)
    examples = (
        _examples_markdown(combined)
        if not combined.empty
        else "# QA Error Examples\n\nNo rows found.\n"
    )
    (out_dir / "qa_error_examples.md").write_text(examples, encoding="utf-8")

    if print_table:
        print(summary.to_string(index=False))
        print(f"\nSaved QA/cost summary to {out_dir}")
    return summary
