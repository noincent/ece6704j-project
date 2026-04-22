from __future__ import annotations

# ruff: noqa: E402,I001
# Matplotlib cache/backend settings must be set before importing pyplot.

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "distributed_rag_matplotlib"),
)
os.environ.setdefault(
    "XDG_CACHE_HOME",
    str(Path(tempfile.gettempdir()) / "distributed_rag_cache"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from distributed_rag.utils.io import ensure_dir


POLICY_LABELS = {
    "full_transfer": "Full transfer",
    "fixed_budget": "Fixed budget",
    "adaptive_score_per_byte": "Adaptive score/byte",
    "oracle_evidence_aware": "Oracle evidence-aware",
}

POLICY_COLORS = {
    "full_transfer": "#6f6f6f",
    "fixed_budget": "#4c78a8",
    "adaptive_score_per_byte": "#f58518",
    "oracle_evidence_aware": "#54a24b",
}

BUDGET_ORDER = [
    "moderate_top10",
    "strict_top10",
    "very_strict_top10",
    "very_strict_top20",
]
TOPK_ORDER = ["topk5", "topk10", "topk20", "topk30"]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "figure.dpi": 160,
            "font.size": 11,
            "legend.fontsize": 10,
        }
    )


def _ordered(frame: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    out = frame.copy()
    out["run_label"] = pd.Categorical(out["run_label"], categories=order, ordered=True)
    return out.sort_values(["run_label", "policy_name"])


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    paths = [output_dir / f"{stem}.svg", output_dir / f"{stem}.png"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def _plot_policy_lines(
    frame: pd.DataFrame,
    *,
    metric: str,
    ylabel: str,
    title: str,
    output_dir: Path,
    stem: str,
    order: list[str],
) -> list[Path]:
    data = _ordered(frame, order)
    x_labels = [label.replace("_", "\n") for label in order]
    x = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for policy, policy_frame in data.groupby("policy_name", sort=False):
        values = []
        for run_label in order:
            selected = policy_frame[policy_frame["run_label"] == run_label]
            values.append(float(selected[metric].iloc[0]) if not selected.empty else float("nan"))
        ax.plot(
            x,
            values,
            marker="o",
            linewidth=2.2,
            color=POLICY_COLORS.get(policy),
            label=POLICY_LABELS.get(policy, policy),
        )
    ax.set_xticks(x, x_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    return _save(fig, output_dir, stem)


def _plot_topk_candidate_recall(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    data = _ordered(frame, TOPK_ORDER)
    candidate = (
        data.groupby("run_label", observed=True)["avg_candidate_pool_evidence_recall"]
        .mean()
        .reindex(TOPK_ORDER)
    )
    x = [5, 10, 20, 30]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(x, candidate.values, marker="o", linewidth=2.4, color="#222222")
    ax.set_xticks(x)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Retriever candidate pool size (top-k)")
    ax.set_ylabel("Candidate-pool evidence recall")
    ax.set_title("Retrieval depth improves candidate evidence recall")
    return _save(fig, output_dir, "topk_candidate_recall")


def _plot_selected_recall_topk(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    data = _ordered(frame, TOPK_ORDER)
    x_labels = [label.replace("topk", "k=") for label in TOPK_ORDER]
    x = list(range(len(TOPK_ORDER)))
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for policy in [
        "full_transfer",
        "fixed_budget",
        "adaptive_score_per_byte",
        "oracle_evidence_aware",
    ]:
        policy_frame = data[data["policy_name"] == policy]
        values = []
        for run_label in TOPK_ORDER:
            selected = policy_frame[policy_frame["run_label"] == run_label]
            values.append(
                float(selected["avg_selected_set_evidence_recall"].iloc[0])
                if not selected.empty
                else float("nan")
            )
        ax.plot(
            x,
            values,
            marker="o",
            linewidth=2.2,
            color=POLICY_COLORS.get(policy),
            label=POLICY_LABELS.get(policy, policy),
        )
    ax.set_xticks(x, x_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Selected-set evidence recall")
    ax.set_xlabel("Retriever candidate pool size")
    ax.set_title("Very strict transfer: selected evidence by policy")
    ax.legend(loc="best", frameon=False)
    return _save(fig, output_dir, "very_strict_selected_recall_by_policy")


def _plot_bytes_vs_evidence(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    data = frame[frame["run_label"].isin(["very_strict_top10", "very_strict_top20"])].copy()
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    markers = {"very_strict_top10": "o", "very_strict_top20": "s"}
    for _, row in data.iterrows():
        policy = row["policy_name"]
        label = f"{POLICY_LABELS.get(policy, policy)} ({row['run_label'].replace('_', ' ')})"
        ax.scatter(
            row["avg_total_bytes"],
            row["avg_selected_set_evidence_recall"],
            s=82,
            marker=markers.get(row["run_label"], "o"),
            color=POLICY_COLORS.get(policy),
            label=label,
            alpha=0.9,
        )
    ax.set_xlabel("Average transferred bytes")
    ax.set_ylabel("Selected-set evidence recall")
    ax.set_ylim(0, 1.05)
    ax.set_title("Transfer cost vs evidence preservation")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    return _save(fig, output_dir, "bytes_vs_evidence_tradeoff")


def plot_policy_figures(
    *,
    budget_summary_path: str | Path,
    topk_summary_path: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    _setup_style()
    output = ensure_dir(output_dir)
    budget = pd.read_csv(budget_summary_path)
    topk = pd.read_csv(topk_summary_path)

    paths: list[Path] = []
    paths.extend(
        _plot_policy_lines(
            budget,
            metric="avg_selected_set_jaccard_vs_other_policies",
            ylabel="Selected-set Jaccard",
            title="Policy overlap decreases as transfer constraints tighten",
            output_dir=output,
            stem="jaccard_by_regime",
            order=BUDGET_ORDER,
        )
    )
    paths.extend(
        _plot_policy_lines(
            budget,
            metric="avg_selected_set_evidence_recall",
            ylabel="Selected-set evidence recall",
            title="Evidence retention separates under strict budgets",
            output_dir=output,
            stem="evidence_recall_by_regime",
            order=BUDGET_ORDER,
        )
    )
    paths.extend(_plot_topk_candidate_recall(topk, output))
    paths.extend(_plot_selected_recall_topk(topk, output))
    paths.extend(_plot_bytes_vs_evidence(budget, output))
    return paths
