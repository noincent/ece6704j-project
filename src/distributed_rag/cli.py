from __future__ import annotations

from pathlib import Path

import typer
import uvicorn

from distributed_rag.analysis.compare import compare_experiments
from distributed_rag.analysis.error_analysis import run_error_analysis
from distributed_rag.analysis.figures import plot_policy_figures
from distributed_rag.analysis.qa_cost import summarize_qa_cost
from distributed_rag.analysis.run_set import summarize_run_set
from distributed_rag.analysis.summary import summarize_results
from distributed_rag.data.hotpotqa import build_hotpotqa_paragraph_corpus
from distributed_rag.evaluation.offline_runner import run_offline_experiment
from distributed_rag.retrieval.pipeline import build_index_from_corpus
from distributed_rag.schemas import NetworkConfig
from distributed_rag.services.client import run_distributed_experiment
from distributed_rag.services.generator_service import build_app as build_generator_app
from distributed_rag.services.retriever_service import build_app as build_retriever_app
from distributed_rag.settings import settings
from distributed_rag.utils.config import load_network_profiles, load_yaml
from distributed_rag.utils.logging import setup_logging

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


def _resolve_network(
    *,
    network_profile: str | None,
    network_profiles_path: Path,
    bandwidth_mbps: float,
    rtt_ms: float,
    transfer_time_allowance_s: float,
) -> NetworkConfig:
    if network_profile is None:
        return NetworkConfig(
            bandwidth_mbps=bandwidth_mbps,
            rtt_ms=rtt_ms,
            transfer_time_allowance_s=transfer_time_allowance_s,
        )

    profiles = load_network_profiles(network_profiles_path)
    if network_profile not in profiles:
        raise typer.BadParameter(
            f"Unknown network profile '{network_profile}'. Available: {', '.join(sorted(profiles))}"
        )
    return profiles[network_profile]


def _resolve_generator_settings(
    *,
    generator_config_path: Path | None,
    generator_model: str,
    generator_backend: str | None,
    generator_max_input_tokens: int | None,
    max_new_tokens: int = 64,
) -> tuple[str, str | None, int | None, int]:
    if generator_config_path is None:
        return generator_model, generator_backend, generator_max_input_tokens, max_new_tokens

    generation = load_yaml(generator_config_path).get("generation", {})
    return (
        generation.get("model_name", generator_model),
        generation.get("backend_name", generator_backend),
        generation.get("max_input_tokens", generator_max_input_tokens),
        generation.get("max_new_tokens", max_new_tokens),
    )


@app.callback()
def main() -> None:
    setup_logging(settings.log_level)


@app.command("build-corpus")
def build_corpus(
    split: str = typer.Option("validation"),
    output_dir: Path = typer.Option(Path("artifacts/data")),
    max_examples: int | None = typer.Option(None),
) -> None:
    build_hotpotqa_paragraph_corpus(split=split, output_dir=output_dir, max_examples=max_examples)


@app.command("build-index")
def build_index(
    corpus_path: Path = typer.Option(...),
    index_dir: Path = typer.Option(Path("artifacts/index")),
    model_name: str = typer.Option(settings.embedding_model),
) -> None:
    build_index_from_corpus(corpus_path=corpus_path, index_dir=index_dir, model_name=model_name)


@app.command("run-offline")
def run_offline(
    queries_path: Path = typer.Option(...),
    corpus_path: Path = typer.Option(...),
    index_dir: Path = typer.Option(...),
    output_dir: Path = typer.Option(Path("artifacts/runs/offline_baseline")),
    embedding_model: str = typer.Option(settings.embedding_model),
    generator_config_path: Path | None = typer.Option(None),
    generator_model: str = typer.Option(settings.generator_model),
    generator_backend: str | None = typer.Option(settings.generator_backend),
    generator_max_input_tokens: int | None = typer.Option(settings.generator_max_input_tokens),
    generator_max_new_tokens: int = typer.Option(64),
    skip_generation: bool = typer.Option(False),
    top_k: int = typer.Option(10),
    fixed_budget_bytes: int = typer.Option(6000),
    network_profile: str | None = typer.Option(None),
    network_profiles_path: Path = typer.Option(Path("configs/network_profiles.yaml")),
    bandwidth_mbps: float = typer.Option(20.0),
    rtt_ms: float = typer.Option(50.0),
    transfer_time_allowance_s: float = typer.Option(0.5),
    max_queries: int | None = typer.Option(None),
) -> None:
    generator_model, generator_backend, generator_max_input_tokens, generator_max_new_tokens = (
        _resolve_generator_settings(
            generator_config_path=generator_config_path,
            generator_model=generator_model,
            generator_backend=generator_backend,
            generator_max_input_tokens=generator_max_input_tokens,
            max_new_tokens=generator_max_new_tokens,
        )
    )
    network = _resolve_network(
        network_profile=network_profile,
        network_profiles_path=network_profiles_path,
        bandwidth_mbps=bandwidth_mbps,
        rtt_ms=rtt_ms,
        transfer_time_allowance_s=transfer_time_allowance_s,
    )
    run_offline_experiment(
        queries_path=queries_path,
        corpus_path=corpus_path,
        index_dir=index_dir,
        output_dir=output_dir,
        embedding_model=embedding_model,
        generator_model=generator_model,
        generator_backend=generator_backend,
        generator_max_input_tokens=generator_max_input_tokens,
        generator_max_new_tokens=generator_max_new_tokens,
        skip_generation=skip_generation,
        top_k=top_k,
        fixed_budget_bytes=fixed_budget_bytes,
        network=network,
        max_queries=max_queries,
    )


@app.command("serve-retriever")
def serve_retriever(
    corpus_path: Path = typer.Option(...),
    index_dir: Path = typer.Option(...),
    embedding_model: str = typer.Option(settings.embedding_model),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8001),
) -> None:
    app_ = build_retriever_app(
        corpus_path=corpus_path,
        index_dir=index_dir,
        embedding_model=embedding_model,
    )
    uvicorn.run(app_, host=host, port=port)


@app.command("serve-generator")
def serve_generator(
    generator_config_path: Path | None = typer.Option(None),
    generator_model: str = typer.Option(settings.generator_model),
    generator_backend: str | None = typer.Option(settings.generator_backend),
    max_input_tokens: int | None = typer.Option(settings.generator_max_input_tokens),
    max_new_tokens: int = typer.Option(64),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8002),
) -> None:
    generator_model, generator_backend, max_input_tokens, max_new_tokens = (
        _resolve_generator_settings(
            generator_config_path=generator_config_path,
            generator_model=generator_model,
            generator_backend=generator_backend,
            generator_max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )
    )
    app_ = build_generator_app(
        generator_model=generator_model,
        generator_backend=generator_backend,
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
    )
    uvicorn.run(app_, host=host, port=port)


@app.command("run-distributed")
def run_distributed(
    queries_path: Path = typer.Option(...),
    retriever_url: str = typer.Option(...),
    generator_url: str = typer.Option(...),
    output_dir: Path = typer.Option(Path("artifacts/runs/distributed_baseline")),
    top_k: int = typer.Option(10),
    fixed_budget_bytes: int = typer.Option(6000),
    network_profile: str | None = typer.Option(None),
    network_profiles_path: Path = typer.Option(Path("configs/network_profiles.yaml")),
    bandwidth_mbps: float = typer.Option(20.0),
    rtt_ms: float = typer.Option(50.0),
    transfer_time_allowance_s: float = typer.Option(0.5),
    max_queries: int | None = typer.Option(None),
) -> None:
    network = _resolve_network(
        network_profile=network_profile,
        network_profiles_path=network_profiles_path,
        bandwidth_mbps=bandwidth_mbps,
        rtt_ms=rtt_ms,
        transfer_time_allowance_s=transfer_time_allowance_s,
    )
    run_distributed_experiment(
        queries_path=queries_path,
        retriever_url=retriever_url,
        generator_url=generator_url,
        output_dir=output_dir,
        network=network,
        fixed_budget_bytes=fixed_budget_bytes,
        top_k=top_k,
        max_queries=max_queries,
    )


@app.command("run-profile-sweep")
def run_profile_sweep(
    queries_path: Path = typer.Option(...),
    corpus_path: Path = typer.Option(...),
    index_dir: Path = typer.Option(...),
    output_root: Path = typer.Option(Path("artifacts/runs/profile_sweep")),
    embedding_model: str = typer.Option(settings.embedding_model),
    generator_config_path: Path | None = typer.Option(None),
    generator_model: str = typer.Option(settings.generator_model),
    generator_backend: str | None = typer.Option(settings.generator_backend),
    generator_max_input_tokens: int | None = typer.Option(settings.generator_max_input_tokens),
    generator_max_new_tokens: int = typer.Option(64),
    skip_generation: bool = typer.Option(False),
    profiles: str = typer.Option("loose,moderate,strict,very_strict"),
    network_profiles_path: Path = typer.Option(Path("configs/network_profiles.yaml")),
    top_k: int = typer.Option(10),
    fixed_budget_bytes: int = typer.Option(6000),
    max_queries: int | None = typer.Option(None),
) -> None:
    generator_model, generator_backend, generator_max_input_tokens, generator_max_new_tokens = (
        _resolve_generator_settings(
            generator_config_path=generator_config_path,
            generator_model=generator_model,
            generator_backend=generator_backend,
            generator_max_input_tokens=generator_max_input_tokens,
            max_new_tokens=generator_max_new_tokens,
        )
    )
    profile_map = load_network_profiles(network_profiles_path)
    for profile_name in [name.strip() for name in profiles.split(",") if name.strip()]:
        if profile_name not in profile_map:
            raise typer.BadParameter(
                f"Unknown network profile '{profile_name}'. "
                f"Available: {', '.join(sorted(profile_map))}"
            )
        run_offline_experiment(
            queries_path=queries_path,
            corpus_path=corpus_path,
            index_dir=index_dir,
            output_dir=output_root / profile_name,
            embedding_model=embedding_model,
            generator_model=generator_model,
            generator_backend=generator_backend,
            generator_max_input_tokens=generator_max_input_tokens,
            generator_max_new_tokens=generator_max_new_tokens,
            skip_generation=skip_generation,
            top_k=top_k,
            fixed_budget_bytes=fixed_budget_bytes,
            network=profile_map[profile_name],
            max_queries=max_queries,
        )


@app.command("summarize-results")
def summarize_results_command(
    results_path: Path = typer.Option(...),
    output_dir: Path | None = typer.Option(None),
) -> None:
    summarize_results(results_path, output_dir=output_dir)


@app.command("compare-results")
def compare_results_command(
    left_results_path: Path = typer.Option(...),
    right_results_path: Path = typer.Option(...),
    left_label: str = typer.Option("left"),
    right_label: str = typer.Option("right"),
    output_dir: Path | None = typer.Option(None),
) -> None:
    compare_experiments(
        left_results_path,
        right_results_path,
        left_label=left_label,
        right_label=right_label,
        output_dir=output_dir,
    )


@app.command("summarize-run-set")
def summarize_run_set_command(
    run: list[str] = typer.Option(..., "--run"),
    output_dir: Path = typer.Option(Path("artifacts/analysis/run_set")),
) -> None:
    summarize_run_set(run, output_dir=output_dir)


@app.command("summarize-qa-cost")
def summarize_qa_cost_command(
    run: list[str] = typer.Option(..., "--run"),
    output_dir: Path = typer.Option(Path("artifacts/qa_eval/full_generation_existing")),
) -> None:
    summarize_qa_cost(run, output_dir=output_dir)


@app.command("plot-policy-figures")
def plot_policy_figures_command(
    budget_summary_path: Path = typer.Option(
        Path("artifacts/policy_only/summary_budget_progression/run_set_summary.csv")
    ),
    topk_summary_path: Path = typer.Option(
        Path("artifacts/policy_only/summary_topk_sweep_very_strict/run_set_summary.csv")
    ),
    output_dir: Path = typer.Option(Path("artifacts/policy_only/figures")),
) -> None:
    paths = plot_policy_figures(
        budget_summary_path=budget_summary_path,
        topk_summary_path=topk_summary_path,
        output_dir=output_dir,
    )
    for path in paths:
        typer.echo(path)


@app.command("error-analysis")
def error_analysis_command(
    results_path: Path = typer.Option(...),
    output_dir: Path | None = typer.Option(None),
) -> None:
    run_error_analysis(results_path, output_dir=output_dir)


if __name__ == "__main__":
    app()
