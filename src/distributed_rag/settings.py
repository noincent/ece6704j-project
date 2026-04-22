from __future__ import annotations

from dataclasses import dataclass
import os


def _optional_int_env(name: str) -> int | None:
    value = os.getenv(name)
    if value in (None, ""):
        return None
    return int(value)


@dataclass(slots=True)
class Settings:
    log_level: str = os.getenv("DISTRIBUTED_RAG_LOG_LEVEL", "INFO")
    embedding_model: str = os.getenv(
        "DISTRIBUTED_RAG_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    generator_model: str = os.getenv(
        "DISTRIBUTED_RAG_GENERATOR_MODEL",
        "google/t5gemma-2b-2b-ul2-it",
    )
    generator_backend: str | None = os.getenv("DISTRIBUTED_RAG_GENERATOR_BACKEND")
    generator_max_input_tokens: int | None = _optional_int_env(
        "DISTRIBUTED_RAG_GENERATOR_MAX_INPUT_TOKENS"
    )


settings = Settings()
