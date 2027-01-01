from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from distributed_rag.prompts import PromptBuildResult, build_budgeted_qa_prompt
from distributed_rag.schemas import Chunk

logger = logging.getLogger(__name__)


def _fallback_max_input_tokens(model_name: str, backend_name: str) -> int:
    model_name = model_name.lower()
    if "long-t5" in model_name:
        return 2048
    if backend_name == "hf_causal_lm":
        return 2048
    return 512


def _resolve_model_max_length(
    tokenizer: Any,
    *,
    model_name: str,
    backend_name: str,
) -> int:
    max_length = getattr(tokenizer, "model_max_length", None)
    if isinstance(max_length, int) and 0 < max_length < 100_000:
        return max_length
    return _fallback_max_input_tokens(model_name, backend_name)


class GeneratorBackend(ABC):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @property
    @abstractmethod
    def backend_name(self) -> str: ...

    @property
    @abstractmethod
    def tokenizer(self) -> Any: ...

    @property
    @abstractmethod
    def default_max_input_tokens(self) -> int: ...

    @abstractmethod
    def generate_text(self, prompt: str, *, max_new_tokens: int) -> tuple[str, dict[str, Any]]: ...

    def build_prompt(
        self,
        question: str,
        chunks: list[Chunk],
        *,
        max_input_tokens: int,
    ) -> PromptBuildResult:
        return build_budgeted_qa_prompt(
            question=question,
            chunks=chunks,
            tokenizer=self.tokenizer,
            max_input_tokens=max_input_tokens,
        )


class HuggingFaceSeq2SeqBackend(GeneratorBackend):
    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer, pipeline

        super().__init__(model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._pipeline = pipeline(
            "text2text-generation",
            model=model_name,
            tokenizer=self._tokenizer,
        )
        self._default_max_input_tokens = _resolve_model_max_length(
            self._tokenizer,
            model_name=model_name,
            backend_name=self.backend_name,
        )

    @property
    def backend_name(self) -> str:
        return "hf_seq2seq"

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def default_max_input_tokens(self) -> int:
        return self._default_max_input_tokens

    def generate_text(self, prompt: str, *, max_new_tokens: int) -> tuple[str, dict[str, Any]]:
        outputs = self._pipeline(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        raw_text = outputs[0]["generated_text"]
        return raw_text.strip(), {
            "raw_generated_text": raw_text,
            "task": "text2text-generation",
        }


class HuggingFaceCausalLMBackend(GeneratorBackend):
    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer, pipeline

        super().__init__(model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._pipeline = pipeline(
            "text-generation",
            model=model_name,
            tokenizer=self._tokenizer,
        )
        self._default_max_input_tokens = _resolve_model_max_length(
            self._tokenizer,
            model_name=model_name,
            backend_name=self.backend_name,
        )

    @property
    def backend_name(self) -> str:
        return "hf_causal_lm"

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def default_max_input_tokens(self) -> int:
        return self._default_max_input_tokens

    def generate_text(self, prompt: str, *, max_new_tokens: int) -> tuple[str, dict[str, Any]]:
        outputs = self._pipeline(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )
        raw_text = outputs[0]["generated_text"]
        return raw_text.strip(), {
            "raw_generated_text": raw_text,
            "task": "text-generation",
        }


def infer_backend_name(model_name: str) -> str:
    lowered = model_name.lower()
    if any(name in lowered for name in ("t5", "bart", "pegasus")):
        return "hf_seq2seq"
    return "hf_causal_lm"


def build_generator_backend(
    model_name: str,
    backend_name: str | None = None,
) -> GeneratorBackend:
    resolved_backend = backend_name or infer_backend_name(model_name)
    if resolved_backend == "hf_seq2seq":
        return HuggingFaceSeq2SeqBackend(model_name)
    if resolved_backend == "hf_causal_lm":
        return HuggingFaceCausalLMBackend(model_name)
    raise ValueError(f"Unsupported generator backend: {resolved_backend}")


def _prompt_metadata(
    *,
    backend_name: str,
    model_name: str,
    max_input_tokens: int,
    prompt_result: PromptBuildResult,
) -> dict[str, Any]:
    return {
        "backend_name": backend_name,
        "dropped_chunk_ids": prompt_result.dropped_chunk_ids,
        "final_prompt": prompt_result.prompt,
        "final_prompt_chunk_ids": [chunk.chunk_id for chunk in prompt_result.used_chunks],
        "final_prompt_chunk_token_counts": prompt_result.chunk_token_counts,
        "input_chunk_ids": [chunk.chunk_id for chunk in prompt_result.used_chunks],
        "max_input_tokens": max_input_tokens,
        "model_name": model_name,
        "prompt_question": prompt_result.prompt_question,
        "prompt_token_count": prompt_result.prompt_token_count,
        "truncated_chunk_ids": prompt_result.truncated_chunk_ids,
    }


@dataclass(slots=True)
class PromptBudgeter:
    """Tokenizer-only prompt builder for policy analysis runs."""

    model_name: str
    backend_name: str | None = None
    max_input_tokens: int | None = None
    tokenizer: Any = field(init=False)

    def __post_init__(self) -> None:
        self.backend_name = self.backend_name or infer_backend_name(self.model_name)
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.max_input_tokens is None:
            self.max_input_tokens = _resolve_model_max_length(
                self.tokenizer,
                model_name=self.model_name,
                backend_name=self.backend_name,
            )
        logger.info(
            "Initialized tokenizer-only prompt budgeter backend=%s model=%s max_input_tokens=%s",
            self.backend_name,
            self.model_name,
            self.max_input_tokens,
        )

    def build_metadata(self, question: str, chunks: list[Chunk]) -> dict[str, Any]:
        prompt_result = build_budgeted_qa_prompt(
            question=question,
            chunks=chunks,
            tokenizer=self.tokenizer,
            max_input_tokens=self.max_input_tokens,
        )
        return {
            **_prompt_metadata(
                backend_name=self.backend_name or infer_backend_name(self.model_name),
                model_name=self.model_name,
                max_input_tokens=self.max_input_tokens,
                prompt_result=prompt_result,
            ),
            "generation_skipped": True,
        }


@dataclass(slots=True)
class Generator:
    model_name: str
    max_new_tokens: int = 64
    backend_name: str | None = None
    max_input_tokens: int | None = None
    backend: GeneratorBackend = field(init=False)

    def __post_init__(self) -> None:
        self.backend = build_generator_backend(self.model_name, self.backend_name)
        self.backend_name = self.backend.backend_name
        if self.max_input_tokens is None:
            self.max_input_tokens = self.backend.default_max_input_tokens
        logger.info(
            "Initialized generator backend=%s model=%s max_input_tokens=%s",
            self.backend_name,
            self.model_name,
            self.max_input_tokens,
        )

    def _build_prompt(self, question: str, chunks: list[Chunk]) -> PromptBuildResult:
        return self.backend.build_prompt(
            question=question,
            chunks=chunks,
            max_input_tokens=self.max_input_tokens,
        )

    def generate(self, question: str, chunks: list[Chunk]) -> tuple[str, dict[str, Any]]:
        prompt_result = self._build_prompt(question, chunks)
        start = time.perf_counter()
        text, backend_metadata = self.backend.generate_text(
            prompt_result.prompt,
            max_new_tokens=self.max_new_tokens,
        )
        latency = time.perf_counter() - start
        return text, {
            **_prompt_metadata(
                backend_name=self.backend_name,
                model_name=self.model_name,
                max_input_tokens=self.max_input_tokens,
                prompt_result=prompt_result,
            ),
            "generation_latency_s": latency,
            "generation_skipped": False,
            **backend_metadata,
        }
