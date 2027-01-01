from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from distributed_rag.schemas import Chunk


class TokenizerLike(Protocol):
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list]: ...

    def decode(
        self,
        token_ids: list,
        *,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str: ...


@dataclass(slots=True)
class PromptBuildResult:
    prompt: str
    prompt_question: str
    used_chunks: list[Chunk]
    dropped_chunk_ids: list[str]
    truncated_chunk_ids: list[str]
    prompt_token_count: int
    chunk_token_counts: dict[str, int]


def _format_chunk(idx: int, chunk: Chunk) -> str:
    return f"[{idx}] {chunk.title or 'Context'}: {chunk.text}"


def _prompt_token_count(tokenizer: TokenizerLike, prompt: str) -> int:
    try:
        encoded = tokenizer(prompt, add_special_tokens=True, verbose=False)
    except TypeError:
        encoded = tokenizer(prompt, add_special_tokens=True)
    return len(encoded["input_ids"])


def _text_token_ids(tokenizer: TokenizerLike, text: str) -> list:
    try:
        encoded = tokenizer(text, add_special_tokens=False, verbose=False)
    except TypeError:
        encoded = tokenizer(text, add_special_tokens=False)
    return encoded["input_ids"]


def text_token_count(tokenizer: TokenizerLike, text: str) -> int:
    return len(_text_token_ids(tokenizer, text))


def _copy_chunk_with_text(chunk: Chunk, text: str) -> Chunk:
    metadata = dict(chunk.metadata)
    metadata["truncated_for_prompt"] = True
    return chunk.model_copy(
        update={
            "text": text,
            "metadata": metadata,
        }
    )


def _truncate_question_to_fit(
    question: str,
    tokenizer: TokenizerLike,
    max_input_tokens: int,
) -> str:
    question_tokens = _text_token_ids(tokenizer, question)
    low = 0
    high = len(question_tokens)
    best = ""

    while low <= high:
        mid = (low + high) // 2
        candidate = tokenizer.decode(
            question_tokens[:mid],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        prompt = build_qa_prompt(candidate, [])
        if _prompt_token_count(tokenizer, prompt) <= max_input_tokens:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1

    return best


def _truncate_chunk_to_fit(
    question: str,
    accepted_chunks: list[Chunk],
    chunk: Chunk,
    tokenizer: TokenizerLike,
    max_input_tokens: int,
) -> Chunk | None:
    chunk_tokens = _text_token_ids(tokenizer, chunk.text)
    low = 0
    high = len(chunk_tokens)
    best: Chunk | None = None

    while low <= high:
        mid = (low + high) // 2
        candidate_text = tokenizer.decode(
            chunk_tokens[:mid],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        candidate_chunk = _copy_chunk_with_text(chunk, candidate_text)
        prompt = build_qa_prompt(question, accepted_chunks + [candidate_chunk])
        if _prompt_token_count(tokenizer, prompt) <= max_input_tokens:
            # A title alone must not turn into an evidence hit.
            if candidate_text and text_token_count(tokenizer, candidate_text):
                best = candidate_chunk
            low = mid + 1
        else:
            high = mid - 1

    return best


def build_qa_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(_format_chunk(idx + 1, chunk) for idx, chunk in enumerate(chunks))
    return f"""Answer the question using only the provided context when possible.

Question:
{question}

Context:
{context}

Answer:"""


def build_budgeted_qa_prompt(
    question: str,
    chunks: list[Chunk],
    tokenizer: TokenizerLike,
    max_input_tokens: int,
) -> PromptBuildResult:
    if max_input_tokens <= 0:
        raise ValueError("max_input_tokens must be positive")

    resolved_question = question
    if _prompt_token_count(tokenizer, build_qa_prompt(question, [])) > max_input_tokens:
        resolved_question = _truncate_question_to_fit(question, tokenizer, max_input_tokens)

    accepted_chunks: list[Chunk] = []
    truncated_chunk_ids: list[str] = []
    dropped_chunk_ids: list[str] = []

    for idx, chunk in enumerate(chunks):
        if not chunk.text.strip() or not text_token_count(tokenizer, chunk.text):
            dropped_chunk_ids.append(chunk.chunk_id)
            continue
        prompt = build_qa_prompt(resolved_question, accepted_chunks + [chunk])
        if _prompt_token_count(tokenizer, prompt) <= max_input_tokens:
            accepted_chunks.append(chunk)
            continue

        truncated_chunk = _truncate_chunk_to_fit(
            question=resolved_question,
            accepted_chunks=accepted_chunks,
            chunk=chunk,
            tokenizer=tokenizer,
            max_input_tokens=max_input_tokens,
        )
        if truncated_chunk is not None:
            accepted_chunks.append(truncated_chunk)
            truncated_chunk_ids.append(chunk.chunk_id)
        else:
            dropped_chunk_ids.append(chunk.chunk_id)

        dropped_chunk_ids.extend(rest.chunk_id for rest in chunks[idx + 1 :])
        break

    final_prompt = build_qa_prompt(resolved_question, accepted_chunks)
    final_token_count = _prompt_token_count(tokenizer, final_prompt)
    if final_token_count > max_input_tokens:
        raise ValueError("Prompt budget enforcement failed to keep prompt within max_input_tokens")

    if len(accepted_chunks) == len(chunks):
        dropped_chunk_ids = []

    return PromptBuildResult(
        prompt=final_prompt,
        prompt_question=resolved_question,
        used_chunks=accepted_chunks,
        dropped_chunk_ids=dropped_chunk_ids,
        truncated_chunk_ids=truncated_chunk_ids,
        prompt_token_count=final_token_count,
        chunk_token_counts={
            chunk.chunk_id: text_token_count(tokenizer, chunk.text) for chunk in accepted_chunks
        },
    )
