from distributed_rag.prompts import build_budgeted_qa_prompt
from distributed_rag.schemas import Chunk


class FakeTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[str]]:
        tokens = text.split()
        if add_special_tokens:
            tokens = tokens + ["<eos>"]
        return {"input_ids": tokens}

    def decode(
        self,
        token_ids: list[str],
        *,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        tokens = token_ids
        if skip_special_tokens:
            tokens = [token for token in tokens if not token.startswith("<")]
        return " ".join(tokens)


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        title=f"title-{chunk_id}",
        text=text,
        byte_size=len(text.encode("utf-8")),
        token_count=len(text.split()),
    )


def test_budgeted_prompt_keeps_all_chunks_when_budget_allows():
    tokenizer = FakeTokenizer()
    chunks = [
        make_chunk("a", "one two three"),
        make_chunk("b", "four five six"),
    ]

    result = build_budgeted_qa_prompt(
        question="what is happening",
        chunks=chunks,
        tokenizer=tokenizer,
        max_input_tokens=100,
    )

    assert result.prompt_token_count <= 100
    assert [chunk.chunk_id for chunk in result.used_chunks] == ["a", "b"]
    assert result.dropped_chunk_ids == []
    assert result.truncated_chunk_ids == []


def test_budgeted_prompt_truncates_and_drops_when_budget_is_tight():
    tokenizer = FakeTokenizer()
    chunks = [
        make_chunk("a", "one two three four five six"),
        make_chunk("b", "seven eight nine ten eleven twelve"),
        make_chunk("c", "thirteen fourteen fifteen"),
    ]

    result = build_budgeted_qa_prompt(
        question="what is happening",
        chunks=chunks,
        tokenizer=tokenizer,
        max_input_tokens=30,
    )

    assert result.prompt_token_count <= 30
    assert [chunk.chunk_id for chunk in result.used_chunks] == ["a", "b"]
    assert result.truncated_chunk_ids == ["b"]
    assert result.dropped_chunk_ids == ["c"]
    assert result.used_chunks[-1].metadata["truncated_for_prompt"] is True


def test_heading_alone_is_not_evidence():
    from distributed_rag.prompts import build_qa_prompt

    tokenizer = FakeTokenizer()
    heading_only = build_qa_prompt("q", [make_chunk("gold", "")])
    budget = len(tokenizer(heading_only)["input_ids"])
    result = build_budgeted_qa_prompt("q", [make_chunk("gold", "answer here")], tokenizer, budget)
    assert result.used_chunks == []
    assert result.chunk_token_counts == {}
    assert result.truncated_chunk_ids == []
    assert result.dropped_chunk_ids == ["gold"]
    assert "title-gold" not in result.prompt

    # A single available body token changes the result.
    kept = build_budgeted_qa_prompt("q", [make_chunk("gold", "answer here")], tokenizer, budget + 1)
    assert kept.chunk_token_counts == {"gold": 1}
    assert kept.truncated_chunk_ids == ["gold"]


def test_empty_paragraph_does_not_hide_later_evidence():
    result = build_budgeted_qa_prompt(
        "q", [make_chunk("empty", "  "), make_chunk("gold", "answer")], FakeTokenizer(), 100
    )
    assert result.dropped_chunk_ids == ["empty"]
    assert result.chunk_token_counts == {"gold": 1}
