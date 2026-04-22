from distributed_rag.evaluation.qa_normalization import extract_answer, score_prediction


def test_yes_no_verbose_answer_extracts_to_yes():
    extracted, method = extract_answer("Answer: Yes, they were both American.", "yes")

    assert extracted == "yes"
    assert "yes_no" in method


def test_repeated_answer_marker_uses_first_answer_span():
    extracted, method = extract_answer("Answer: Paris. Answer: London.", "Paris")

    assert extracted == "Paris"
    assert method == "answer_marker"


def test_leading_phrase_is_stripped_conservatively():
    extracted, method = extract_answer("The answer is Chief of Protocol.", "Chief of Protocol")

    assert extracted == "Chief of Protocol"
    assert method == "leading_phrase"


def test_context_copy_is_not_oracle_gold_substring_extracted():
    details = score_prediction(
        "Context: [1] The Family Man was written by David Diamond and David Weissman.",
        "David Weissman",
    )

    assert details.normalized_predicted_answer != "David Weissman"
    assert details.qa_error_bucket == "copied_context_or_bad_generation"


def test_empty_prediction_scores_zero_for_non_empty_gold():
    details = score_prediction("", "yes")

    assert details.normalized_predicted_answer == ""
    assert details.raw_exact_match == 0.0
    assert details.raw_f1 == 0.0
    assert details.normalized_exact_match == 0.0
    assert details.normalized_f1 == 0.0
