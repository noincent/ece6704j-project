"""Exercise the same model-free entry point and example files used in the README."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "examples/bridge.json"


def run_cli(*args, stdin=None, check=True):
    return subprocess.run(
        [sys.executable, "-m", "distributed_rag.compare", *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"},
        input=stdin,
        text=True,
        capture_output=True,
        check=check,
    )


def compare(*args, stdin=None):
    return json.loads(run_cli(*args, "--json", stdin=stdin).stdout)


def test_greedy_loses_birthplace_and_only_full_reference_exceeds_budget():
    result = compare(BRIDGE)
    assert result["text_budget_bytes"] == 64
    order = result["policies"]["retrieval_order"]
    greedy = result["policies"]["score_per_byte"]
    assert order["selected_ids"] == ["A", "B"]
    assert (order["text_bytes"], order["total_bytes"], order["transfer_ms"]) == (64, 80, 80)
    assert order["recall"] == 1
    assert greedy["selected_ids"] == ["C", "A"]
    assert (greedy["text_bytes"], greedy["total_bytes"], greedy["transfer_ms"]) == (47, 63, 63)
    assert greedy["recall"] == 0.5
    assert greedy["lost_ids"] == ["B"]
    assert result["references"]["unconstrained"]["total_bytes"] == 96
    assert result["references"]["label_aware"]["selected_ids"] == ["A", "B"]

    relaxed = compare(BRIDGE, "--milliseconds", "96")
    assert relaxed["text_budget_bytes"] == 80
    for row in relaxed["policies"].values():
        assert row["text_bytes"] == 80
        assert row["lost_ids"] == []


def test_greedy_helps_on_ferry_example():
    result = compare("examples/ferry.json")
    assert result["policies"]["retrieval_order"]["recall"] == 0
    assert result["policies"]["score_per_byte"]["recall"] == 1


def test_boundary_example_skips_326_bytes_and_keeps_325():
    args = ("examples/boundary.json", "--profile", "very_strict")
    result = compare(*args)
    assert result["capacity_bytes"] == 625
    for row in result["policies"].values():
        assert row["selected_ids"] == ["bus"]
        assert row["dropped_ids"] == ["road"]
        assert (row["text_bytes"], row["total_bytes"], row["transfer_ms"]) == (325, 625, 20)
        assert "recall" not in row
    replay = compare(*args, "--historical")
    for row in replay["policies"].values():
        assert row["selected_ids"] == ["road"]
        assert (row["text_bytes"], row["total_bytes"]) == (326, 626)
        assert row["transfer_ms"] == pytest.approx(20.032)


def test_custom_link_with_only_room_for_envelope():
    report = compare(
        BRIDGE, "--bandwidth-mbps", "0.016", "--milliseconds", "5", "--overhead-bytes", "10"
    )
    assert report["text_budget_bytes"] == 0
    for row in report["policies"].values():
        assert row["selected_ids"] == []
        assert row["lost_ids"] == ["A", "B"]
        assert row["recall"] == 0
        assert (row["text_bytes"], row["total_bytes"], row["transfer_ms"]) == (0, 10, 5)


def test_labels_affect_evaluation_and_oracle_only():
    data = json.loads(BRIDGE.read_text(encoding="utf-8"))
    del data["supporting_ids"]
    unlabeled = compare("-", stdin=json.dumps(data))
    assert set(unlabeled["references"]) == {"unconstrained"}
    assert "unretrieved_ids" not in unlabeled
    for row in [*unlabeled["policies"].values(), *unlabeled["references"].values()]:
        assert "recall" not in row and "lost_ids" not in row
    assert unlabeled["policies"]["score_per_byte"]["dropped_ids"] == ["B"]
    data["supporting_ids"] = []
    assert "recall" not in run_cli("-", stdin=json.dumps(data)).stdout.lower()

    data["supporting_ids"] = ["C", "absent"]
    labeled = compare("-", stdin=json.dumps(data))
    assert labeled["unretrieved_ids"] == ["absent"]
    assert labeled["policies"]["retrieval_order"]["lost_ids"] == ["C"]
    assert labeled["policies"]["score_per_byte"]["recall"] == 0.5
    for policy, row in labeled["policies"].items():
        assert row["selected_ids"] == unlabeled["policies"][policy]["selected_ids"]


def test_very_strict_and_historical_replay_from_stdin():
    data = json.dumps({"passages": [{"id": "x", "text": "é" * 163, "score": 1}]})
    current = compare("-", "--profile", "very_strict", stdin=data)
    replay = compare("-", "--profile", "very_strict", "--historical", stdin=data)
    assert current["text_budget_bytes"] == 325
    assert replay["text_budget_bytes"] == 625
    for name, row in current["policies"].items():
        assert row["selected_ids"] == []
        assert row["total_bytes"] == 300
        assert replay["policies"][name]["transfer_ms"] == pytest.approx(20.032)


@pytest.mark.parametrize(
    ("args", "stdin"),
    [
        (["-"], "{"),
        (["-"], json.dumps({"passages": [{"id": "a", "text": "x", "score": 1}] * 2})),
        (["-"], '{"passages":[{"id":"a","text":"x","score":1e309}]}'),
        (["-"], '{"passages":[{"id":"a","text":" ","score":1}]}'),
        (["-"], '{"passages":[{"id":"a","text":"x","score":true}]}'),
        (["-"], '{"passages":[{"id":"a","text":"x","score":1,"is_gold_support":true}]}'),
        (["-"], '{"passages":[],"supporting_ids":["a","a"]}'),
        ([BRIDGE, "--milliseconds", "15"], None),
        ([BRIDGE, "--profile", "missing"], None),
    ],
)
def test_invalid_input_fails_cleanly(args, stdin):
    result = run_cli(*args, stdin=stdin, check=False)
    assert result.returncode != 0 and not result.stdout
    assert result.stderr and "Traceback" not in result.stderr


def test_equal_decimal_densities_keep_retrieval_order_except_in_historical_mode():
    # Both passages score exactly 0.1 per byte. Only one fits the 3-byte cap.
    data = json.dumps(
        {
            "passages": [
                {"id": "first", "text": "猫", "score": 0.3},
                {"id": "second", "text": "a", "score": 0.1},
            ],
            "supporting_ids": ["first"],
        }
    )
    link = ("-", "--milliseconds", "3", "--overhead-bytes", "0")
    current = compare(*link, stdin=data)["policies"]["score_per_byte"]
    assert current["selected_ids"] == ["first"]
    assert current["recall"] == 1
    replay = compare(*link, "--historical", stdin=data)["policies"]["score_per_byte"]
    assert replay["selected_ids"] == ["second"]


def test_decimal_rate_and_exact_fit_report_the_same_deadline():
    data = json.dumps({"passages": [{"id": "A", "text": "x" * 141, "score": 1}]})
    result = compare("-", "--bandwidth-mbps", "0.0157", stdin=data)
    assert result["capacity_bytes"] == 157
    for policy in result["policies"].values():
        assert policy["total_bytes"] == 157
        assert policy["transfer_ms"] == 80


@pytest.mark.parametrize(
    "data",
    [
        '{"passages": [], "supporting_ids": ["A"], "supporting_ids": []}',
        '{"passages": [{"id":"A", "text":"foo", "score":1, "score":0.1}]}',
    ],
)
def test_rejects_duplicate_json_fields(data):
    run = run_cli("-", "--json", stdin=data, check=False)
    assert run.returncode == 2
    assert not run.stdout
    assert "Duplicate JSON field" in run.stderr


@pytest.mark.parametrize(
    "flags",
    [
        ["--bandwidth-mbps", "1e-310", "--overhead-bytes", "0"],
        ["--bandwidth-mbps", "1e305", "--historical"],
    ],
)
def test_nonfinite_derived_values_fail_before_printing_json(flags):
    run = run_cli(BRIDGE, "--json", *flags, check=False)
    assert run.returncode == 2
    assert not run.stdout
    assert "Traceback" not in run.stderr


def test_long_ids_do_not_push_every_table_column_out_of_view():
    passages = [{"id": f"hotpot-{i:03d}", "text": "12345678", "score": 1} for i in range(20)]
    data = json.dumps({"passages": passages})
    output = run_cli("-", stdin=data).stdout
    assert max(map(len, output.splitlines())) <= 100
    assert all(p["id"] in output for p in passages)
    full = compare("-", stdin=data)["references"]["unconstrained"]
    assert full["selected_ids"] == [p["id"] for p in passages]


def test_readme_output_matches_the_runnable_bridge_example():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    expected = readme.split("```text\n", 1)[1].split("```", 1)[0]
    assert run_cli(BRIDGE).stdout == expected
