# Which retrieved passages fit on a slow link?

When a retriever and a language model run on separate machines, the link between
them can limit how much evidence reaches the model. Give this command-line tool
your ranked passages and a simulated link. It shows what fits, how long it takes
to send and which supporting passages each policy drops.

**Same 64-byte text budget, opposite outcomes.** Each example needs two passages
to answer the question. The table shows how many of those two each policy keeps.

| Synthetic question | Retrieval order | Score per byte |
| --- | --- | --- |
| [Where was the bridge designer born?](examples/bridge.json) | 2 of 2 | 1 of 2 |
| [When and where does the ferry leave?](examples/ferry.json) | 0 of 2 | 2 of 2 |

The tool uses the [transfer policies](src/distributed_rag/policies/) from our
[distributed RAG study](docs/results_summary.md), a team project for ECE6704J,
Advanced Computer Networks.

## Try the 64-byte decision

Run from the checkout root with Python 3.11. After installing the dependencies, the CLI
and tests run offline without API keys, model weights, datasets or a GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-offline.txt
export PYTHONPATH=src
python -m distributed_rag.compare examples/bridge.json
```

```text
Where was the designer of the Delta bridge born?
Simulated link  0.008 Mb/s for 80 ms  |  80 B capacity  |  16 B overhead  |  64 B text
Supporting IDs  ["A", "B"]  |  Missing from retrieval  []

Policies           Selected IDs     Text B  Total B   Time ms  Recall  Lost support
Retrieval order    ["A", "B"]           64       80        80    1.00  []
Score per byte     ["C", "A"]           47       63        63    0.50  ["B"]

References         Selected IDs     Text B  Total B   Time ms  Recall  Lost support
Unconstrained      ["A", "B", "C"]      80       96        96    1.00  []
Label-aware oracle ["A", "B"]           64       80        80    1.00  []
```

In the synthetic [bridge example](examples/bridge.json), A identifies the designer and B
gives her birthplace. They fit exactly. Greedy takes the 16-byte distractor C first, then
A, leaving only 17 bytes for B's 33. At 96 ms both policies can send all three.

The synthetic [ferry example](examples/ferry.json) reverses the result. Retrieval order
spends 55 bytes on the café and seating. Greedy fits the departure time and pier in
52 bytes, raising support recall from 0 to 1 on that input.

```bash
python -m distributed_rag.demo --milliseconds 96
python -m distributed_rag.compare examples/ferry.json
python -m pytest -q
```

## Compare your own ranked passages

Save one UTF-8 JSON object as `passages.json` or pass `-` to read it from stdin.
Use each field name once per object. Duplicate fields fail validation, including
repeated scores or support lists.

```json
{
  "passages": [
    {"id": "p1", "text": "The station café opens at nine.", "score": 0.93},
    {"id": "p2", "text": "Board at gate 7.", "score": 0.81}
  ],
  "supporting_ids": ["p2"]
}
```

```bash
python -m distributed_rag.compare passages.json --bandwidth-mbps 0.008 --milliseconds 40 --overhead-bytes 16
python -m distributed_rag.compare - --profile very_strict --json < passages.json
```

- Array order is retrieval rank. Supply unique nonblank string IDs, nonblank text and
  finite numeric scores. An optional `question` is for display. The CLI counts the
  original UTF-8 body bytes, including whitespace.
- Retrieval order scans the array. Greedy scans by descending score per byte, breaking
  ties by input order. Both skip whole passages that exceed the remaining budget and
  keep looking. Neither receives support labels. For example, 0.3 points over
  three bytes ties 0.1 points over one byte. The earlier passage wins the tie.
- `supporting_ids` is an optional list of unique IDs. Recall is the fraction of **all**
  supporting IDs selected. `unretrieved_ids` were missing from the input pool.
  `lost_ids` were retrieved but dropped by that policy. Without labels, or with an empty
  list, the report shows dropped IDs and omits recall and the oracle.
- The unconstrained reference sends everything and can exceed the allowance. The
  offline oracle prioritizes the shortest labeled supports within the same text cap.
  Use `--json` for selected and dropped IDs, byte totals, modeled time and link settings.

If you installed the [full study package](docs/experiment_commands.md), you can
also run `rag-compare passages.json` from any directory. Run `rag-compare` without
a file to use the bundled bridge example.

## Check the budget boundary

Capacity in whole bytes is `floor(Mb/s × 125000 × seconds)`. One envelope is charged even
for an empty selection. The default mode rejects an envelope larger than capacity. Modeled time is
`(text bytes + overhead) / (Mb/s × 125000)` seconds. This simulates serialization only.
It excludes RTT, retransmissions, actual HTTP/JSON encoding and model inference.

```bash
python -m distributed_rag.compare examples/boundary.json --profile very_strict
python -m distributed_rag.compare examples/boundary.json --profile very_strict --historical
```

At 0.25 Mb/s for 20 ms, 625 bytes fit. Reserving 300 bytes leaves 325. Both policies
skip `road` (326 bytes) and send `bus` (325 bytes) in exactly 20 ms. Historical replay
caps text alone and retains the original floating-point ranking and budget calculations.
Both policies then pick `road` and take **20.032 ms**. Explicit link flags override
[profile values](configs/network_profiles.yaml). With no profile the defaults are
0.008 Mb/s, 80 ms and 16 bytes of overhead.

## Original 20-question study

The team's [HotpotQA results](docs/results_summary.md) at `e7664ad` used the historical
text-only rule and a separate 6,000-byte fixed baseline. Those tables predate the
overhead correction and the fix for empty prompt bodies. The examples above are synthetic
transfer decisions. They do not measure answer quality or update the study.

See the [study overview](docs/project_overview.md), [experiment commands](docs/experiment_commands.md)
and [QA diagnostics](docs/qa_evaluation_summary.md) for the original retrieval, prompt
and generation work. The repository contains summaries. Raw runs are excluded from Git.
