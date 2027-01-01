# Report Results Section

> **Historical study at `e7664ad`.** Selection used the full bandwidth allowance for text.
> Transfer time also charged fixed overhead. The [current default](../README.md) reserves
> that overhead before selection and excludes empty chunk bodies from prompt evidence.
> See [experiment commands](experiment_commands.md) for the original selection settings.

This document is the report-style narrative version of the results. For compact factual tables, see
`docs/results_summary.md`; for QA normalization and latency/cost diagnostics, see
`docs/qa_evaluation_summary.md`.

## Methodology

We evaluate distributed retrieval-augmented generation as a context-transfer problem. For each
HotpotQA question, the retriever returns a top-k pool of paragraph chunks. A transfer policy chooses
which chunks to send to the generator under a simulated network budget. The final prompt is then
constructed with a fixed T5Gemma tokenizer budget.

The main results use policy-only evaluation. This means we run retrieval, policy selection, prompt
budgeting, and all evidence/prompt metrics, but skip generator decoding. This isolates the systems
question from answer-formatting noise and makes large sweeps fast enough to run repeatedly.

The compared policies are:

- `full_transfer`: unconstrained reference that sends all retrieved chunks.
- `fixed_budget`: sends chunks in retrieval order up to a fixed byte budget.
- `adaptive_score_per_byte`: selects chunks by retrieval score per byte under the network-derived
  byte budget.
- `oracle_evidence_aware`: offline upper bound that prioritizes annotated gold evidence under the
  same network-derived byte budget.

## Metrics

Evidence preservation is measured at three stages:

- `candidate_pool_evidence_recall`: gold evidence recall in retriever top-k before policy selection.
- `selected_set_evidence_recall`: gold evidence recall after policy selection.
- `final_prompt_evidence_recall`: gold evidence recall after prompt budgeting.

We also measure transferred bytes, selected-set Jaccard overlap across policies, selected/final
prompt chunk counts, distractor ratio, and gold evidence token share. EM/F1 are reported only for
full-generation runs and are treated as secondary because answer formatting is not yet fully aligned
with T5Gemma outputs.

## Budget Progression Results

The budget progression is:

```text
Loose (moderate) top_k=10
-> Constrained (strict) top_k=10
-> Stress (very_strict) top_k=10
-> Stress (very_strict) top_k=20
```

Under Loose (`moderate`), all policies behave similarly. Candidate, selected, and final-prompt
evidence recall remain at `0.90`, and selected-set Jaccard is approximately `0.96-0.99`. This
indicates that the transfer budget is too loose for paragraph-level HotpotQA chunks.

Under Constrained (`strict`), policies begin to separate. The adaptive policy transfers about
`2852` bytes, down from `6079` for full transfer, and its selected/final evidence recall drops to
`0.85`. The oracle policy transfers a similar number of bytes but preserves `0.90` evidence recall,
showing that evidence-aware selection has measurable headroom over score-per-byte selection.

Under Stress (`very_strict`), the transfer bottleneck becomes clear. Adaptive and oracle transfer
about `500` bytes and select only about two chunks. Adaptive selected/final evidence recall falls to
`0.50`, while oracle reaches `0.625`. Oracle also produces cleaner prompts, with lower distractor
ratio and higher gold evidence token share.

With Stress (`very_strict`) and `top_k=20`, candidate-pool recall rises to `0.95`, but adaptive
still preserves only `0.45` selected/final recall, while oracle reaches `0.65`. This shows that a
larger candidate pool improves available evidence, but tight transfer selection remains a downstream
bottleneck.

Suggested figures:

- `artifacts/policy_only/figures/jaccard_by_regime.svg`
- `artifacts/policy_only/figures/evidence_recall_by_regime.svg`
- `artifacts/policy_only/figures/bytes_vs_evidence_tradeoff.svg`

## Retrieval-Depth Sweep Results

Under the Stress (`very_strict`) profile, increasing top-k improves candidate-pool evidence recall:

```text
top_k=5:  0.775
top_k=10: 0.900
top_k=20: 0.950
top_k=30: 0.950
```

The gain plateaus after `top_k=20` on this 20-query subset. However, constrained transfer policies
still lose evidence after retrieval. At `top_k=20` and `top_k=30`, adaptive selected/final recall is
`0.45`, while oracle selected/final recall is `0.65`. This separates retrieval depth from transfer
selection: top-k controls which evidence is available, but the policy determines which evidence
survives the network budget.

Suggested figures:

- `artifacts/policy_only/figures/topk_candidate_recall.svg`
- `artifacts/policy_only/figures/very_strict_selected_recall_by_policy.svg`

## Discussion

The central result is not that one deployable policy is always best. The stronger conclusion is that
the transfer-policy problem only becomes visible when the transfer regime is sufficiently
constrained for the dataset and chunking choice.

For paragraph-level HotpotQA, Loose (`moderate`) budgets are too permissive: policies overlap
heavily and preserve similar evidence. Constrained (`strict`) gives an intermediate point, while
Stress (`very_strict`) reveals policy behavior more clearly. In that regime, oracle evidence-aware
selection retains more evidence and reduces distractor content relative to score-per-byte selection.

This is best interpreted as a stress-test result. Stress (`very_strict`) is not meant to claim that
all real systems operate at this exact budget. Instead, it exposes the transfer logic that would
become important in messier, longer-context, or more bandwidth-constrained distributed RAG
deployments.

## Limitations

- The current experiments use a 20-query subset, so final claims should be validated on a larger
  sample.
- Paragraph chunks in HotpotQA are relatively compact. Different chunking strategies may shift which
  network profile is most informative.
- `oracle_evidence_aware` uses gold labels and is only an offline upper bound.
- `full_transfer` is an unconstrained reference and does not obey the network budget.
- QA metrics are secondary because T5Gemma often produces verbose answers. Conservative answer
  extraction improves normalized QA scores, but this should not be treated as human semantic
  evaluation.

## Figure Captions

- **Policy overlap by regime.** Selected-set Jaccard decreases as transfer constraints tighten,
  showing that Stress (`very_strict`) exposes policy divergence that is hidden under Loose
  (`moderate`).
- **Evidence recall by regime.** Adaptive and oracle policies separate under strict budgets, with
  oracle preserving more gold evidence under similar transfer cost.
- **Retrieval depth and candidate recall.** Increasing top-k improves candidate-pool recall up to
  `top_k=20`, after which this subset plateaus.
- **Stress-regime selected recall by policy.** Under tight budgets, candidate evidence availability
  does not guarantee transferred evidence preservation.
- **Bytes versus evidence preservation.** The constrained policies transfer far fewer bytes, and the
  oracle upper bound shows evidence-retention headroom over score-per-byte selection.
