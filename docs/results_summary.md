# Results Summary

> **Historical study at `e7664ad`.** Selection used the full bandwidth allowance for text.
> Transfer time also charged fixed overhead. The [current default](../README.md) reserves
> that overhead before selection and excludes empty chunk bodies from prompt evidence.
> See [experiment commands](experiment_commands.md) for the original selection settings.

This document summarizes the original 20-query HotpotQA policy-analysis experiments. The main
results use policy-only evaluation: retrieval, transfer selection, prompt budgeting, evidence
metrics, and prompt-quality metrics are computed without running full generator decoding. Existing
T5Gemma generation runs remain useful for QA inspection, but EM/F1 are not the headline signal here.

This is the compact factual summary. For report prose and captions, see
`docs/report_results_section.md`; for QA normalization and latency/cost analysis, see
`docs/qa_evaluation_summary.md`.

## Experimental Setup

- Dataset: HotpotQA validation subset
- Transfer unit: paragraph chunk
- Retriever: `sentence-transformers/all-MiniLM-L6-v2` with FAISS
- Prompt tokenizer: `google/t5gemma-2b-2b-ul2-it`
- Prompt budget: 2048 input tokens
- Main policies:
  - `full_transfer`
  - `fixed_budget`
  - `adaptive_score_per_byte`
  - `oracle_evidence_aware`

Policy-only artifacts:

- `artifacts/policy_only/t5gemma_moderate_top10`
- `artifacts/policy_only/t5gemma_strict_top10`
- `artifacts/policy_only/t5gemma_very_strict_top10`
- `artifacts/policy_only/t5gemma_very_strict_top20`
- `artifacts/policy_only/topk_sweep_very_strict/topk5`
- `artifacts/policy_only/topk_sweep_very_strict/topk10`
- `artifacts/policy_only/topk_sweep_very_strict/topk20`
- `artifacts/policy_only/topk_sweep_very_strict/topk30`

Combined tables:

- `artifacts/policy_only/summary_budget_progression/run_set_summary.md`
- `artifacts/policy_only/summary_topk_sweep_very_strict/run_set_summary.md`

## Main Takeaways

### 1. Loose (`moderate`) is too loose

Under the Loose (`moderate`) profile, the policies select nearly the same context. Average
selected-set Jaccard overlap is roughly `0.96-0.99`, and candidate, selected, and final-prompt
evidence recall are all `0.90`.

For paragraph-level HotpotQA chunks, this regime does not create a meaningful transfer bottleneck.
Policy differences are mostly washed out.

### 2. Constrained (`strict`) is intermediate

The completed Constrained (`strict`) `top_k=10` policy-only run provides the middle point:

- adaptive transfers about `2852` bytes instead of `6079`
- adaptive selected/final evidence recall drops to `0.85`
- oracle keeps selected/final evidence recall at `0.90`
- selected-set Jaccard drops to about `0.67-0.79`

This supports a gradual story: Loose (`moderate`) collapses policies, Constrained (`strict`) begins
to separate them, and Stress (`very_strict`) exposes the transfer-selection logic clearly.

### 3. Stress (`very_strict`) exposes policy behavior

Under Stress (`very_strict`) `top_k=10`, adaptive and oracle policies become strongly constrained.
They select about two chunks and transfer about `500` bytes, while the unconstrained baselines still
carry most or all of the retrieved context.

The oracle policy retains more evidence and produces cleaner prompts:

- adaptive selected/final evidence recall: `0.50`
- oracle selected/final evidence recall: `0.625`
- adaptive distractor ratio: `0.479`
- oracle distractor ratio: `0.358`
- adaptive gold evidence token share: `0.513`
- oracle gold evidence token share: `0.659`

This indicates that score-per-byte is not always a reliable proxy for evidence preservation under a
tight transfer budget.

### 4. Increasing top-k separates retrieval depth from transfer selection

Under Stress (`very_strict`), increasing retrieval depth improves candidate-pool evidence recall:

- `top_k=5`: `0.775`
- `top_k=10`: `0.900`
- `top_k=20`: `0.950`
- `top_k=30`: `0.950`

Candidate recall improves up to `top_k=20` and then plateaus on this 20-query subset. However, the
constrained adaptive policy still only preserves `0.45` selected/final evidence recall at `top_k=20`
and `top_k=30`, while oracle preserves `0.65`. This separates two bottlenecks:

- retrieval depth controls which evidence is available
- transfer selection controls which available evidence survives the byte budget

### 5. QA remains a secondary signal

The policy-only results intentionally leave EM/F1 blank because no answers are generated. Existing
full T5Gemma runs suggest QA scoring is sensitive to answer formatting and evaluation granularity.
The post-hoc QA/cost analysis in `docs/qa_evaluation_summary.md` keeps raw and normalized metrics
side by side and confirms that T5Gemma is especially affected by verbose answer formatting.

For the current project story, the cleaner signals are:

- selected-set Jaccard overlap
- candidate / selected / final-prompt evidence recall
- transferred bytes
- distractor ratio
- gold evidence token share
- selected/final prompt chunk counts

## Budget Progression Table

```text
Run / Policy                 bytes   Jacc   cand   selected  final  prompt  selected  final  distract  gold_share

Loose (moderate) top10
full_transfer                6079    .987   .900   .900      .900   1414    10.0      9.8    .813      .122
fixed_budget                 4984    .960   .900   .900      .900   1315     9.6      9.6    .812      .130
adaptive                     6079    .987   .900   .900      .900   1414    10.0     10.0    .819      .122
oracle                       6079    .987   .900   .900      .900   1414    10.0      9.8    .813      .122

Constrained (strict) top10
full_transfer                6079    .778   .900   .900      .900   1414    10.0      9.8    .813      .122
fixed_budget                 4984    .789   .900   .900      .900   1315     9.6      9.6    .812      .130
adaptive                     2852    .706   .900   .850      .850    795     7.2      7.2    .758      .202
oracle                       2995    .668   .900   .900      .900    819     6.6      6.6    .713      .213

Stress (very_strict) top10
full_transfer                6079    .455   .900   .900      .900   1414    10.0      9.8    .813      .122
fixed_budget                 4984    .460   .900   .900      .900   1315     9.6      9.6    .812      .130
adaptive                      482    .407   .900   .500      .500    181     2.1      2.1    .479      .513
oracle                        511    .404   .900   .625      .625    186     2.0      2.0    .358      .659

Stress (very_strict) top20
full_transfer               12056    .282   .950   .950      .950   2048    20.0     15.2    .866      .086
fixed_budget                 5887    .318   .950   .925      .925   1564    11.9     11.9    .840      .110
adaptive                      542    .296   .950   .450      .450    204     2.7      2.7    .633      .388
oracle                        563    .289   .950   .650      .650    203     2.4      2.4    .442      .619
```

## Retrieval-Depth Sweep Under Stress (`very_strict`)

```text
Run / Policy                 bytes   Jacc   cand   selected  final  prompt  selected  final  distract  gold_share

top_k 5
full_transfer                2845    .550   .775   .775      .775    736     5.0      5.0    .690      .219
adaptive                      428    .544   .775   .550      .550    161     1.7      1.7    .267      .733
oracle                        436    .544   .775   .575      .575    163     1.7      1.7    .242      .756

top_k 10
full_transfer                6079    .455   .900   .900      .900   1414    10.0      9.8    .813      .122
adaptive                      482    .407   .900   .500      .500    181     2.1      2.1    .479      .513
oracle                        511    .404   .900   .625      .625    186     2.0      2.0    .358      .659

top_k 20
full_transfer               12056    .282   .950   .950      .950   2048    20.0     15.2    .866      .086
adaptive                      542    .296   .950   .450      .450    204     2.7      2.7    .633      .388
oracle                        563    .289   .950   .650      .650    203     2.4      2.4    .442      .619

top_k 30
full_transfer               17170    .195   .950   .950      .950   2048    30.0     15.2    .866      .086
adaptive                      546    .264   .950   .450      .450    212     3.0      3.0    .671      .380
oracle                        566    .259   .950   .650      .650    204     2.4      2.4    .458      .612
```

## Current Conclusion

The current dataset and chunking are sufficient to study transfer-policy effects, but only when the
network regime is strict enough. Stress (`very_strict`) is not an artificial result in a bad sense;
it is a stress regime that makes the underlying transfer logic visible for paragraph-level HotpotQA.

The strongest current project claim is:

> On paragraph-level HotpotQA, Loose (`moderate`) budgets are too loose to expose meaningful policy
> differences, Constrained (`strict`) budgets show intermediate separation, and Stress
> (`very_strict`) budgets reveal the transfer-policy behavior that would matter more naturally in
> messier, longer-context RAG settings.

The QA evaluation layer now includes conservative short-answer extraction and raw-vs-normalized
cost summaries. Further QA work should focus on human spot-checking, answer-only prompting, or a
larger evaluation subset. The policy-layer evidence is already strong enough for the systems
analysis.
