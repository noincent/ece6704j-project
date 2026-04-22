# Results Summary

This document summarizes the current 20-query HotpotQA experiments. The results should be read as a
policy-analysis snapshot, not as a final model-quality claim.

## Experimental Setup

- Dataset: HotpotQA validation subset
- Transfer unit: paragraph chunk
- Retriever: `sentence-transformers/all-MiniLM-L6-v2` with FAISS
- Main generator diagnostic: `google/t5gemma-2b-2b-ul2-it`
- Main policies:
  - `full_transfer`
  - `fixed_budget`
  - `adaptive_score_per_byte`
  - `oracle_evidence_aware`

The most relevant runs are:

- `batch20_offline_t5gemma`: `moderate`, `top_k=10`
- `batch20_offline_t5gemma_very_strict`: `very_strict`, `top_k=10`
- `batch20_offline_t5gemma_very_strict_topk20`: `very_strict`, `top_k=20`

The `strict` run currently has partial output only and should not be treated as a complete
20-query result.

## Main Takeaways

### 1. Moderate is too loose

Under the `moderate` profile, the policies select nearly the same context. Average selected-set
Jaccard overlap is roughly `0.96-0.99`, and evidence recall is `0.90` for every policy. This means
the transfer constraint is not strong enough to expose meaningful policy behavior on paragraph-level
HotpotQA chunks.

In this setting, policy differences are mostly washed out. It is not a strong regime for evaluating
context-transfer decisions.

### 2. Very strict exposes policy differences

Under `very_strict`, adaptive and oracle policies become genuinely constrained. They transfer about
`500` bytes on average and select about two chunks, while `full_transfer` still sends all retrieved
chunks and `fixed_budget` remains near its fixed byte cap.

This makes selected-set overlap drop sharply:

- `moderate top_k=10`: around `0.96-0.99`
- `very_strict top_k=10`: around `0.40-0.46`
- `very_strict top_k=20`: around `0.28-0.32`

This is the clearest evidence that the weak policy differences under `moderate` were caused by the
regime being too loose, not by the project idea being uninformative.

### 3. Oracle shows transfer-selection headroom

Under `very_strict top_k=10`:

- `adaptive_score_per_byte` selected/final evidence recall: about `0.50`
- `oracle_evidence_aware` selected/final evidence recall: about `0.625`

Under `very_strict top_k=20`:

- `adaptive_score_per_byte` selected/final evidence recall: about `0.45`
- `oracle_evidence_aware` selected/final evidence recall: about `0.65`

The oracle policy also has lower distractor ratio and higher gold evidence token share. This
indicates that retrieval score per byte is not always a reliable proxy for preserving gold evidence
under tight transfer budgets.

### 4. Retrieval depth is a separate bottleneck

Increasing the candidate pool from `top_k=10` to `top_k=20` improves candidate-pool evidence recall
from about `0.90` to `0.95`.

This shows that some missing evidence is a retrieval-depth issue. However, under `very_strict`, the
adaptive and oracle policies still cannot transfer all useful evidence. That separates two effects:

- retrieval top-k controls what evidence is available to transfer
- the transfer policy controls what evidence survives the byte budget

### 5. QA metrics are useful but noisy

T5Gemma largely removes the prompt-length bottleneck seen with FLAN-T5, but EM/F1 remain sensitive
to answer formatting and generator behavior. In the current experiments, QA scores are useful as
supporting evidence, but the main policy signal is cleaner in:

- selected-set evidence recall
- final-prompt evidence recall
- transferred bytes
- selected-set Jaccard overlap
- distractor ratio
- gold evidence token share

## Compact Comparison

```text
Run / Policy                 bytes   Jacc   cand   selected  final   F1     prompt  selected  final  distract  gold_share

moderate top10
full_transfer                6079    .987   .900   .900      .900   .078   1414    10.0      9.8    .813      .122
fixed_budget                 4984    .960   .900   .900      .900   .076   1315     9.6      9.6    .812      .130
adaptive                      6079    .987   .900   .900      .900   .086   1414    10.0     10.0    .819      .122
oracle                        6079    .987   .900   .900      .900   .084   1414    10.0      9.8    .813      .122

very_strict top10
full_transfer                6079    .455   .900   .900      .900   .078   1414    10.0      9.8    .813      .122
fixed_budget                 4984    .460   .900   .900      .900   .076   1315     9.6      9.6    .812      .130
adaptive                       482    .407   .900   .500      .500   .085    181     2.1      2.1    .479      .513
oracle                         511    .404   .900   .625      .625   .100    186     2.0      2.0    .358      .659

very_strict top20
full_transfer               12056    .282   .950   .950      .950   .086   2048    20.0     15.2    .866      .086
fixed_budget                 5887    .318   .950   .925      .925   .090   1564    11.9     11.9    .840      .110
adaptive                       542    .296   .950   .450      .450   .092    204     2.7      2.7    .633      .388
oracle                         563    .289   .950   .650      .650   .115    203     2.4      2.4    .442      .619
```

## Current Conclusion

The current dataset and chunking are sufficient to study transfer-policy effects, but only when the
network regime is strict enough. `moderate` is too loose for paragraph-level HotpotQA chunks.
`very_strict`, especially with `top_k=20`, is the most informative setting because it reveals:

- meaningful policy divergence
- an oracle gap over adaptive score-per-byte selection
- a retrieval-depth ceiling that can be separated from transfer-selection loss

The next experiment should focus on improving answer formatting and answer extraction for T5Gemma,
but the policy-layer evidence is already visible in the strict transfer metrics.
