# Findings, evidence, and limits

Every claim in the manuscript, the table or file that supports it, and the
strongest objection to it. If a claim is not listed here, it is not a result.

Status: results frozen for the 36,072-row sweep. Generation, needle, RoPE-merge
and dispersion runs are pending; claims that depend on them are marked **pending**
and are not in the draft.

---

## C1. Fertility is a property of the tokenizer, not the language

**Claim.** $R_\ell$ depends on the tokenizer–language pair. Amharic is the most
expensive language for Llama ($7.48\times$ English) and the cheapest for Qwen
($4.04\times$). The two rankings are uncorrelated: Spearman $\rho = -0.10$,
$p = 0.87$.

**Evidence.** `results/tables/expansion.csv`; Figure 1a.

**Why it matters.** It invalidates any design that selects "high-fertility
languages" under one tokenizer and generalizes to another. It also means a study
of "multilingual compression" with one tokenizer is a study of that tokenizer.

**Objection.** Two tokenizers is a probe, not a survey. Correct. The claim is
that fertility is tokenizer-dependent, not that the space of tokenizers has been
measured. Six tokenizers were measured for fertility alone
(`results/tables/fertility_tokenizers.csv`); only two were swept for damage.

**Secondary check.** Document-level fertility reproduces Petrov et al. (2023)
closely: cl100k Amharic premium 7.38 here against 7.68 reported there, on the same
FLORES-200 corpus. The small gap is consistent with sentence- versus
document-level averaging.

---

## C2. Fertility does not rank damage

**Claim.** Within a model, the correlation between fertility and equal-memory
damage is $+0.70$ for Llama and $-0.70$ for Qwen. The sign reverses.

**Evidence.** `results/tables/regression.csv`, `results/tables/equal_memory.csv`.

**Why it matters.** A quantity that predicts cost does not predict loss. The
intuition that "more tokens means more damage" is unsupported in either
direction.

**Objection (serious).** $n=5$ languages. With five points, the smallest
attainable two-sided Spearman $p$ is $0.0167$ (at $|\rho|=1$); only
$|\rho|\ge0.9$ reaches $p<0.05$. The $+0.70/-0.70$ pair can never be
significant. **The defensible argument is the sign reversal, which is
qualitative and does not depend on a $p$-value, not the correlation itself.**
Do not present the correlation as a significance result.

**Objection (also serious).** The dose–response regression
$\text{damage} = a + b\log R_\ell$ has three residual degrees of freedom. "No
significant slope" ($p\ge0.10$ in all 24 regressions) is evidence of low power,
not evidence of no effect. The claim that survives is the unstable sign, not the
null result.

---

## C3. Fragility is stable even though fertility is not

**Claim.** Per-language damage ranks correlate $+0.90$ between the two tokenizers
($p=0.037$). Nepali and Amharic are fragile under both; Bengali, Hindi and Tamil
are not.

**Evidence.** `results/tables/equal_memory.csv`; `paper/main.tex` §5.2.

**Why it matters.** This is the constructive result. Something real is being
measured, and it is a property of the language–model pair rather than of token
count. It is also the result that survives a change of tokenizer, which the
fertility ordering does not.

**Objection.** The stable ordering could reflect the relative compression each
language undergoes under equal memory rather than an intrinsic property. The
paper checks this: Llama keeps 40% of Hindi/Nepali but 13.5% of Amharic, while
Qwen keeps 17% of Tamil but 25% of Amharic, and the damage ordering survives.
That is evidence against, not proof.

---

## C4. Selection is first-order; aggregation is second-order

**Claim.** Holding importance scores fixed and changing only the aggregation step
(evict versus merge), damage increases by a mean of $0.89$ points (Llama) and
$0.55$ points (Qwen), in 10/10 cells, Holm-corrected $p \le 0.023$. Varying the
selection rule with the merge operator fixed moves damage by a mean of $10.9$
points (Llama) and $8.2$ points (Qwen). Median ratio: $14.4\times$ and
$12.4\times$.

**Evidence.** `results/tables/paired_evict_vs_merge.csv`,
`results/tables/equal_memory.csv`, `paper/tables/tab_selection.tex`.
Per-cell operator gaps run $0.21$ (Llama Bengali) to $3.23$ (Llama Nepali).
Per-cell selection spreads run $3.54$ (Llama Tamil) to $33.08$ (Llama Nepali).

**Why it matters.** It tells an engineer where to spend effort. If you have one
decision, spend it on which entries you keep. Merging versus evicting is a
rounding error by comparison: Qwen Amharic loses 26.61% under attention-free
eviction and 5.32% under merge-with-SnapKV-selection, so a good selector with the
"wrong" operator beats a bad selector with the "right" one by $5\times$.

**Objection (the one to fix).** The comparison is a **range against a point**:
the numerator varies six selection rules; the denominator varies one operator
pair. So the claim is currently "this operator is second-order." The honest
version computes the spread across the six evictors and the spread across the six
mergers, and compares distributions. The data for this exists in the raw sweep and
the analysis needs no GPU. See `ROADMAP.md` task R0.

---

## C5. The protocol changes the headline by an order of magnitude

**Claim.** For the same policy and documents, the worst equal-memory cell exceeds
the worst fixed-budget cell by $10.8\times$ (Llama) and $10.6\times$ (Qwen).

**Evidence.** `results/tables/fixed_budget.csv`, `paper/tables/tab_protocol.tex`,
Figure 2.

**Why it matters.** It quantifies how much the choice of control determines the
reported severity.

**Objection.** The ratio compares a maximum over languages under one protocol to
a maximum over languages under another. It is a max-of-max statistic and is
fragile to a single cell. The non-tautological part is the mechanism: the fixed
budget reports near-zero damage because it never compresses the short-context
languages. State the mechanism, not only the multiplier.

**Objection.** Part of the gap is definitional: a protocol that compresses less
will show less damage. That is the point. The finding is that *which languages
get compressed* is a function of the tokenizer, not of the workload.

---

## What equal memory does and does not hold

Equal memory sets $C = P_{en}$, so every language keeps the same **number of
entries**. It does not keep the same **fraction of content**.

| | English | Amharic |
|---|---|---|
| tokens in context | 196 | 1460 |
| entries kept | 196 | 196 |
| fraction of document covered | 100% | 13.4% |

This is the deployment condition: a fixed device gives an Amharic request the
same memory as an English one. It is **not** a content-fairness claim, and it
should never be described as "holding content constant," even though that
reading is tempting. Equal retention (a
fixed ratio) is the content-coverage control. Both controls are legitimate and
answer different questions.

A concurrent submission corrects the protocol along the retention axis and
reports that matching retained content removes the mean language gap. That result
is compatible with this one: it fixes the language axis and leaves the method
axis open, which is what C4 measures.

---

## Positioning

**Not ours, cited:**

- Petrov, La Malfa, Torr, Bibi. *Language Model Tokenizers Introduce Unfairness
  Between Languages.* NeurIPS 2023. Same corpus (FLORES-200), up to $15\times$
  token premium, cost and context-length consequences.
- Ahia, Kumar, Gonen, Kasai, Mortensen, Smith, Tsvetkov. *Do All Languages Cost
  the Same?* EMNLP 2023. Up to $5\times$ tokens, up to $4\times$ API cost,
  context exhaustion on long-form tasks.
- Anonymous. *Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize
  High-Fertility Languages.* ACL ARR 2026 October, Submission 9596, under review.
  The cache-level diagnosis, with SnapKV and TOVA.

**Ours:**

- The two-sided protocol argument (fixed ratio over-allocates, fixed budget
  under-tests) and the impossibility proposition.
- The twelve-policy, six-language, two-tokenizer sweep at equal memory.
- The operator isolation control and the selection-versus-aggregation
  decomposition.
- The fertility–damage decoupling and the stable fragility ordering.

**Not claimed:** priority on the diagnosis; independent discovery; that the
protocol correction is novel on its own.

---

## What is not established

- **Mechanism.** Why selection matters is a hypothesis (attention dispersion),
  not a result, until run R4 completes.
- **Task performance.** All results are likelihood-based. Generation and needle
  runs are pending. A 10-point perplexity gap may or may not change an answer.
- **Scale.** 1B and 3B only. Fertility ratios transfer across scale; absolute
  damage at 87% removal may not.
- **Merge correctness under position.** Merged keys average post-RoPE vectors,
  which no position would produce. The RoPE-aware ablation (R3) tests whether the
  merge penalty is an artefact of this.
