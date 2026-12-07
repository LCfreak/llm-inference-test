# Roadmap

What is finished, what is running, what each remaining run could change, and what
is deliberately out of scope.

---

## Done and frozen

| # | Item | Artifact |
|---|---|---|
| D1 | Six-language, two-model, twelve-policy sweep at equal memory | `results/raw/*.csv` (36,072 rows) |
| D2 | Three-protocol comparison on the same documents | `results/tables/fixed_budget.csv`, Figure 2 |
| D3 | Fertility measurement for seven tokenizers | `results/tables/fertility_tokenizers.csv` |
| D4 | Operator control (`evict_snapkv` vs `merge_snapkv`), Holm-corrected | `results/tables/paired_evict_vs_merge.csv` |
| D5 | Dose–response regression and the sign reversal | `results/tables/regression.csv` |
| D6 | Manuscript draft v0.9, 11 pages, compiles clean | `paper/main.tex` |
| D7 | Parity gate against Hugging Face logits, $2\times10^{-7}$ | `src/kv_compress.py --selftest` |

These are frozen. Re-running them is a reproduction check, not a new result.

---

## R0 — analysis fix, no GPU, highest value

**Problem.** The headline comparison is a range against a point: the selection
spread varies six rules, the operator gap varies one pair. That makes the claim
"this operator is second-order," not "the operator axis is second-order."

**Action.** Using the raw sweep, compute:

- the spread across the six **eviction** rules at equal memory, and
- the spread across the six **merge** rules at equal memory,

then compare the two distributions, per language and model. Report the
between-operator variance and the within-operator variance.

**Why it matters.** The claim becomes "variation across selectors is larger than
variation across operators," which is the actual thesis and is much harder to
refute. No new measurement is required.

**Success criterion.** A table and one sentence that replace the point-versus-range
comparison. If the distributions overlap, the thesis changes and you need to know
before writing the paper.

---

## R1 — free-running generation agreement

**Question.** Does compressed decoding stay on the uncompressed trajectory, or do
errors compound?

**Config.** Llama-3.2-1B, English/Nepali/Amharic, three policies
(`evict_snapkv`, `merge_snapkv`, `evict_window`), eight greedy steps, 20 documents.
Column: `gen_prefix_frac`.

**Why it matters.** Perplexity is abstract. Generation agreement is the result that
tells a practitioner whether the output is still usable.

**Success criterion.** A monotone ordering across languages or policies that is
consistent with the perplexity ordering. If generation collapses much faster than
perplexity, that is itself the headline, because it means likelihood metrics
systematically understate damage.

---

## R2 — long-range needle recall

**Question.** Does a specific fact planted early in the document survive
compression?

**Scope.** English and Nepali only. The Hindi, Bengali, Tamil and Amharic
templates are machine-written and unverified; running them would publish an
unchecked instrument.

**Config.** Two ratios, `evict_snapkv`, `evict_snapkv_word`, `evict_window`.

**Why it matters.** The word-aligned selector hypothesis: pooling attention across
subword boundaries and evicting whole words should help exactly where fragments
carry the fact.

**Success criterion.** A directional difference between token-level and
word-level selection at high compression. With $n = 20$ per cell this is
underpowered; report it as exploratory.

---

## R3 — RoPE-aware merge ablation

**Question.** Is the merge penalty caused by averaging post-RoPE keys, which no
position would have produced?

**Method.** Un-rotate each key to position 0, average within the group, re-rotate
to the group's mean position. Two correctness tests first: `ratio = 0` must match
the parity gate, and a group of size one must be a no-op.

**Why it matters.** If it closes the operator gap, the operator claim weakens and
the title changes. If it does not, the operator penalty is not positional and the
current claim gets stronger. Either outcome is publishable, which is why it is
worth the GPU time.

**Timebox.** Three hours of implementation. If it misses, drop it. The paper does
not depend on it.

---

## R4 — attention dispersion and the mechanism

**Question.** Why do Nepali and Amharic break under compression while Bengali,
Hindi and Tamil do not?

**Method.** Per-document attention entropy and dispersion statistics from the
prefill, regressed on document-level damage; $n = 360$. No GPU beyond the prefill
statistics already collected in the sweep.

**Why it matters.** Without it, the fertility–damage decoupling is a correlation
with no story. With it, there is a mechanism: fragile languages have diffuse
attention, so removing any entry removes part of many queries' evidence.

**Success criterion.** A dispersion measure that predicts damage out of sample and
is stable across the two tokenizers.

---

## Paper revision plan (v1.0)

After R0–R4, apply these edits to `paper/main.tex`:

1. **Reframe the thesis** around selection versus aggregation, not around the
   protocol being novel. The protocol is prior art in its fixed-budget half; cite
   it and move on.
2. **Fix the equal-memory wording.** It is a capacity control, not a content
   control. Remove "holds content constant."
3. **Add generation and needle** to Results, and mechanism (R4) to Discussion.
4. **Replace the point-versus-range comparison** with R0.
5. **Add the anonymous ARR submission** as the concurrent work, cited, not
   claimed.
6. **Title.** Use *Selection, Not Aggregation: Matched-Memory KV-Cache Compression
   Across Languages* only if R3 does not close the operator gap. If R3 wins, the
   operator penalty is positional and the title needs to change.

---

## Timeline

| Date | Milestone |
|---|---|
| week of 7 Dec 2026 | R0 analysis; R1 generation; R2 needle |
| week of 14 Dec 2026 | R3 merge ablation; R4 dispersion |
| 15 Jan 2027 | arXiv preprint v1 |
| May 2027 | ACL Rolling Review submission |

The arXiv date is the one that matters for applications, because it is the version
a reader can open.

---

## Out of scope, permanently

Not deferred. Out.

- A 7B or 8B scale point.
- Any additional language.
- LongBench, MMLU, or any new benchmark.
- Human evaluation of generated text.
- A vLLM kernel or CUDA implementation.
- Speculative decoding (paper 2).
- A learned per-language unit adapter (paper 3).
- Any claim of priority or independent discovery.

If a reviewer asks for one of these, the answer is "future work," not "we will add
it before resubmission." Each item has cost a month in the past; none has produced
a result that survived.

---

## Backlog (separate papers, not this one)

| # | Idea | Why it is separate |
|---|---|---|
| P2 | Fertility-aware speculative decoding: per-language draft length and cache budget from a tokenizer tracker | different mechanism, different baseline set |
| P3 | Word-budget protocol plus a learned per-language unit adapter | requires training; this paper is measurement only |
| P4 | Fixed-budget cache controller for FPGA and edge, no paging, budget chosen at build time | different field; this is the hardware follow-up |

The rule: new ideas go to this table with a date. They do not enter the current
paper.
