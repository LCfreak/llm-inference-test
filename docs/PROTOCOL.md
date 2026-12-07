# The three protocols, derived

This document is the mathematical spine of the study. It defines the notation,
derives the three evaluation protocols, proves why they cannot be reconciled, and
lists the exact numbers used in the paper. Every symbol here appears in
`paper/main.tex` §3.

---

## 1. Notation

For a document written in language $\ell$:

| Symbol | Meaning |
|---|---|
| $P_\ell$ | number of tokens in the cached context of the document under the model's tokenizer |
| $P_{en}$ | the same quantity for the English translation of the same document |
| $R_\ell = P_\ell / P_{en}$ | **fertility**: tokens spent per English token |
| $r_\ell \in [0,1)$ | fraction of cache entries removed by a compression policy |
| $B$ | absolute memory budget, measured in retained entries |
| $C$ | the budget a fixed-budget protocol holds constant |

A document is tokenized as a whole. The first 75% of tokens form the cached
context; the remaining 25% is the scored continuation. All statements below apply
to the cached context only.

**Fertility is indexed by (tokenizer, language), not by language.** The same
language has different $R_\ell$ under different tokenizers. This is result 1 of
the paper and it invalidates any study that treats fertility as a language-level
covariate.

Measured values (document-level, mean of per-document ratios):

| Language | Llama $R_\ell$ | Qwen $R_\ell$ |
|---|---|---|
| Nepali | 2.52 | 4.32 |
| Hindi | 2.49 | 4.37 |
| Bengali | 5.68 | 4.98 |
| Tamil | 7.37 | 5.94 |
| Amharic | 7.48 | 4.04 |

Source: `results/tables/expansion.csv`.

---

## 2. Fixed ratio

Hold $r_\ell = r$ for all languages. Retained entries:

$$\text{kept}_\ell = (1-r)\,P_\ell.$$

This is linear in fertility. At $r=0.6$:

| Language | Llama kept entries |
|---|---|
| English | 78 |
| Nepali | 197 |
| Bengali | 443 |
| Amharic | 584 |

Amharic is given $7.5\times$ the memory of English and still reported under the
same "60% compressed" label. The protocol confounds compression severity with
absolute memory whenever $P_\ell$ varies.

**Failure mode.** A reader of a fixed-ratio table concludes that Amharic is the
most robust language at $r=0.6$ (3.96% damage) when it is in fact being given
seven times English's memory.

---

## 3. Fixed budget

Hold the retained count at $C$. Then

$$r_\ell = 1 - \frac{C}{P_\ell}, \qquad \text{kept}_\ell = \min(C, P_\ell).$$

Any language with $P_\ell \le C$ has $r_\ell = 0$: it is not compressed, and its
damage is zero **by construction**, not by robustness.

At $C=1024$:

| Language | Llama $P_\ell$ | removed | damage |
|---|---|---|---|
| English | 196 | 0% | 0.00 |
| Nepali | 494 | 0% | 0.00 |
| Hindi | 487 | 0% | 0.00 |
| Bengali | 1108 | 9% | −0.10 |
| Tamil | 1440 | 27% | −0.06 |
| Amharic | 1460 | 28% | 1.29 |

The set of languages a fixed budget actually tests is a function of the
tokenizer, and it excludes exactly the short-context languages that the protocol
was supposed to protect.

---

## 4. Equal memory

Set the budget to the English context length:

$$C = P_{en} \quad\Longrightarrow\quad
r_\ell = 1 - \frac{P_{en}}{P_\ell} = 1 - \frac{1}{R_\ell}.$$

Every language's compressed cache holds exactly as many entries as uncompressed
English. Worked values:

| Language | $R_\ell$ (Llama) | $r_\ell$ | $R_\ell$ (Qwen) | $r_\ell$ |
|---|---|---|---|---|
| Nepali | 2.52 | 0.60 | 4.32 | 0.77 |
| Hindi | 2.49 | 0.60 | 4.37 | 0.77 |
| Bengali | 5.68 | 0.82 | 4.98 | 0.80 |
| Tamil | 7.37 | 0.86 | 5.94 | 0.83 |
| Amharic | 7.48 | 0.87 | 4.04 | 0.75 |

The budget is per document ($C = P_{en}$ for that document), so its mean is about
196 entries for Llama and 200 for Qwen.

**What it holds constant:** memory, the quantity that limits concurrency and the
number of resident sessions on a device.

**What it does not hold constant:** content coverage. English keeps 100% of its
tokens (196 of 196); Amharic keeps 13.4% (196 of 1460). Equal memory is the
deployment constraint, not a fairness statement about content.

This distinction matters because a competing study corrects the protocol along the
other axis (matching retained content). The two controls answer different
questions, and both are needed. See
[`FINDINGS.md`](FINDINGS.md#what-equal-memory-does-and-does-not-hold).

---

## 5. Why no protocol reconciles them

**Proposition.** For languages with unequal fertility, no protocol can hold both
the memory budget $B$ and the compression ratio $r$ constant.

**Proof.** Suppose both $B$ and $r$ are constant. Since a fraction $r$ is removed
from a cache of $P_\ell$ entries, the retained count is $(1-r)P_\ell = B$, hence

$$P_\ell = \frac{B}{1-r}$$

is constant across languages. Fertility is $R_\ell = P_\ell / P_{en}$; since the
documents are translations, $P_{en}$ is fixed by content, so constant $P_\ell$
forces constant $R_\ell$. Contrapositive: unequal fertility implies that $B$ and
$r$ cannot both be held constant. $\square$

**Consequence.** Every cross-lingual compression number is a point in $(B,r)$
space. A table that reports only $r$ does not say which languages were compared
at what pressure. A table that reports only $B$ does not say how much content was
actually removed.

**Recommendation.** Report $(B,r)$, report the removed fraction per language, and
name the tokenizer.

The proposition is elementary. Its value is not depth but consequence: the
literature reports the coordinate that hides the confound.

---

## 6. The retention fraction

The fraction of a language's cache that a fixed budget actually removes is

$$\frac{B}{P_\ell} = \frac{B}{R_\ell\,P_{en}}.$$

This is the quantity that should be reported alongside any fixed-budget result,
because it is the experiment. At $C=1024$ it ranges from 0% (English, Nepali,
Hindi under Llama) to 28% (Amharic under Llama).

---

## 7. Measurement

Quality is measured against an uncompressed forward pass of the same document.

**Perplexity increase** (primary):

$$100\left(\exp(\Delta\mathrm{NLL}) - 1\right), \qquad
\Delta\mathrm{NLL} = \mathrm{NLL}_{\text{compressed}} - \mathrm{NLL}_{\text{uncompressed}}.$$

Since $\mathrm{PPL} = \exp(\mathrm{NLL})$, this is the percent change in
perplexity. Implementation detail: the analysis averages $\Delta\mathrm{NLL}$ over
documents and then exponentiates, i.e. a geometric-mean perplexity ratio. This is
the natural choice because $\Delta\mathrm{NLL}$ is additive.

**Secondary:** KL divergence from the uncompressed next-token distribution, and
top-1 agreement. Both are recorded per row in the raw sweep.

**Uncertainty:** 95% percentile bootstrap intervals over 60 documents, 4000
resamples.

**Paired tests:** Wilcoxon signed-rank over documents, Holm-corrected across the
five non-English languages within each model. Pairing controls for document
difficulty, which dominates the variance.

**Dependence caveat:** the 60 documents are consecutive FLORES sentences, not
independent draws, so bootstrap intervals are optimistic. See `paper/main.tex`
§Limitations.

---

## 8. Summary of the sweep

| Factor | Levels |
|---|---|
| Languages | English, Nepali, Hindi, Bengali, Tamil, Amharic |
| Models | Llama-3.2-1B-Instruct (fp32), Qwen2.5-3B-Instruct (fp16) |
| Documents | 60 per language, 10 consecutive sentences each |
| Polices | 12: six eviction, six merge |
| Ratio points | 0.3, 0.6, 0.8, the per-document equal-memory ratio, and the fixed-budget ratio where $P_\ell > 1024$ |
| Total rows | 36,072 |

Policy list and the operator control (`evict_snapkv` vs `merge_snapkv`, identical
scores, different aggregation) are documented in
[`ARCHITECTURE.md`](ARCHITECTURE.md#policies).
