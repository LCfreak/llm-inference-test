<div align="center">

# Selection, Not Aggregation

**Matched-memory KV-cache compression across six languages and twelve policies**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Status: manuscript v0.9](https://img.shields.io/badge/status-manuscript_v0.9-orange.svg)](docs/ROADMAP.md)
[![Reproduction: byte-identical](https://img.shields.io/badge/reproduction-byte--identical-brightgreen.svg)](docs/REPRODUCE.md)
[![Measurements: 36,072](https://img.shields.io/badge/measurements-36%2C072-blueviolet.svg)](results/raw/)

**Ashutosh Bhattarai** · Pulchowk Campus, Tribhuvan University

[Paper (PDF)](paper/main.pdf) · [Findings](docs/FINDINGS.md) · [Reproduce](docs/REPRODUCE.md) · [Website](https://ashutoshb.com.np)

</div>

---

> **The finding in one sentence.** Matching memory removes the language gap but
> not the method gap: at equal memory, twelve KV-cache policies still differ by 8
> to 11 perplexity points, and that spread comes from **which** entries are
> selected, not from whether they are **evicted or merged**.

---

## Contents

- [At a glance](#at-a-glance)
- [The problem](#the-problem-in-three-numbers)
- [How the measurement works](#how-the-measurement-works)
- [Key results](#key-results)
- [The protocol algebra](#the-protocol-algebra)
- [Why this is not another compression paper](#why-this-is-not-another-compression-paper)
- [The twelve policies](#the-twelve-policies)
- [Repository map](#repository-map)
- [Quick start](#quick-start)
- [Reproduce without a GPU](#reproduce-without-a-gpu)
- [Status](#status)
- [Limits](#limits-worth-stating-first)
- [Related work](#related-work)
- [Citation](#citation)

---

## At a glance

| | |
|---|---|
| **Question** | Once languages are compared at equal memory, does the choice of compression method still matter? |
| **Why it matters** | On a fixed-memory device, an Amharic request gets the same cache as an English one. That is the deployment condition nobody measures. |
| **Approach** | One sweep, three protocols, twelve policies, evaluated on the same documents. |
| **Scale** | 6 languages × 2 models × 12 policies over 60 documents = **36,072 scored measurements** |
| **Models** | Llama-3.2-1B-Instruct (fp32) · Qwen2.5-3B-Instruct (fp16) |
| **Languages** | English, Nepali, Hindi, Bengali, Tamil, Amharic (FLORES-200) |
| **Headline** | Mean selection spread **8.2–10.9 pp** vs mean operator gap **0.55–0.89 pp**; median ratio **12–14×** |
| **Correctness** | Hand-written attention verified against Hugging Face to **2×10⁻⁷** |
| **Reproduction** | Analysis regenerates all five released tables **byte-identically** |

---

## The problem, in three numbers

**1. The same content costs different memory.** Subword tokenizers trained on
English-skewed corpora need more tokens for the same sentence in other scripts.
Under Llama-3.2, Nepali costs **2.52×** and Amharic **7.48×** the tokens of
English. Under Qwen2.5, Amharic costs **4.04×**. Fertility is a property of the
*tokenizer*, not the language.

**2. Both standard protocols hide this.** A fixed compression ratio gives a
high-fertility language proportionally *more* entries: at $r=0.6$, English keeps
78 and Amharic keeps 584. A fixed token budget gives it *less content*: at
$C=1024$, English, Nepali and Hindi are never compressed at all, while Amharic
loses 28%. A 0% damage cell in a fixed-budget table is not robustness. It is
non-treatment.

**3. The choice of protocol changes the answer by an order of magnitude.** For the
same policy and the same documents, the worst equal-memory cell is **10.8×**
(Llama) and **10.6×** (Qwen) larger than the worst fixed-budget cell.

The fix is to hold **memory** constant: every language keeps exactly as many
entries as uncompressed English, about **196** for Llama and **200** for Qwen.

> This is a *capacity* control, not a content control. English keeps 100% of its
> tokens; Amharic keeps 13.4% of its own. That is the real deployment condition,
> and it is why the study is about which entries survive a fixed budget.
> See [the scope note](docs/FINDINGS.md#what-equal-memory-does-and-does-not-hold).

---

## How the measurement works

No `model.generate`. The harness implements the forward pass so that the cache can
be modified between prefill and decode:

```text
 text ──► tokenizer ──► tokens Pℓ ──► prefill ──► per-layer K, V  (post-RoPE)
                                            │
                                            ▼
                              compression policy: SELECT → EVICT | MERGE
                                            │
                                            ▼
                              matched-memory cache + log-mass bias
                                            │
                     continuation ──────────┴──► decode ──► NLL / KL / top-1
                                                              (vs uncompressed)
```

Three design choices do the work:

- **Paired within a document.** The uncompressed and compressed passes share the
  same prefill, so every metric is a comparison against that document's own
  baseline.
- **Log-mass bias on merge.** A merged entry stands for $m$ tokens, so it gets
  $+\log m$ on its attention logit. Merging is therefore *not* handicapped by a
  bookkeeping artifact. If anything, the harness is biased toward merging.
- **A parity gate before any sweep.** `--selftest` asserts the hand-written
  attention path matches Hugging Face logits to $2\times10^{-7}$ in fp32. Without
  it, every number is suspect.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Key results

| # | Result | Number | Evidence |
|---|---|---|---|
| 1 | Fertility belongs to the tokenizer | Amharic: $7.48\times$ (Llama) vs $4.04\times$ (Qwen); rankings uncorrelated, $\rho=-0.10$ | [`expansion.csv`](results/tables/expansion.csv) |
| 2 | Fertility does not rank damage | $\rho=+0.70$ (Llama) vs $-0.70$ (Qwen): the sign reverses | [`regression.csv`](results/tables/regression.csv) |
| 3 | Fragility ordering *is* stable | Llama vs Qwen damage ranks, $\rho=+0.90$ ($p=0.037$) | [`equal_memory.csv`](results/tables/equal_memory.csv) |
| 4 | Selection ≫ aggregation | 10/10 cells, Holm $p\le0.023$; 8.2–10.9 pp vs 0.55–0.89 pp | [`paired_evict_vs_merge.csv`](results/tables/paired_evict_vs_merge.csv) |
| 5 | Protocol changes the answer | worst-cell ratio 10.8× (Llama), 10.6× (Qwen) | [`fixed_budget.csv`](results/tables/fixed_budget.csv) |

### What each result means

**1. Token-cost rankings are tokenizer-specific.** A study that selects
"high-fertility languages" under one tokenizer and generalizes to another is
measuring its tokenizer. Six languages, two tokenizers, opposite orderings.

**2. A cost proxy is not a damage proxy.** Amharic is the most expensive language
under Llama and the cheapest under Qwen, and it is not the most damaged under
either. Allocating memory by fertility optimizes the wrong quantity.

**3. Something real is being measured.** The *fragile* languages are Nepali and
Amharic under both models, even though the compression ratios differ (Llama keeps
40% of Hindi/Nepali but 13.5% of Amharic; Qwen keeps 17% of Tamil but 25% of
Amharic). Fragility is a property of the language–model pair. It is simply not
token count.

**4. Where the engineering is.** If you have one decision to spend, spend it on
the selector. Qwen Amharic loses 26.61% under attention-free eviction and 5.32%
under merge-with-SnapKV-selection: a good selector with the "wrong" operator beats
a bad selector with the "right" one by **5×**.

**5. Reporting conventions decide the conclusion.** The same policy reads as
"nearly free" or "catastrophic" depending on the control.

---

## The protocol algebra

Let $P_\ell$ be the token length of a document and $P_{en}$ its English
translation. Fertility is $R_\ell = P_\ell / P_{en}$.

| Protocol | Rule | Failure |
|---|---|---|
| Fixed ratio | $\text{kept} = (1-r)P_\ell$ | gives the expensive language more memory |
| Fixed budget | $r_\ell = 1 - C/P_\ell$ | leaves short-context languages uncompressed |
| Equal memory | $C = P_{en}\ \Rightarrow\ r_\ell = 1 - 1/R_\ell$ | memory matched, content unmatched |

**Proposition.** For unequal fertility, no protocol can hold both the budget $B$
and the ratio $r$ constant. If both were constant, $P_\ell = B/(1-r)$ would be
constant, so $R_\ell$ would be constant.

Every cross-lingual number is therefore a point in $(B,r)$ space, and reporting
one coordinate hides the other. Full derivation: [docs/PROTOCOL.md](docs/PROTOCOL.md).

---

## Why this is not another compression paper

The *diagnosis* is not ours. Petrov et al. (NeurIPS 2023) and Ahia et al. (EMNLP
2023) showed on the same corpus that equivalent content costs up to an order of
magnitude more tokens in some languages, distorting API cost, latency and usable
context. A concurrent ACL ARR 2026 submission reaches the cache-level version:
fixed budgets penalize high-fertility languages, and matching retained content
closes the mean gap, using two evictors.

This work cites that, does not claim it, and asks what it leaves open:

> After the protocol is corrected, does the choice of **method** still matter?

Yes, and the axis is **selection**, not aggregation. That claim needs a
twelve-policy grid and a paired test; it survives a change of motivation, and it
survives someone else publishing the diagnosis. Argument and counter-argument:
[docs/TOKENIZER_BOTTLENECK.md](docs/TOKENIZER_BOTTLENECK.md).

---

## The twelve policies

<details>
<summary><b>Six eviction rules</b></summary>

| Policy | Selection signal |
|---|---|
| `evict_snapkv` | attention from the last $W$ queries, average-pooled, plus observation window |
| `evict_snapkv_word` | same score lifted to whole-word granularity |
| `evict_h2o` | cumulative attention received |
| `evict_keynorm` | inverse key $L_2$ norm |
| `evict_vk` | value/key norm (static-KV class) |
| `evict_window` | sliding window (recency) |

</details>

<details>
<summary><b>Six merge rules</b></summary>

| Policy | Grouping signal |
|---|---|
| `merge_snapkv` | **identical scores to `evict_snapkv`**; collapses runs instead of dropping them |
| `merge_sim` | cosine similarity between adjacent keys |
| `merge_entropy` | attention entropy |
| `merge_random` | seeded random groups |
| `merge_word` | word boundaries |
| `merge_fixed` | fixed stride |

</details>

**The operator control** is `evict_snapkv` vs `merge_snapkv`: same scores, same
selection, only the aggregation differs. That pair is the controlled experiment
behind result 4.

---

## Repository map

```text
src/
  kv_compress.py        harness: prefill → compress → score; --selftest parity gate
  analyze.py            tables, bootstrap CIs, paired tests, figures
  make_data.py          FLORES-200 → parallel six-language store
  make_paper_tables.py  results/tables → paper/tables/*.tex
  fig_decoupling.py     Figure 1
  fig_protocols.py      Figure 2
  serve_bench.py        serving-capacity probe (exploratory)
  run_all.sh            one entry point per experiment

data/flores200/         aligned six-language corpus (2,009 sentences)
kaggle/kv_sweep.ipynb   the 2× T4 sweep notebook
results/tables/         released result tables (CSV)
results/raw/            the 36,072-row sweep
results/analysis_both.log
paper/                  manuscript source, generated tables, figures, PDF
docs/                   protocol, findings, reproduction, architecture, roadmap
scripts/                rebuild from release; publish new results
```

---

## Quick start

```bash
python -m pip install -r requirements.txt
python src/make_data.py
python src/kv_compress.py --selftest --device cpu --dtype float32
```

The third command is the correctness contract. If the parity gate fails, stop:
every downstream number is suspect.

A GPU sweep, one shard:

```bash
python src/kv_compress.py --device cuda --dtype float32 \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --langs english nepali hindi bengali tamil amharic \
  --docs 60 --sents 10 --max-tokens 4096 --ctx-frac 0.75 \
  --ratios 0.3 0.6 0.8 --equal-memory --fixed-budget 1024 \
  --out out/compress_llama1b.csv
```

---

## Reproduce without a GPU

```bash
bash scripts/from_release.sh
cd paper && pdflatex main.tex && pdflatex main.tex
```

The script rebuilds the analysis from `results/raw/`, regenerates
`paper/tables/*.tex` and the figures, and then **diffs** each regenerated table
against the released one. All five currently report `ok`. The manuscript compiles
to 11 pages with no errors.

Regenerating a number looks like this:

```bash
python src/analyze.py --inputs results/raw/compress_*.csv --fixed-budget 1024
```

Full matrix, shard counts, Kaggle setup and pitfalls: [docs/REPRODUCE.md](docs/REPRODUCE.md).

---

## Status

**Frozen:** the 36,072-row sweep, the three-protocol comparison, the fertility
table for seven tokenizers, the operator control, the regression, the manuscript
draft v0.9.

**Pending** (each with a success criterion in [docs/ROADMAP.md](docs/ROADMAP.md)):

| Task | What it adds | GPU |
|---|---|---|
| R0 | selection spread vs operator spread, as distributions | no |
| R1 | free-running generation agreement | ~3 h |
| R2 | needle recall, English + Nepali | ~4 h |
| R3 | RoPE-aware merge ablation | ~9 h |
| R4 | attention-dispersion mechanism, $n=360$ | no |

The manuscript's final title depends on R3: if a position-aware merge closes the
operator gap, the operator claim weakens and the title changes.

---

## Limits, worth stating first

- **$n=5$ languages.** The fertility–damage correlations cannot reach significance
  at that size. The defensible argument is the *sign reversal*, not the $p$-value.
- **The headline comparison is a range against a point.** R0 fixes this by
  comparing distributions across six evictors and six mergers. Until then, the
  claim is "this operator is second-order."
- **Likelihood only.** Generation and needle results are pending. A 10-point
  perplexity gap may or may not change an answer.
- **Two small models.** Fertility ratios transfer across scale; absolute damage at
  87% removal may not.

Every one of these is expanded, with the objection stated in the strongest form,
in [docs/FINDINGS.md](docs/FINDINGS.md).

---

## Related work

- Petrov, La Malfa, Torr, Bibi. *Language Model Tokenizers Introduce Unfairness
  Between Languages.* NeurIPS 2023.
- Ahia, Kumar, Gonen, Kasai, Mortensen, Smith, Tsvetkov. *Do All Languages Cost
  the Same?* EMNLP 2023.
- Anonymous. *Equal Tokens, Unequal Losses: Fixed KV-Cache Budgets Penalize
  High-Fertility Languages.* ACL ARR 2026, under review.
- Li et al. *SnapKV.* NeurIPS 2024. · Zhang et al. *H2O.* NeurIPS 2023. ·
  Zhang et al. *CaM.* ICML 2024. · Devoto et al. *L2-norm KV compression.* 2024.

---

## Citation

```bibtex
@misc{bhattarai2026selection,
  title  = {Selection, Not Aggregation: Matched-Memory KV-Cache Compression
            Across Languages},
  author = {Bhattarai, Ashutosh},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/LCfreak/llm-inference-test}
}
```

`CITATION.cff` is in the repository root.

---

<div align="center">

**Code:** MIT · **Manuscript and figures:** CC BY 4.0 · **FLORES-200:** CC BY-SA 4.0

</div>
