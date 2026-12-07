# Harness architecture

Why the code looks the way it does, and which choices could bias a result if you
changed them.

---

## The core constraint: compression happens between prefill and decode

Off-the-shelf generation APIs do not expose the cache. To compress it you need
the post-RoPE keys and values of every layer, then you need to decode against the
modified tensors. So the harness implements the forward pass itself instead of
calling `model.generate`.

Three functions define the experiment:

| Function | What it does |
|---|---|
| `prefill(model, ids)` | Full causal pass over the cached context. Returns per layer: `K`, `V` (post-RoPE), cumulative attention received by each key, normalized attention-row entropy, and the observation-window attention used by SnapKV. |
| `compress_context(stats, method, ratio, ...)` | Builds groups of adjacent entries per layer and replaces each group by its mean K/V. Returns the compressed cache plus a per-entry log-mass bias. |
| `continue_with_cache(model, cont_ids, comp, start_pos)` | Decodes the continuation against the compressed cache. Positions start at `start_pos`, so RoPE offsets remain correct. |

```
ids ──► prefill ──► stats (K, V, scores per layer)
                          │
                          ▼
                    compress_context ──► cache + bias
                          │
cont_ids ────────────────►┴──► continue_with_cache ──► logits ──► NLL
```

Because the uncompressed pass and the compressed pass share the same `prefill`
outputs, every metric is a paired comparison within a document.

---

## The parity gate

`--selftest` asserts that the hand-written attention path reproduces Hugging
Face reference logits to $2\times10^{-7}$ maximum absolute error in fp32. This is
the correctness contract. A silent error in attention, RoPE, or the GQA repeat
would contaminate every number, and the gate is the only thing standing between
the harness and that failure mode.

The gate covers the **forward pass**. It does not independently verify the
compression code; that is checked by two degenerate cases:

1. `ratio = 0` must reproduce the uncompressed logits (identity groups).
2. A group of size one must be a no-op.

There is no external reference for a merged cache, which is a real limitation. See
`FINDINGS.md`.

---

## RoPE and merging

Keys are rotated before they enter the cache. Averaging two post-RoPE keys
produces a vector that no position would have produced. This is a plausible cause
of the consistent merge penalty, and it is testable: un-rotate, merge, re-rotate
to the group's mean position (roadmap task R3).

The harness resolves the model family's own `apply_rotary_pos_emb` at run time so
a future architecture cannot silently use Llama's convention for a different one.

---

## Attention mass is preserved on merge

A merged entry stands for $m$ tokens. If you simply average the group, the $m$
tokens' attention mass collapses to that of one token, which would handicap every
merge policy mechanically. `apply_groups` therefore adds $\log m$ to that entry's
attention logit.

This matters for the operator result: merging is **not** losing to eviction because
of a bookkeeping artifact. The comparison is as fair as the harness can make it.
If anything, it is biased toward merging.

Mean accumulation runs in fp32 even when the cache is fp16, because a 2000-entry
fp16 cumulative sum loses precision; the returned cache is cast back to the
model's dtype so the downstream matmul does not fail on fp16 or bfloat16.

---

## Policies

Twelve policies, six eviction and six merge.

### Eviction (drop entries)

| Policy | Selection signal |
|---|---|
| `evict_snapkv` | attention received from the last $W$ queries, average-pooled, plus the observation window |
| `evict_snapkv_word` | the same score lifted to whole-word granularity: a word's score is its best fragment's |
| `evict_h2o` | cumulative attention received across the prefill |
| `evict_keynorm` | inverse key $L_2$ norm (Devoto et al. 2024) |
| `evict_vk` | value/key norm, the static-KV class used by block-wise pruning work |
| `evict_window` | sliding window: keep the most recent entries |

### Merge (collapse entries into neighbours)

| Policy | Grouping signal |
|---|---|
| `merge_snapkv` | **identical scores to `evict_snapkv`**; collapses the least important runs |
| `merge_sim` | cosine similarity between adjacent keys |
| `merge_entropy` | attention entropy |
| `merge_random` | seeded random groups |
| `merge_word` | word boundaries |
| `merge_fixed` | fixed stride |

### The operator control

`evict_snapkv` and `merge_snapkv` share their scores exactly and differ only in
whether selected entries are dropped or averaged into their neighbours. That pair
is the controlled experiment behind result 4, and it is the reason the harness has
to expose both the selection scores and the aggregation step separately.

---

## Memory accounting

Retained entries are counted, not bytes, because entries per layer is what limits
batch size. `kept_mean` is the mean number of groups per compressed layer;
`kv_saved_total` is the fraction of all layer-tokens removed. The equal-memory
budget is expressed as a **ratio** $r_\ell = 1 - P_{en}/P_\ell$ computed per
document, so that it targets exactly $P_{en}$ retained entries.

The first token (BOS attention sink) is protected by default (`--protect-first 1`).
`--protect-last N` optionally excludes the most recent $N$ tokens from
compression, which is the recency control.

---

## Determinism and sharding

- Group selection uses a seeded RNG keyed on `(document, layer, ratio)`, so
  `merge_random` is reproducible.
- Rows are flushed after every document and de-duplicated on
  `(doc, lang, method, ratio, protect_last, model)`, so a killed session loses at
  most one document and a re-run resumes cleanly.
- Shards are defined by `--doc-start` and `--docs`; one output file per shard is
  recommended for bookkeeping.

---

## What a row contains

```
doc, lang, method, ratio, ratio_kind, model, ctx_len, ref_ctx_len,
equal_mem_ratio, n_scored, kept_mean, kv_saved_total,
nll_base, nll, delta_nll, kl, top1_agree, gen_prefix_frac, protect_last
```

`ratio_kind` is one of `grid`, `equal_mem`, `fixed_budget`. Filtering on it is how
the three protocols are separated from a single raw file. This design means the
protocol comparison is a view over one sweep, not three separate experiments with
different conditions.

`gen_prefix_frac` is populated only when `--gen-steps > 0`. The needle runner
emits a different schema (`exact`, `tok_acc`) and is analyzed separately.

---

## Trade-offs

| Choice | Why | Cost |
|---|---|---|
| Hand-written eager attention | only way to modify the cache between prefill and decode | slower than FlashAttention; no paged serving |
| One process per shard, no multi-GPU | T4 quota and session limits | manual shard bookkeeping |
| Count entries, not bytes | entries drive concurrency | ignores dtype-dependent byte cost |
| Post-RoPE merging | matches what real caches contain | merge penalty may be positional; R3 tests it |
| Likelihood metrics | cheap, paired, high coverage | does not prove task quality; generation run is pending |
