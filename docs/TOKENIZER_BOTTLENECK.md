# Tokenization is the entry-stage bottleneck for local LLM deployment

**Status: argument, not a measured result.** This document states a position and
the evidence for it, then states the strongest case against it. It is the
motivation for the study, not one of its findings. Numbers from this repository
are cited as such; numbers from other work are cited to the source.

---

## 1. What the 2023 studies established

Two 2023 papers, on the same FLORES-200 corpus used here, measured how many
tokens the same content costs in different languages.

**Petrov, La Malfa, Torr, Bibi (NeurIPS 2023)** evaluated 17 tokenizers and found
token-length premiums up to $15\times$ (Shan under the GPT-4 tokenizer), with
Amharic at $7.68\times$, Hindi at $4.79\times$ and Burmese at $11.70\times$ under
`cl100k`. Byte-level and character-level tokenizers remove script dependence but
still differ by more than $4\times$ for some pairs. Their consequences: commercial
cost at least $2.5\times$ higher, processing time roughly linear in token count,
and a context window that holds "less than a tenth as much" Burmese or Dzongkha
content as English.

**Ahia et al. (EMNLP 2023)** measured the same effect on the commercial ChatGPT
API across 22 languages: up to $5\times$ more tokens, up to $4\times$ more
experiment cost on long-form tasks, and a 4,096-token limit that made it
impossible to fit even one in-context example for Telugu on most of a
summarization set.

Both papers are about the **input bill**: price, latency, context length. Neither
measures the KV cache. That is the gap this repository works in.

Our own measurement lands inside their range: Llama-3.2-1B charges $2.52\times$
for Nepali and $7.48\times$ for Amharic, and our document-level `cl100k` Amharic
premium of $7.38$ is within 4% of Petrov's reported $7.68$ on the same corpus.
The replication is a sanity check, not a new result.

---

## 2. Why the entry stage is structurally different

Tokenization is not just the first step. It has four properties that no other
stage in the stack shares.

**It is decided before the request exists.** The vocabulary is frozen at training
time. A serving system cannot re-tokenize a Nepali request with an Amharic-tuned
vocabulary, because the model's embedding matrix is tied to the vocabulary it was
trained with.

**It is shared across all languages in a multilingual model.** One vocabulary must
serve every script. The compromise is structurally biased toward whichever
language dominated the training corpus, which is English.

**It is outside the control of the application developer.** If you deploy an
open-weight model, you inherit its tokenizer. You can choose a different model,
but you cannot fix the tokenizer of the model you chose, and switching models is
not a deployment decision most teams can make.

**It sets a cost floor that every later stage inherits.** Attention cost, KV
cache, latency and the usable context length all scale with the token count. A
better decoder cannot reduce the number of tokens that were already emitted.

The last property is the one that matters here. Everything downstream is priced in
tokens, and the token count was fixed upstream by a component that was never
optimized for the language being served.

---

## 3. Why local deployment changes the stakes

In a cloud deployment, a $7.5\times$ token premium is a billing multiplier and a
batch-efficiency problem. The provider can add memory, page the cache, or pass the
cost to the customer. In a local deployment, it is a capacity multiplier against a
fixed ceiling.

**The arithmetic.** For Llama-3.2-1B, the KV cache is

$$2 \times 16\ \text{layers} \times 8\ \text{KV heads} \times 64\ \text{dims}
\times \text{bytes per element}$$

which is 32 KiB per token in fp16. One document in our corpus is about 196 cached
tokens in English (6.1 MiB) and 1,460 in Amharic (45.6 MiB). Same content, same
model, $7.5\times$ the memory.

**Why the ceiling is real.** A 1B model quantized to 4 bits occupies roughly
0.5 GB. At 32 KiB per token, the KV cache equals the model's own footprint at
about 16,000 tokens of context. Past that point, the cache is the larger consumer,
and on a phone, an embedded board, or an FPGA the budget was fixed when the device
was built. There is no paging to fall back on.

**Why the trend increases the exposure.** Four things are happening at once:

1. Models that were datacenter-only are being distilled and quantized to run
   locally. Each one inherits its tokenizer's language premium.
2. Context windows are growing. Longer context means the cache, not the weights,
   becomes the dominant term in the memory budget.
3. On-device inference is moving from single requests to concurrent sessions,
   which multiplies the cache by the batch.
4. The communities most affected are often the ones with the least bandwidth and
   the least ability to call a datacenter API. The local deployment is not a
   luxury there; it is the only option.

The first two are the load-bearing claims, and they are checkable. The third and
fourth are arguments about direction, not measurements.

---

## 4. The precise claim

It is not that the tokenizer is "bad." It compresses text, and it does so
efficiently in the language it was built for. The claim is narrower:

> **The unit in which memory is counted is chosen upstream, by a component that
> cannot adapt per language at inference time, and it is not the unit in which
> model quality is measured.**

That mismatch has two consequences, and this repository measures both.

**The cost signal and the quality signal point in different directions.** In our
sweep, fertility predicts token cost by construction, but it does not rank damage:
the fertility–damage correlation is $+0.70$ under Llama and $-0.70$ under Qwen.
So a system that allocates memory by fertility is optimizing a quantity that does
not track the thing it is trying to protect.

**The correction is invisible in the standard metric.** Compression is evaluated
at a fixed ratio (which gives the expensive language more absolute memory) or a
fixed budget (which stops compressing the cheap language). Both hide the
mechanism, and the fixed budget reports near-zero damage for the languages it
never touches.

---

## 5. The case against

Intellectual honesty requires the other side, and some of it is strong.

**"A better tokenizer fixes it."** Partly, and not enough. Multilingual
tokenizers narrow the premium but do not close it: all five multilingual
tokenizers Petrov tested had at least one language above $2.5\times$. Byte-level
tokenization removes the script bias but leaves a $>4\times$ length difference on
some pairs. And changing the tokenizer means retraining the model. It is not a
deployment-time fix for an existing checkpoint.

**"Longer context makes it irrelevant."** The opposite. A larger context window
raises the cap on sequence length, so the cache grows with it. If the window is
what you were short of, the premium bites harder, not less.

**"Quantization and distillation shrink the model."** They shrink the weights,
not the per-token cache. A 4-bit model is exactly the case where the cache becomes
the dominant memory term, because the weights shrank and the cache did not.

**"Linear attention and state-space models remove the KV cache."** This is the
real threat to the premise. If frontier models move to constant-state
architectures, per-token cache memory stops being the constraint and this line of
work loses its object. Current practice is hybrid: interleaved local and global
attention still keeps a growing cache for the global layers, and the compression
literature exists because of it. But the premise is architecture-dependent, and it
should be stated as such.

**"Native multimodal and patch-based representations bypass text tokenization."**
For images and audio, yes. For text, a byte or patch representation is still a
tokenization, and still subject to a length premium.

**"A bigger device fixes it."** Relative premiums do not shrink when memory grows,
because both sides scale. A $7.5\times$ premium on a device with twice the memory
is still a $7.5\times$ premium.

---

## 6. What would actually change the outcome

In order of how quickly each could be deployed:

1. **Selection-aware compression.** Not a new tokenizer, not a new architecture,
   but better choice of which entries to keep once the budget is fixed. Our result
   says this is worth an order of magnitude more than the merge-versus-evict
   decision. It is the only lever available to someone who cannot retrain.
2. **Honest evaluation.** Report the budget and the ratio, name the tokenizer,
   report the fraction actually removed. This costs nothing and it is the
   precondition for anyone optimizing the right thing.
3. **Retention-matched reporting** alongside matched memory. The two controls
   answer different questions and a deployment team needs both.
4. **Multilingual-fair tokenizers.** The durable fix, and the slowest, because it
   requires retraining and re-validation of every downstream checkpoint.
5. **Architectures with bounded state.** The structural fix, and the one that would
   make most of this literature obsolete.

---

## 7. What would falsify this argument

- A demonstration that KV memory, not token count, is already the unit in which
  local deployment budgets are set and reported. (It is not, in any paper we found.)
- Evidence that the token premium does not survive into the cache, for example
  because serving stacks already normalize by content. (Our equal-memory protocol
  exists precisely because they do not.)
- A widely deployed constant-state architecture with no growing cache. (Hybrid
  attention is the current trend against this.)
- Evidence that fertility does predict damage under a corrected protocol. (Our
  sweep finds the opposite, with a sign reversal.)

---

## 8. Why this matters for this repository

The argument is why the protocol is the contribution. If the token premium were
harmless, the choice of protocol would be a presentational detail. Because the
premium is a memory multiplier on a fixed-budget device, the protocol determines
what the measurement means. And because the correction still leaves a $10\times$
spread across selection rules, the next question is not "is compression safe" but
"which compression, chosen how."
