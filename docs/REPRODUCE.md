# Reproducing the results

Two paths: regenerate the paper from the released results with no GPU, or re-run
the sweep from scratch.

---

## 0. Environment

```bash
python -m pip install -r requirements.txt
```

The pinned set was used for the released run: `torch 2.15`, `transformers 5.22`,
`numpy 2.5`, `pandas 3.1`, `scipy 1.18`.

Hardware for the released sweep: 2× T4, about 30 GPU-hours per week, 9-hour
sessions. No multi-GPU code; one process per shard. CPU execution works for the
smoke test and the parity gate.

---

## 1. Regenerate the paper with no GPU

```bash
bash scripts/from_release.sh
```

That script copies `results/tables/*.csv` into `out/tables/`, copies the raw sweep
into `out/`, runs the analysis, emits `paper/tables/*.tex`, and draws the figures.
It does not recompute the sweep.

Then compile:

```bash
cd paper && pdflatex main.tex && pdflatex main.tex
```

Expected: 11 pages, no errors, two figures, seven tables.

---

## 2. Verify the harness before trusting any number

```bash
python src/kv_compress.py --selftest --device cpu --dtype float32
```

The self-test asserts two things:

1. The hand-written eager attention path reproduces Hugging Face reference logits
   to $2\times10^{-7}$ maximum absolute error, in fp32.
2. Every compression policy runs, and each keeps approximately the requested
   fraction of entries.

If the parity gate fails, stop. Every downstream number is suspect.

---

## 3. Build the document store

```bash
python src/make_data.py
```

Reads FLORES-200 dev and devtest, joins the six columns, and writes
`data/flores200/parallel_6lang.csv`: 2,009 aligned sentences. Documents are formed
at run time by taking `--sents` consecutive rows, so a document of 10 sentences
starts at row `doc * 10`.

Already committed; run only if you want to rebuild it.

---

## 4. The sweep

One row per (document, language, policy, ratio point). A run checkpoints after
every document, so a killed 9-hour session loses at most one document and a
re-run with the same `--out` and `--append` resumes and de-duplicates on
`(doc, lang, method, ratio, protect_last, model)`.

```bash
# Llama, all 60 documents
python src/kv_compress.py --device cuda --dtype float32 \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --langs english nepali hindi bengali tamil amharic \
  --docs 60 --sents 10 --max-tokens 4096 --ctx-frac 0.75 \
  --ratios 0.3 0.6 0.8 --equal-memory --fixed-budget 1024 \
  --out out/compress_llama1b.csv
```

Qwen is the same command with `--model Qwen/Qwen2.5-3B-Instruct --dtype float16`.
The released run split Qwen into two shards (`--doc-start 0 --docs 30` and
`--doc-start 30 --docs 30`) to fit the session limit.

**Shard naming.** Use one output file per shard
(`out/compress_qwen3b_s0.csv`, `_s1.csv`), then analyze them together. Reusing one
filename across shards is safe for correctness (the de-duplication key includes
`doc`) but makes the downloads hard to tell apart.

### Expected row counts

| Model | Rows | Files |
|---|---|---|
| Llama-3.2-1B | 18,468 | `results/raw/compress_llama1b.csv` |
| Qwen2.5-3B shard 0 | 8,796 | `results/raw/compress_qwen3b_s0.csv` |
| Qwen2.5-3B shard 1 | 8,808 | `results/raw/compress_qwen3b_s1.csv` |
| **Total** | **36,072** | |

A row count that differs by a few hundred usually means a document hit the
`--max-tokens` cap and was skipped. The analysis prints a warning when any row has
`truncated = 1`.

---

## 5. The Kaggle path

`kaggle/kv_sweep.ipynb` is the notebook used for the released sweep. It clones the
repository at `BRANCH`, edits `CONFIG`, builds the command line, and runs it.

Requirements in the notebook UI: accelerator **GPU T4 ×2**, internet **on**, and
an `HF_TOKEN` secret for the gated Llama weights.

One run = one shard. Download the CSV from the notebook output before the session
ends; the working directory is not persisted between sessions.

---

## 6. Analysis

```bash
python src/analyze.py \
  --inputs results/raw/compress_llama1b.csv \
           results/raw/compress_qwen3b_s0.csv \
           results/raw/compress_qwen3b_s1.csv \
  --fixed-budget 1024
```

Writes to `out/tables/`:

| File | Contents |
|---|---|
| `expansion.csv` | fertility per language and tokenizer |
| `equal_memory.csv` | damage at matched memory, with bootstrap intervals |
| `paired_evict_vs_merge.csv` | the operator control, Holm-corrected |
| `regression.csv` | damage on log fertility, per policy |
| `fixed_budget.csv` | the fixed-budget protocol |

Optional inputs: `--needle out/needle.csv`, `--gen out/gen.csv` add
`needle_recall.csv` and `gen_prefix.csv`.

---

## 7. Tables and figures

```bash
python src/make_paper_tables.py --outdir paper/tables
python src/fig_decoupling.py
python src/fig_protocols.py
```

Every number in `paper/tables/*.tex` is generated from
`results/tables/*.csv`. Nothing is hand-typed. If a table and a CSV disagree, the
CSV is right and the generator has a bug.

---

## 8. Determinism

- Compression group selection uses a seeded RNG keyed on
  `(document, layer, ratio)`, so `merge_random` is reproducible.
- Greedy generation is deterministic.
- Bootstrap resampling uses a fixed seed.
- Paired tests are deterministic given the CSVs.

Floating-point results will differ in the last few digits across GPU models and
library versions. The paper reports two decimal places; that is the precision the
parity gate supports.

---

## 9. Known pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `KeyError: 'model'` | lowercase keys in `CONFIG` | the notebook expects uppercase |
| Kaggle claims the run is still going | stale status badge | check the output CSV mtime |
| `ConcurrencyViolation Sequence number must match Draft record` | Kaggle notebook save race | re-save the notebook, retry |
| Fewer rows than expected | a document exceeded `--max-tokens` | raise the cap, check `truncated` |
| Equal-memory ratio looks biased low | truncation | same as above |
