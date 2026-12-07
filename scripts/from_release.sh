#!/usr/bin/env bash
# Rebuild the analysis, paper tables and figures from the released results.
# No GPU required. This is the reproduction check referenced in docs/REPRODUCE.md.
set -euo pipefail
cd "$(dirname "$0")/.."

RAW=(out/compress_llama1b.csv out/compress_qwen3b_s0.csv out/compress_qwen3b_s1.csv)

mkdir -p out/tables out/figures paper/tables paper/figs
cp results/raw/compress_llama1b.csv results/raw/compress_qwen3b_s0.csv \
   results/raw/compress_qwen3b_s1.csv out/

python src/analyze.py \
  --inputs "${RAW[@]}" \
  --outdir out --fixed-budget 1024

python src/make_paper_tables.py --outdir paper/tables

python src/fig_decoupling.py --tables out/tables --outdir paper/figs
python src/fig_protocols.py --inputs "${RAW[@]}" --outdir paper/figs

echo
echo "== reproduction check: regenerated tables vs released tables =="
for f in out/tables/*.csv; do
  base=$(basename "$f")
  if [ -f "results/tables/$base" ]; then
    if diff -q "$f" "results/tables/$base" >/dev/null; then
      echo "  ok      $base"
    else
      echo "  DIFFERS $base"
    fi
  fi
done
echo
echo "paper/tables and paper/figs regenerated."
