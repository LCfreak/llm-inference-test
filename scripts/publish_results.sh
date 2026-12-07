#!/usr/bin/env bash
# After a fresh sweep, copy the canonical outputs into results/ so the
# repository stays self-describing. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results/tables results/raw

cp -f out/tables/*.csv results/tables/
for f in out/compress_llama1b.csv out/compress_qwen3b_s0.csv out/compress_qwen3b_s1.csv; do
  [ -f "$f" ] && cp -f "$f" results/raw/
done
[ -f out/analysis_both.log ] && cp -f out/analysis_both.log results/

echo "results/ updated:"
find results -type f | sort
