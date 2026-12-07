"""Emit LaTeX table bodies for the paper from out/tables/*.csv.

Every number in the manuscript comes from here, so the tables cannot drift from
the analysis. Run from the repo root:

    llm_env/bin/python src/make_paper_tables.py --outdir paper/tables
"""
import argparse
import os

import numpy as np
import pandas as pd

LANGS = ["nepali", "hindi", "bengali", "tamil", "amharic"]
NICE = {"nepali": "NE", "hindi": "HI", "bengali": "BN", "tamil": "TA", "amharic": "AM"}
METHODS = ["evict_snapkv", "evict_snapkv_word", "evict_h2o", "evict_keynorm",
           "evict_vk", "evict_window", "merge_snapkv", "merge_sim",
           "merge_entropy", "merge_random", "merge_word", "merge_fixed"]


def esc(s):
    return s.replace("_", r"\_")


def short(m):
    return "Llama" if "Llama" in m else "Qwen"


def fmt(x, nd=2):
    return "--" if not np.isfinite(x) else f"{x:.{nd}f}"


def write(path, body):
    # A table body read with \input must close its own rule: LaTeX ends the
    # alignment at end-of-file, so a trailing \bottomrule in the outer file is
    # a "Misplaced \noalign" error.
    with open(path, "w") as f:
        f.write(body)
        if not body.rstrip().endswith(r"\bottomrule"):
            f.write("\\bottomrule\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="out/tables")
    ap.add_argument("--outdir", default="paper/tables")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    T = lambda n: pd.read_csv(os.path.join(args.tables, n))

    exp = T("expansion.csv"); exp["M"] = exp.model.map(short)
    em = T("equal_memory.csv"); em["M"] = em.model.map(short)
    pt = T("paired_evict_vs_merge.csv"); pt["M"] = pt.model.map(short)
    reg = T("regression.csv"); reg["M"] = reg.model.map(short)

    # ---------------- Table 1: fertility -------------------------------
    rows = []
    for l in ["hindi", "nepali", "bengali", "tamil", "amharic"]:
        a = exp[(exp.M == "Llama") & (exp.lang == l)].iloc[0]
        b = exp[(exp.M == "Qwen") & (exp.lang == l)].iloc[0]
        rows.append(f"{l.capitalize():9s} & {a.expansion:.2f} & {a.equal_memory_ratio:.2f} & "
                    f"{b.expansion:.2f} & {b.equal_memory_ratio:.2f} \\\\")
    write(os.path.join(args.outdir, "tab_fertility.tex"), "\n".join(rows) + "\n")

    # ---------------- Table 2: equal-memory damage ----------------------
    rows = []
    for m in METHODS:
        cells = []
        for M in ["Llama", "Qwen"]:
            for l in LANGS:
                r = em[(em.M == M) & (em.method == m) & (em.lang == l)]
                cells.append(fmt(r.delta_nll_pct.iloc[0]) if len(r) else "--")
        rows.append(f"\\texttt{{{esc(m)}}} & " + " & ".join(cells) + r" \\")
    write(os.path.join(args.outdir, "tab_equal_memory.tex"), "\n".join(rows) + "\n")

    # ---------------- Table A1: equal-memory with CIs -------------------
    rows = []
    for M in ["Llama", "Qwen"]:
        for m in METHODS:
            cells = []
            for l in LANGS:
                r = em[(em.M == M) & (em.method == m) & (em.lang == l)]
                if len(r):
                    v = r.iloc[0]
                    cells.append(f"{v.delta_nll_pct:.2f} [{v.ci_lo_pct:.2f}, {v.ci_hi_pct:.2f}]")
                else:
                    cells.append("--")
            rows.append(f"{M} & \\texttt{{{esc(m)}}} & " + " & ".join(cells) + r" \\")
    write(os.path.join(args.outdir, "tab_equal_memory_ci.tex"), "\n".join(rows) + "\n")

    # ---------------- Table 3: operator control -------------------------
    rows = []
    for M in ["Llama", "Qwen"]:
        for l in LANGS:
            r = pt[(pt.M == M) & (pt.lang == l)].iloc[0]
            p = "<0.0001" if r.p_holm < 1e-4 else f"{r.p_holm:.4f}"
            rows.append(f"{M} & {l.capitalize():9s} & {r.mean_a_pct:.2f} & {r.mean_b_pct:.2f} & "
                        f"{r.mean_b_pct - r.mean_a_pct:+.2f} & {p} \\\\")
    write(os.path.join(args.outdir, "tab_operator.tex"), "\n".join(rows) + "\n")

    # ---------------- Table 4: regression, models side by side ----------
    def reg_cells(M, m):
        r = reg[(reg.M == M) & (reg.method == m)]
        if not len(r):
            return "-- & -- & -- & --"
        v = r.iloc[0]
        return (f"\\texttt{{{esc(m)}}} & {v.slope_pct_per_log_expansion:+.2f} & "
                f"{v.r2:.2f} & {v.p:.3f}")

    rows = [f"{reg_cells('Llama', m)} & {reg_cells('Qwen', m)} \\\\" for m in METHODS]
    write(os.path.join(args.outdir, "tab_regression.tex"), "\n".join(rows) + "\n")

    # ---------------- Table 5: protocol comparison ----------------------
    raw = pd.concat([pd.read_csv("out/compress_llama1b.csv"),
                     pd.read_csv("out/compress_qwen3b_s0.csv"),
                     pd.read_csv("out/compress_qwen3b_s1.csv")], ignore_index=True)
    raw["M"] = raw.model.map(short)
    raw["ppl_pct"] = 100 * np.expm1(raw.delta_nll)
    g = raw[(raw.ratio_kind == "grid") & np.isclose(raw.ratio, 0.6)]
    rows = []
    for M in ["Llama", "Qwen"]:
        for l in ["english"] + LANGS:
            # per-document means: a mean context below C hides the docs that were capped
            base = raw[(raw.M == M) & (raw.lang == l) & (raw.method == "evict_snapkv")
                       & (raw.ratio_kind == "grid") & np.isclose(raw.ratio, 0.6)]
            ctx = base.ctx_len.mean()
            kept_fb = np.minimum(base.ctx_len, 1024).mean()
            frac = float(np.mean(1 - np.minimum(base.ctx_len, 1024) / base.ctx_len))
            fr = base.ppl_pct.mean()
            fbrow = raw[(raw.M == M) & (raw.lang == l) & (raw.ratio_kind == "fixed_budget")
                        & (raw.method == "evict_snapkv")]
            emrow = raw[(raw.M == M) & (raw.lang == l) & (raw.ratio_kind == "equal_mem")
                        & (raw.method == "evict_snapkv")]
            fb = fbrow.ppl_pct.mean() if len(fbrow) else 0.0
            e = emrow.ppl_pct.mean() if len(emrow) else 0.0
            rows.append(f"{M} & {l.capitalize():9s} & {ctx:.0f} & {0.4 * ctx:.0f} & "
                        f"{kept_fb:.0f} & {100 * frac:.0f} & "
                        f"{fr:.2f} & {fb:.2f} & {e:.2f} \\\\")
    write(os.path.join(args.outdir, "tab_protocol.tex"), "\n".join(rows) + "\n")

    # ---------------- Table 6: selection vs operator --------------------
    rows = []
    for M in ["Llama", "Qwen"]:
        for l in LANGS:
            vals = [em[(em.M == M) & (em.method == m) & (em.lang == l)].delta_nll_pct.iloc[0]
                    for m in ["merge_snapkv", "merge_sim", "merge_entropy", "merge_random",
                              "merge_word", "merge_fixed"]]
            spread = max(vals) - min(vals)
            op = (em[(em.M == M) & (em.method == "merge_snapkv") & (em.lang == l)].delta_nll_pct.iloc[0]
                  - em[(em.M == M) & (em.method == "evict_snapkv") & (em.lang == l)].delta_nll_pct.iloc[0])
            rows.append(f"{M} & {l.capitalize():9s} & {spread:.2f} & {op:.2f} & {spread / op:.1f} \\\\")
    write(os.path.join(args.outdir, "tab_selection.tex"), "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
