"""Figure 1: fertility is a property of the tokenizer, not the language.

(a) Slope chart: per-language token expansion under the two tokenizers.
    If fertility were a language property the lines would be near-parallel.
    Amharic is the most expensive language for Llama and the cheapest for Qwen.
(b) Fragility vs fertility for the best selector, per model. The fitted slope
    flips sign between models: fertility does not predict compression damage.

Reads only out/tables/*.csv produced by src/analyze.py.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

ORDER = ["hindi", "nepali", "bengali", "tamil", "amharic"]
COLOR = {
    "hindi": "#2ca02c",
    "nepali": "#ff7f0e",
    "bengali": "#d62728",
    "tamil": "#7570b3",
    "amharic": "#8c6d46",
}
NICE = {l: l.capitalize() for l in ORDER}


def short(model):
    return "Llama-3.2-1B" if "Llama" in model else "Qwen2.5-3B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="out/tables")
    ap.add_argument("--outdir", default="out/figures")
    ap.add_argument("--method", default="evict_snapkv")
    args = ap.parse_args()

    ex = pd.read_csv(os.path.join(args.tables, "expansion.csv"))
    em = pd.read_csv(os.path.join(args.tables, "equal_memory.csv"))
    ex["M"] = ex.model.map(short)
    em["M"] = em.model.map(short)

    fert = ex.pivot(index="lang", columns="M", values="expansion").loc[ORDER]
    mods = list(fert.columns)

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.4, 3.4))

    # ---- panel A: slope chart -------------------------------------------
    xs = [0, 1]
    for lang in ORDER:
        y = fert.loc[lang, mods].values
        axA.plot(xs, y, "-o", color=COLOR[lang], lw=1.8, ms=5, zorder=3)
    axA.set_xticks(xs)
    axA.set_xticklabels(mods)
    axA.set_xlim(-0.62, 1.30)
    axA.set_ylim(1.85, 8.35)
    axA.set_ylabel("tokens per English token")
    axA.set_title("(a) Token expansion depends on the tokenizer", fontsize=9, loc="left")

    # stack labels at each side so near-equal values do not overlap
    def stack_labels(ax, side):
        vals = sorted(((fert.loc[l, mods[side]], l) for l in ORDER), reverse=True)
        gap = 0.30
        placed = []
        for v, l in vals:
            y = v if not placed else min(v, placed[-1] - gap)
            placed.append(y)
            p0 = ax.transData.transform((side, v))
            p1 = ax.transData.transform((side, y))
            dy = (p1[1] - p0[1]) * 72.0 / fig.dpi
            txt = f"{NICE[l]} {v:.2f}\u00d7" if side == 0 else f"{v:.2f}\u00d7"
            ax.annotate(
                txt,
                (side, v),
                xytext=(-9 if side == 0 else 9, dy),
                textcoords="offset points",
                ha="right" if side == 0 else "left",
                va="center",
                fontsize=8,
                color=COLOR[l],
                fontweight="bold" if l == "amharic" else "normal",
            )

    stack_labels(axA, 0)
    stack_labels(axA, 1)
    axA.annotate(
        "Amharic is the most expensive\nlanguage for Llama and the\ncheapest for Qwen",
        xy=(0.70, 2.45),
        ha="center",
        va="center",
        fontsize=7,
        color=COLOR["amharic"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLOR["amharic"], lw=0.6, alpha=0.9),
    )
    axA.grid(axis="y", alpha=0.25, lw=0.5)

    # ---- panel B: fragility vs fertility --------------------------------
    for i, (m, marker) in enumerate(zip(mods, ["o", "s"])):
        s = em[(em.M == m) & (em.method == args.method)].set_index("lang")
        j = s.join(fert[m]).dropna()
        x = j[m].values
        y = j["delta_nll_pct"].values
        col = "#1f4e79" if i == 0 else "#a6611a"
        rho, _ = spearmanr(x, y)
        axB.scatter(x, y, s=42, marker=marker, color=col,
                    label=f"{m} (\u03c1={rho:+.2f})", zorder=3,
                    edgecolor="white", linewidth=0.6)
        for lang in j.index:
            axB.annotate(
                NICE[lang][:3],
                (j.loc[lang, m], j.loc[lang, "delta_nll_pct"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=6.5,
                color=col,
            )
        lr = linregress(x, y)
        xx = np.linspace(x.min() * 0.9, x.max() * 1.05, 20)
        axB.plot(xx, lr.intercept + lr.slope * xx, "--", color=col, lw=1.2, alpha=0.85)
    axB.set_xlabel("token expansion vs English")
    axB.set_ylabel("perplexity increase at equal memory (%)")
    axB.set_title("(b) Damage does not track fertility", fontsize=9, loc="left")
    axB.legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=0.4)
    axB.grid(alpha=0.25, lw=0.5)

    fig.tight_layout()
    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.join(args.outdir, "fig1_decoupling")
    fig.savefig(base + ".png")
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("wrote", base + ".png")
    print("wrote", base + ".pdf")

    # console summary
    print("\nfertility rank correlation across tokenizers: "
          f"rho={spearmanr(fert[mods[0]], fert[mods[1]])[0]:+.3f}")
    for m in mods:
        s = em[(em.M == m) & (em.method == args.method)].set_index("lang")
        j = s.join(fert[m]).dropna()
        lr = linregress(j[m], j["delta_nll_pct"])
        print(f"  {m}: slope={lr.slope:+.3f} %PPL per log-expansion  "
              f"rho={spearmanr(j[m], j['delta_nll_pct'])[0]:+.3f}")


if __name__ == "__main__":
    main()
