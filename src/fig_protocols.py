"""Figure 2: the same sweep, three standard protocols, three verdicts.

Top row: KV budget each protocol grants each language.
Bottom row: perplexity damage under the same selector (SnapKV eviction).

Fixed ratio equalises relative compression but hands Amharic 7.5x English's
memory. Fixed budget equalises nothing and never compresses English, Hindi or
Nepali in Llama. Equal memory equalises the budget and lets the ratio float.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LANGS = ["english", "hindi", "nepali", "bengali", "tamil", "amharic"]
NICE = {l: l.capitalize() for l in LANGS}
COLOR = {
    "fixed ratio 0.6": "#4c72b0",
    "fixed budget 1024": "#dd8452",
    "equal memory": "#55a868",
}
BUDGET = 1024
METHOD = "evict_snapkv"


def short(m):
    return "Llama-3.2-1B" if "Llama" in m else "Qwen2.5-3B"


def load(paths):
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    d["M"] = d.model.map(short)
    d["ppl_pct"] = 100.0 * (np.exp(d.delta_nll) - 1.0)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["out/compress_llama1b.csv",
                                                    "out/compress_qwen3b_s0.csv",
                                                    "out/compress_qwen3b_s1.csv"])
    ap.add_argument("--outdir", default="out/figures")
    args = ap.parse_args()

    d = load(args.inputs)
    models = ["Llama-3.2-1B", "Qwen2.5-3B"]

    grid = d[(d.ratio_kind == "grid") & np.isclose(d.ratio, 0.6)]
    em = d[(d.ratio_kind == "equal_mem") & (d.method == METHOD)]
    fb = d[(d.ratio_kind == "fixed_budget") & (d.method == METHOD)]
    fr = grid[grid.method == METHOD]

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.8))
    x = np.arange(len(LANGS))
    w = 0.26

    for j, M in enumerate(models):
        # ---- budget ------------------------------------------------------
        ax = axes[0, j]
        ctx = d[d.M == M].groupby("lang").ctx_len.mean().reindex(LANGS)
        kept_fr = 0.4 * ctx
        kept_fb = np.minimum(ctx, BUDGET)
        kept_em = em[em.M == M].groupby("lang").kept_mean.mean().reindex(LANGS)

        for k, (name, vals) in enumerate([
            ("fixed ratio 0.6", kept_fr),
            ("fixed budget 1024", kept_fb),
            ("equal memory", kept_em),
        ]):
            ax.bar(x + (k - 1) * w, vals.values, w, label=name,
                   color=COLOR[name], edgecolor="white", linewidth=0.4)

        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([NICE[l] for l in LANGS], rotation=25, ha="right")
        ax.set_ylabel("KV entries kept")
        ax.set_title(f"({'ab'[j]}) budget per language — {M}", fontsize=8.5, loc="left")
        ax.set_ylim(30, 2600)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        spread = kept_fr.max() / kept_fr.min()
        ax.annotate("", xy=(-1 * w, 1700), xytext=(len(LANGS) - 1 - w, 1700),
                    arrowprops=dict(arrowstyle="<->", color=COLOR["fixed ratio 0.6"], lw=1))
        ax.text((len(LANGS) - 1) / 2.0 - w, 2050, f"{spread:.1f}\u00d7 spread at fixed ratio",
                ha="center", fontsize=7, color=COLOR["fixed ratio 0.6"])


        # ---- damage ------------------------------------------------------
        ax = axes[1, j]
        dmg_fr = fr[fr.M == M].groupby("lang").ppl_pct.mean().reindex(LANGS)
        dmg_fb = fb[fb.M == M].groupby("lang").ppl_pct.mean().reindex(LANGS)
        dmg_em = em[em.M == M].groupby("lang").ppl_pct.mean().reindex(LANGS)

        for k, (name, vals) in enumerate([
            ("fixed ratio 0.6", dmg_fr),
            ("fixed budget 1024", dmg_fb),
            ("equal memory", dmg_em),
        ]):
            v = vals.values
            pos = x + (k - 1) * w
            present = ~np.isnan(v)
            ax.bar(pos[present], v[present], w, label=name,
                   color=COLOR[name], edgecolor="white", linewidth=0.4)
            # protocol did not compress this language: mark as not tested
            for px in pos[~present]:
                ax.plot([px - w / 2, px + w / 2], [0.03, 0.03],
                        color=COLOR[name], lw=2.2, zorder=3, solid_capstyle="butt")
                ax.text(px, 0.30, "0", ha="center", va="bottom",
                        fontsize=6, color=COLOR[name])

        ax.set_xticks(x)
        ax.set_xticklabels([NICE[l] for l in LANGS], rotation=25, ha="right")
        ax.set_ylabel("perplexity increase (%)")
        ax.set_title(f"({'cd'[j]}) damage — same selector, {M}",
                     fontsize=8.5, loc="left")
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        lo = min(-0.8, float(np.nanmin([dmg_fr.min(), dmg_fb.min(), dmg_em.min()])) * 1.6)
        ax.set_ylim(lo, max(10.0, np.nanmax([dmg_fr.max(), dmg_em.max()]) * 1.25))
        ax.axhline(0, color="0.35", lw=0.7, zorder=1)
        if j == 0:
            ax.annotate("tick at 0: language left uncompressed\n(0% removed by construction)",
                        xy=(0.02, 0.97), xycoords="axes fraction", va="top",
                        fontsize=6.5, color="0.35")

    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COLOR[k], label=k) for k in COLOR]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("Three standard protocols, one sweep: the budget and the verdict both change",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.join(args.outdir, "fig2_protocols")
    fig.savefig(base + ".png")
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("wrote", base + ".png")

    for M in models:
        print(f"\n{M}")
        print("  budget spread  fixed-ratio %.1fx  fixed-budget %.1fx  equal-memory %.2fx" % (
            0.4 * d[d.M == M].groupby("lang").ctx_len.mean().reindex(LANGS).max()
            / (0.4 * d[d.M == M].groupby("lang").ctx_len.mean().reindex(LANGS).min()),
            np.minimum(d[d.M == M].groupby("lang").ctx_len.mean().reindex(LANGS), BUDGET).max()
            / np.minimum(d[d.M == M].groupby("lang").ctx_len.mean().reindex(LANGS), BUDGET).min(),
            em[em.M == M].groupby("lang").kept_mean.mean().max()
            / em[em.M == M].groupby("lang").kept_mean.mean().min()))


if __name__ == "__main__":
    main()
