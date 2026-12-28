"""Draws all figures as vector PDF. Every number is read from ../results_*; nothing is typed in.
Usage: python make_figures.py"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
W = 3.45  # single-column width, inches
# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#666666")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7, "pdf.fonttype": 42,
                     "font.family": "sans-serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})


def rows(name):
    with open(ROOT / name / "summary.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


PART, SYN, REAL = rows("results_partial"), rows("results_server_gen"), rows("results_real")


def mean_of(src, method):
    r = [x for x in src if x["kind"] == "method" and x["name"] == method]
    assert len(r) == 1, method
    return float(r[0]["macro_f1"])


def reps_of(src, table, method):
    v = [float(x["macro_f1"]) for x in src
         if x["kind"].startswith("method_rep") and x["table"] == table and x["name"] == method]
    assert len(v) == 5, (table, method)
    return v


def md_table(path, heading):
    """First markdown table after a heading -> list of lists of cell strings."""
    lines = (ROOT / path).read_text(encoding="utf8").split("\n")
    i = next(k for k, s in enumerate(lines) if s.startswith(heading))
    while not lines[i].startswith("|"):
        i += 1
    out = []
    while i < len(lines) and lines[i].startswith("|"):
        out.append([c.strip() for c in lines[i].strip("|").split("|")])
        i += 1
    return [out[0]] + out[2:]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


def fig_setting():
    fig, ax = plt.subplots(figsize=(W, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.3)
    ax.axis("off")

    def box(x, y, w, h, text, color, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc="white", ec=color, lw=1.1, ls="--" if dashed else "-"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
                linespacing=1.35)

    def arrow(a, b, color="black", dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                     color=color, ls="--" if dashed else "-",
                                     shrinkA=0, shrinkB=0))

    box(0.1, 6.3, 5.0, 2.9, "Capable clients S\n(m of 20)\nunlabelled local text\n"
        "LLM writes pseudo-labels\ntrain small classifier", BLUE)
    box(7.0, 6.65, 2.9, 2.3, "Server\naverages the\nmodels of S\n(FedAvg)", GREY)
    arrow((5.25, 8.25), (6.85, 8.25))
    arrow((6.85, 7.3), (5.25, 7.3))
    ax.text(6.05, 8.4, "local", ha="center", va="bottom", fontsize=6.3)
    ax.text(6.05, 7.15, "global", ha="center", va="top", fontsize=6.3)
    box(5.0, 3.5, 4.9, 1.5, "Incapable clients U\nreceive the final model;\nraw text stays on device", ORANGE)
    arrow((8.3, 6.2), (8.3, 5.15))
    ax.text(8.15, 5.85, "final model", ha="right", va="center", fontsize=6.3)
    box(0.1, 0.15, 9.8, 1.6, "Server-Synth baseline (no client data):\n"
        "a server LLM writes lines from class names and\ntrains the same classifier centrally",
        VERM, dashed=True)
    arrow((8.3, 1.9), (8.3, 3.35), VERM, dashed=True)
    ax.text(8.15, 2.6, "alternative model", ha="right", va="center", fontsize=6.3)
    save(fig, "fig_setting")


def fig_methods():
    # (label, source, key, colour)
    items = [("LLM-Reason (ref.)", PART, "LLM-COT", GREY),
             ("Supervised-S (ref.)", PART, "SUP-S", GREY),
             ("LLM-Letter (ref.)", PART, "LLM-ZERO", GREY),
             ("Fuse", SYN, "FUSE", PURPLE),
             ("Central (ref.)", PART, "CEN-S", GREY),
             ("Fed-LLM", PART, "FED-S@4", BLUE),
             ("Fed-Semi", PART, "FED-SEMI@4", SKY),
             ("Server-Synth", SYN, "SYN-CLS", VERM),
             ("Zero-shot Emb", PART, "EMB-ZS", GREEN),
             ("Ensemble", PART, "ENS-S@4", ORANGE),
             ("Local", PART, "LOCAL-S@4", ORANGE),
             ("Fed-Mix", PART, "FED-MIX", GREY),
             ("Small-LLM (ref.)", PART, "LLM-SMALL", GREY)]
    fig, ax = plt.subplots(figsize=(W, 3.1))
    for i, (label, src, key, c) in enumerate(items):
        m = mean_of(src, key)
        ax.plot([m, m], [i - 0.36, i + 0.36], color="black", lw=1.2, zorder=3)
        for table, marker, off in (("lt_p1", "o", -0.17), ("lt_p2", "^", 0.17)):
            v = reps_of(src, table, key)
            ax.scatter(v, [i + off] * 5, marker=marker, s=11, color=c, alpha=0.8, linewidths=0)
        ax.text(0.69, i, f"{m:.3f}", va="center", ha="left", fontsize=7)
    ax.set_yticks(range(len(items)), [x[0] for x in items])
    ax.invert_yaxis()
    ax.set_xlim(0.1, 0.68)
    ax.set_xlabel("Macro-F1 (14 classes)")
    ax.grid(axis="x", lw=0.4, alpha=0.4)
    save(fig, "fig_methods")


def fig_share():
    ms = (2, 4, 10, 20)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    x = {m: i for i, m in enumerate(ms)}
    for label, key, have, c, marker in (("Fed-LLM", "FED-S", ms, BLUE, "o"),
                                        ("Fed-Semi", "FED-SEMI", ms[:3], SKY, "s"),
                                        ("Ensemble", "ENS-S", ms[:3], ORANGE, "^"),
                                        ("Local", "LOCAL-S", ms[:3], PURPLE, "D")):
        ax.plot([x[m] for m in have], [mean_of(PART, f"{key}@{m}") for m in have],
                color=c, marker=marker, ms=4, lw=1.4, label=label)
    ax.axhline(mean_of(SYN, "SYN-CLS"), color=VERM, ls="--", lw=1.2, label="Server-Synth")
    ax.axhline(mean_of(PART, "EMB-ZS"), color=GREEN, ls=":", lw=1.4, label="Zero-shot Emb")
    ax.set_xticks(range(4), [f"{m} ({m * 5}%)" for m in ms])
    ax.set_xlabel("Capable clients m out of 20 (share)")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.15, 0.53)
    ax.grid(axis="y", lw=0.4, alpha=0.4)
    ax.legend(ncol=2, frameon=False, loc="upper left")
    save(fig, "fig_share")


def coverage():
    """method -> (covered, uncovered), read from the two report files."""
    out = {}
    for path, heading in (("results_partial/PARTIAL.md", "## 次要分析 1"),
                          ("results_server_gen/SERVER_GEN.md", "## 覆盖")):
        for r in md_table(path, heading)[1:]:
            out[r[0]] = (float(r[1]), float(r[2]))
    return out


def fig_coverage():
    cov = coverage()
    items = [("Fed-LLM", "FED-S@4"), ("Fed-Semi", "FED-SEMI@4"), ("Zero-shot\nEmb", "EMB-ZS"),
             ("Server-\nSynth", "SYN-CLS"), ("Fuse", "FUSE")]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    x = np.arange(len(items))
    for j, (label, c, hatch) in enumerate((("covered by S", BLUE, ""),
                                           ("not covered by S", ORANGE, "////"))):
        v = [cov[k][j] for _, k in items]
        bars = ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=c, hatch=hatch, edgecolor="white",
                      label=label, lw=0.3)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center",
                    va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(x, [i[0] for i in items])
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 0.66)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    save(fig, "fig_coverage")


def fig_real():
    items = [("Local", "LOCAL-S"), ("Zero-shot Emb", "EMB-ZS"), ("Server-Synth", "SYN-CLS"),
             ("Majority", "MAJ")]
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.5), sharex=True)
    for ax, llm, title in zip(axes, ("qwen3", "phi4mini"), ("Qwen3-4B", "Phi-4-mini (descriptive)")):
        for variant, label, marker, c, off, fill in (
                ("all", "all scored rows", "o", BLUE, -0.16, True),
                ("dedup", "deduplicated", "s", VERM, 0.16, False)):
            for i, (_, key) in enumerate(items):
                r = [x for x in REAL if x["llm"] == llm and x["variant"] == variant
                     and x["item"] == f"FED-S - {key}"]
                assert len(r) == 1
                v, lo, hi = (float(r[0][k]) for k in ("value", "ci_lo", "ci_hi"))
                ax.errorbar(v, i + off, xerr=[[v - lo], [hi - v]], fmt=marker, ms=4, color=c,
                            mfc=c if fill else "white", capsize=2.2, lw=1.1,
                            label=label if i == 0 else None)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(items)), [f"vs. {x[0]}" for x in items])
        ax.set_ylim(len(items) - 0.5, -0.5)
        ax.set_title(title, fontsize=8, pad=3)
        ax.grid(axis="x", lw=0.4, alpha=0.4)
    axes[0].set_xlim(-0.34, 0.26)
    axes[1].set_xlabel("Macro-F1 difference, Fed-LLM minus comparator")
    axes[0].legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.13))
    fig.subplots_adjust(hspace=0.3)
    save(fig, "fig_real")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig_setting, fig_methods, fig_share, fig_coverage, fig_real):
        f()
    print("figures written to", OUT)
