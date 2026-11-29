"""Slide-ready PNG charts from the CSVs in results/ (python -m chunking_benchmark.charts)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .chunkers import STRATEGIES  # noqa: E402
from .run import BASELINE, BUDGET, RESULTS  # noqa: E402

OUT = RESULTS / "charts"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
# Fixed categorical order (validated reference palette); one hue per family, page = neutral gray.
FAMILY_COLORS = {
    "Fixed size": "#257de0", "Recursive": "#f47230", "Token": "#00b894", "Sentence": "#f2a600",
    "Structure aware": "#ee7fac", "Semantic": "#008a17", "Hierarchical": "#6a4ce2", "Page": "#8c8c8c",
}
DOC_LABELS = {"rag_survey": "RAG survey", "tracemonkey_paper": "TraceMonkey paper",
              "f1_financial_regulations": "F1 regulations", "uber_10q_q1_2022": "Uber 10-Q",
              "climate_change_notes": "Climate notes"}
TYPE_LABELS = {"factual": "Factual", "paraphrased": "Paraphrased", "table": "Table",
               "multi_hop": "Multi-part", "comparison": "Comparison", "false_premise": "False premise"}


def family(strategy):
    fam = STRATEGIES[strategy][0]
    return "Fixed size" if fam == "Sliding window" else fam


def color(strategy):
    return FAMILY_COLORS[family(strategy)]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
        "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def family_legend(ax, families, loc="lower right"):
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=FAMILY_COLORS[f]) for f in families]
    ax.legend(handles, families, loc=loc, frameon=False, fontsize=9, labelcolor=TEXT2)


def save(fig, name, subtitle=None):
    if subtitle:
        fig.text(0.01, -0.02, subtitle, color=TEXT2, fontsize=8.5, ha="left", va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def pct(ax, axis="x"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def ranking(s):
    s = s.sort_values("recall@5")
    fig, ax = plt.subplots(figsize=(9, 7.2))
    y = np.arange(len(s))
    ax.barh(y, s["recall@5"], color=[color(x) for x in s.strategy], height=0.62)
    ax.errorbar(s["recall@5"], y, xerr=[s["recall@5"] - s["recall@5_ci_low"], s["recall@5_ci_high"] - s["recall@5"]],
                fmt="none", ecolor=TEXT, elinewidth=1, capsize=2.5)
    ax.set_yticks(y, [f"{x}  ★" if x == BASELINE else x for x in s.strategy])
    for yi, v, hi in zip(y, s["recall@5"], s["recall@5_ci_high"]):
        ax.text(hi + 0.008, yi, f"{v:.0%}", va="center", fontsize=8.5, color=TEXT)
    lo = max(0, s["recall@5_ci_low"].min() - 0.08)
    ax.set_xlim(lo, 1.03)
    pct(ax)
    ax.grid(axis="y", visible=False)
    best = s.iloc[-1]
    ax.set_title(f"{best.strategy} finds the most evidence: {best['recall@5']:.0%} recall@5")
    ax.set_xlabel("Evidence recall@5 (share of evidence phrases in the top 5 chunks), 95% bootstrap CI")
    family_legend(ax, [f for f in FAMILY_COLORS if any(family(x) == f for x in s.strategy)])
    save(fig, "01_ranking_recall5", f"★ = current app setting. All 5 documents, {int(s.questions.iloc[0])} answerable questions, hybrid retriever fixed.")


# Selective direct labels (offset in points, alignment) so names never collide; the rest are in the table.
SCATTER_LABELS = {"fixed_1000_o200": (8, 0, "left"), "small_to_big": (8, 0, "left"),
                  "semantic_p95": (8, -6, "left"), "token_256": (0, 11, "center"), "section": (-8, 7, "right"),
                  "sentence_6": (8, -1, "left"), "paragraph": (-8, -6, "right"),
                  "recursive_1000_per_page": (-8, 6, "right"), "sentence_3": (8, 0, "left"),
                  "fixed_1000": (8, 0, "left"), "fixed_512": (8, 0, "left"), "recursive_256": (8, 0, "left"),
                  "fixed_256": (8, 0, "left"), "page": (-8, 0, "right")}


def quality_vs_cost(s):
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for _, r in s.iterrows():
        ax.scatter(r["context_tokens@5"], r["recall@5"], s=70, color=color(r.strategy),
                   edgecolor="white", linewidth=1.5, zorder=3)
        if r.strategy not in SCATTER_LABELS:
            continue
        dx, dy, ha = SCATTER_LABELS[r.strategy]
        ax.annotate(("★ " if r.strategy == BASELINE else "") + r.strategy, (r["context_tokens@5"], r["recall@5"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8, color=TEXT, ha=ha, va="center")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    pct(ax, "y")
    ax.set_xlabel("Average context sent to the LLM per question (tokens, top 5 chunks, log scale)")
    ax.set_ylabel("Evidence recall@5")
    ax.set_title("Quality vs cost: top-left is best (more evidence, fewer tokens)")
    family_legend(ax, [f for f in FAMILY_COLORS if any(family(x) == f for x in s.strategy)], "lower right")
    save(fig, "02_quality_vs_cost", "★ = current app setting. Unlabelled points are listed in the overall table.")


def equal_budget(s):
    col = f"recall@{BUDGET}tok"
    s = s.sort_values(col)
    fig, ax = plt.subplots(figsize=(9, 7.2))
    y = np.arange(len(s))
    ax.barh(y, s[col], color=[color(x) for x in s.strategy], height=0.62)
    ax.set_yticks(y, s.strategy)
    for yi, v in zip(y, s[col]):
        ax.text(v + 0.012, yi, f"{v:.0%}", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(max(0, s[col].min() - 0.1), 1.02)
    pct(ax)
    ax.grid(axis="y", visible=False)
    best = s.iloc[-1]
    ax.set_title(f"At an equal {BUDGET:,}-token budget, {best.strategy} leads with {best[col]:.0%}")
    ax.set_xlabel(f"Evidence recall when context is capped at {BUDGET:,} tokens")
    family_legend(ax, [f for f in FAMILY_COLORS if any(family(x) == f for x in s.strategy)])
    save(fig, "03_equal_token_budget", "Removes the advantage big chunks get from simply sending more text.")


def size_sweep(s):
    get = s.set_index("strategy")
    lines = {
        "Fixed size, no overlap": ["fixed_256", "fixed_512", "fixed_1000"],
        "Recursive (with overlap)": ["recursive_256", "recursive_512", "recursive_1000"],
        "Fixed size + 20% overlap": ["fixed_512_o100", "fixed_1000_o200"],
    }
    sizes = {"fixed_256": 256, "fixed_512": 512, "fixed_1000": 1000, "recursive_256": 256, "recursive_512": 512,
             "recursive_1000": 1000, "fixed_512_o100": 512, "fixed_1000_o200": 1000}
    colors = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for (label, names), c in zip(lines.items(), colors):
        names = [n for n in names if n in get.index]
        if not names:
            continue
        xs, ys = [sizes[n] for n in names], [get.loc[n, "recall@5"] for n in names]
        ax.plot(xs, ys, marker="o", ms=8, lw=2, color=c, label=label, mec="white", mew=1.5)
        ax.annotate(f"{ys[-1]:.0%}", (xs[-1], ys[-1]), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=TEXT)
    if "page" in get.index:
        ax.axhline(get.loc["page", "recall@5"], color="#8c8c8c", ls="--", lw=1.2)
        ax.text(260, get.loc["page", "recall@5"] + 0.005, f"whole page: {get.loc['page', 'recall@5']:.0%}",
                color=TEXT2, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xticks([256, 512, 1000], ["256", "512", "1,000"])
    ax.minorticks_off()
    pct(ax, "y")
    ax.set_xlabel("Chunk size (characters)")
    ax.set_ylabel("Evidence recall@5")
    ax.set_title("Chunk size matters more than the splitting rule")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT2, loc="lower right")
    save(fig, "04_size_and_overlap")


def heatmap(df, rows, cols, row_labels, col_labels, title, name, note=None):
    data = df.pivot_table(index=rows, columns=cols, values="recall@5")
    order = df.groupby(rows)["recall@5"].mean().sort_values(ascending=False).index
    data = data.loc[order, [c for c in col_labels if c in data.columns]]
    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * data.shape[1], 0.36 * data.shape[0] + 1.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
    im = ax.imshow(data.to_numpy(), cmap=cmap, vmin=max(0, np.nanmin(data.to_numpy()) - 0.05), vmax=1, aspect="auto")
    ax.set_xticks(range(data.shape[1]), [col_labels[c] for c in data.columns], rotation=0, fontsize=9)
    ax.set_yticks(range(data.shape[0]), [row_labels.get(r, r) for r in data.index], fontsize=9)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(data.to_numpy()):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > (im.norm.vmin + 1) / 2 + 0.1 else TEXT)
    ax.xaxis.tick_top()
    ax.set_title(title, pad=28)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, name, note)


def embedder_limit(stats):
    a = stats[stats.experiment == "A"].groupby("strategy").agg(
        pct=("pct_over_embedder_limit", "mean"), med=("median_index_tokens", "mean")).sort_values("med")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    y = np.arange(len(a))
    ax.barh(y, a["pct"] / 100, color=[color(x) for x in a.index], height=0.62)
    ax.set_yticks(y, [f"{s}  (median {m:.0f} tok)" for s, m in zip(a.index, a["med"])], fontsize=8.5)
    for yi, v in zip(y, a["pct"] / 100):
        ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=8.5, color=TEXT)
    pct(ax)
    ax.set_xlim(0, 1.08)
    ax.grid(axis="y", visible=False)
    ax.set_title("Big chunks are cut off by the embedder (MiniLM reads only 256 tokens)")
    ax.set_xlabel("Share of chunks longer than 256 word pieces (the tail is invisible to dense search)")
    save(fig, "07_embedder_truncation")


def tables_chart(path):
    if not path.exists():
        return
    t = pd.read_csv(path)
    labels = {"rows": "One chunk per row\n(current app)", "whole": "Whole table\nin one chunk",
              "none": "No separate table\nchunks"}
    t = t.set_index("table_mode").loc[[m for m in labels if m in set(t.table_mode)]]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(t))
    w = 0.36
    ax.bar(x - w / 2, t["recall@5"], w, color="#257de0", label="Evidence recall@5")
    ax.bar(x + w / 2, t["mrr"], w, color="#f47230", label="MRR")
    for xi, (r, m) in enumerate(zip(t["recall@5"], t["mrr"])):
        ax.text(xi - w / 2, r + 0.01, f"{r:.0%}", ha="center", fontsize=8.5, color=TEXT)
        ax.text(xi + w / 2, m + 0.01, f"{m:.2f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, [labels[m] for m in t.index])
    ax.set_ylim(0, 1.08)
    pct(ax, "y")
    ax.grid(axis="x", visible=False)
    best = t["recall@5"].idxmax()
    ax.set_title("Table questions: keep tables as their own chunks")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT2, loc="upper right")
    save(fig, "08_table_handling", "Table questions only (22), with the experiment A winner as the text chunker.")


def retriever_chart(path):
    if not path.exists():
        return
    r = pd.read_csv(path)
    pivot = r.pivot_table(index="strategy", columns="retriever", values="recall@5")
    pivot = pivot.loc[pivot["hybrid"].sort_values(ascending=False).index]
    modes = [m for m in ("hybrid", "dense", "bm25") if m in pivot.columns]
    names = {"hybrid": "Hybrid (app)", "dense": "Dense only", "bm25": "BM25 only"}
    colors = {"hybrid": "#257de0", "dense": "#f47230", "bm25": "#00b894"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(pivot))
    w = 0.8 / len(modes)
    for i, m in enumerate(modes):
        ax.bar(x + (i - (len(modes) - 1) / 2) * w, pivot[m], w * 0.92, color=colors[m], label=names[m])
    ax.set_xticks(x, pivot.index, fontsize=9)
    pct(ax, "y")
    ax.set_ylim(max(0, pivot.min().min() - 0.1), 1.02)
    ax.grid(axis="x", visible=False)
    ax.set_title("Does the ranking hold with a different retriever?")
    ax.set_ylabel("Evidence recall@5")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT2, ncol=3, loc="upper right")
    save(fig, "09_retriever_check")


def answers_chart(path):
    if not path.exists():
        return
    a = pd.read_csv(path).sort_values("correctness", ascending=False)
    cols = [("correctness", "Correctness"), ("faithfulness", "Faithfulness"), ("answer_relevance", "Answer relevance")]
    colors = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(a))
    w = 0.26
    for i, ((c, label), col) in enumerate(zip(cols, colors)):
        ax.bar(x + (i - 1) * w, a[c], w * 0.92, color=col, label=label)
    for xi, v in zip(x, a["correctness"]):
        ax.text(xi - w, v + 0.01, f"{v:.0%}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, a["strategy"], fontsize=9, rotation=15, ha="right")
    pct(ax, "y")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Answer quality: {a.iloc[0]['strategy']} gives the most correct answers")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT2, ncol=3, loc="upper right")
    save(fig, "10_answer_quality", "LLM judge scores, rescaled to 0-100%. Same generator and prompt for every strategy.")


def main():
    style()
    s = pd.read_csv(RESULTS / "summary_overall.csv")
    ranking(s)
    quality_vs_cost(s)
    equal_budget(s)
    size_sweep(s)
    by_type = pd.read_csv(RESULTS / "summary_by_question_type.csv")
    counts = by_type.groupby("type")["questions"].first() if "questions" in by_type else None
    by_type = by_type[by_type.type != "false_premise"]   # only 1 retrievable false-premise question
    heatmap(by_type, "strategy", "type", {}, {k: v + (f" ({counts[k]})" if counts is not None else "")
                                               for k, v in TYPE_LABELS.items()},
            "Which strategy suits which kind of question (evidence recall@5)", "05_by_question_type",
            "Number of questions in brackets. False-premise and unanswerable questions are scored in the answer step.")
    by_doc = pd.read_csv(RESULTS / "summary_by_document.csv")
    heatmap(by_doc, "strategy", "doc", {}, DOC_LABELS,
            "Results per document (evidence recall@5)", "06_by_document")
    embedder_limit(pd.read_csv(RESULTS / "chunk_stats.csv"))
    tables_chart(RESULTS / "summary_tables_tableqs.csv")
    retriever_chart(RESULTS / "summary_retriever.csv")
    answers_chart(RESULTS / "summary_answers.csv")
    print("Charts written to", OUT)


if __name__ == "__main__":
    main()
