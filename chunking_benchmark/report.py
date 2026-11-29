"""Build results/REPORT.md and results/chunking_results.xlsx from the benchmark outputs.

    python -m chunking_benchmark.report

Re-run after generate.py so the answer-quality section and the Answers sheet are filled in.
"""
import json

import pandas as pd

from . import chunkers, corpus
from .run import BASELINE, BUDGET, RESULTS, load_questions

DOC_SHORT = {"rag_survey": "RAG survey", "tracemonkey_paper": "TraceMonkey paper",
             "f1_financial_regulations": "F1 regulations", "uber_10q_q1_2022": "Uber 10-Q",
             "climate_change_notes": "Climate notes"}


def pct(v):
    return "" if pd.isna(v) else f"{v:.0%}"


def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    head = "| " + " | ".join(label for _, label in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c, _ in cols:
            v = r[c]
            cells.append(fmt[c](v) if c in fmt else (f"{v:.2f}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def documents_table():
    rows = []
    for e in corpus.available():
        doc = corpus.load(e)
        qs = load_questions(e["id"])
        rows.append({"id": e["id"], "title": e["title"], "category": e["category"], "pages": len(doc.pages),
                     "characters": len(doc.text), "table_rows": sum(len(t) for p in doc.pages for t in p.tables),
                     "questions": len(qs), "source": e["source"]})
    return pd.DataFrame(rows)


def questions_table():
    rows = []
    for e in corpus.available():
        for q in load_questions(e["id"]):
            rows.append({"doc": e["id"], "id": q["id"], "type": q["type"], "question": q["question"],
                         "expected_answer": q["answer"], "evidence_phrases": " || ".join(q["evidence"]),
                         "gold_pages": ", ".join(map(str, q["pages"]))})
    return pd.DataFrame(rows)


def paired_vs_baseline(per_q, order, resamples=5000, seed=0):
    import numpy as np
    a = per_q[per_q.experiment == "A"].pivot_table(index="qid", columns="strategy", values="recall@5")
    idx = np.random.default_rng(seed).integers(0, len(a), (resamples, len(a)))
    rows = []
    for s in order:
        if s == BASELINE:
            continue
        d = (a[s] - a[BASELINE]).values
        low, high = np.percentile(d[idx].mean(1), [2.5, 97.5])
        verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
        rows.append({"strategy": s, "diff": d.mean(), "ci_low": low, "ci_high": high,
                     "ci": f"{low * 100:+.1f} to {high * 100:+.1f}", "wins": int((d > 0).sum()),
                     "losses": int((d < 0).sum()), "verdict": verdict})
    return pd.DataFrame(rows)


def main():
    overall = pd.read_csv(RESULTS / "summary_overall.csv").sort_values("recall@5", ascending=False)
    by_doc = pd.read_csv(RESULTS / "summary_by_document.csv")
    by_type = pd.read_csv(RESULTS / "summary_by_question_type.csv")
    stats = pd.read_csv(RESULTS / "chunk_stats.csv")
    per_q = pd.read_csv(RESULTS / "per_question.csv")
    info = json.loads((RESULTS / "run_info.json").read_text())
    docs = documents_table()
    questions = questions_table()
    answers_path = RESULTS / "summary_answers.csv"
    answers = pd.read_csv(answers_path) if answers_path.exists() else None

    best = overall.iloc[0]
    base = overall.set_index("strategy").loc[BASELINE]
    budget_col = f"recall@{BUDGET}tok"
    lines = [
        "# Chunking strategy benchmark: results",
        "",
        f"Generated from the benchmark run of {info['date'][:10]} (embedder: {info['embedder']}). "
        f"{len(docs)} documents, {len(questions)} questions, {len(overall)} chunking strategies. "
        "Only the chunker changes between runs; the retriever (MiniLM + BM25, reciprocal rank fusion, "
        "top 5) and the answer model are fixed.",
        "",
        "## Headline",
        "",
        f"- Best evidence recall@5: **{best.strategy}** ({best.settings}) with **{pct(best['recall@5'])}** "
        f"(95% CI {pct(best['recall@5_ci_low'])} to {pct(best['recall@5_ci_high'])}), "
        f"MRR {best.mrr:.2f}, {best['context_tokens@5']:.0f} context tokens per question.",
        f"- Current app setting ({BASELINE}): {pct(base['recall@5'])} recall@5, MRR {base.mrr:.2f}, "
        f"{base['context_tokens@5']:.0f} context tokens.",
        f"- Best at an equal {BUDGET:,}-token budget: **{overall.sort_values(budget_col).iloc[-1].strategy}** "
        f"({pct(overall[budget_col].max())}).",
        "",
        "## Documents",
        "",
        md_table(docs, [("title", "Document"), ("category", "Type"), ("pages", "Pages"),
                        ("characters", "Characters"), ("table_rows", "Table rows found"),
                        ("questions", "Questions")], {"characters": lambda v: f"{v:,}"}),
        "",
        "Sources: " + "; ".join(f"[{r.id}]({r.source})" for r in docs.itertuples()),
        "",
        "## Question set",
        "",
        md_table(questions.groupby(["doc", "type"]).size().unstack(fill_value=0).reset_index()
                 .rename(columns={"doc": "Document"}),
                 [(c, c) for c in ["Document"] + sorted(questions.type.unique())]),
        "",
        "Every evidence phrase was checked to occur verbatim on its gold pages (`python -m chunking_benchmark.validate`). "
        "Unanswerable questions have no evidence and are scored only in the answer step.",
        "",
        "## Overall results (experiment A, all documents)",
        "",
        md_table(overall, [("strategy", "Strategy"), ("family", "Family"), ("settings", "Settings"),
                           ("hit@5", "Hit@5"), ("mrr", "MRR"), ("recall@5", "Recall@5"),
                           (budget_col, f"Recall @{BUDGET} tok"), ("page_recall@5", "Page recall@5"),
                           ("precision@5", "Precision@5"), ("evidence_integrity", "Evidence intact"),
                           ("context_tokens@5", "Context tokens"), ("chunks", "Chunks"),
                           ("pct_over_embedder_limit", "% > 256 tok"), ("total_index_tokens", "Indexed tokens")],
                 {c: pct for c in ["hit@5", "recall@5", budget_col, "page_recall@5", "precision@5", "evidence_integrity"]}
                 | {"context_tokens@5": lambda v: f"{v:,.0f}", "chunks": lambda v: f"{v:,}",
                    "pct_over_embedder_limit": lambda v: f"{v:.0f}%", "total_index_tokens": lambda v: f"{v:,.0f}"}),
        "",
        "## Charts",
        "",
    ]
    for png in sorted((RESULTS / "charts").glob("*.png")):
        lines += [f"![{png.stem}](charts/{png.name})", ""]

    paired = paired_vs_baseline(per_q, overall.strategy)
    lines += ["## Is the difference real? (paired comparison with the current app setting)", "",
              f"Each strategy minus {BASELINE} on the same {per_q[per_q.experiment == 'A'].qid.nunique()} "
              "answerable questions. The interval is a 95% paired bootstrap (5,000 resamples); if it excludes 0 "
              "the difference is unlikely to be luck. Wins/losses count questions where recall@5 went up/down.", "",
              md_table(paired, [("strategy", "Strategy"), ("diff", "Recall@5 difference"), ("ci", "95% interval"),
                                ("wins", "Questions better"), ("losses", "Questions worse"), ("verdict", "Verdict")],
                       {"diff": lambda v: f"{v * 100:+.1f} pts", "wins": lambda v: str(int(v)),
                        "losses": lambda v: str(int(v))}), ""]
    paired.to_csv(RESULTS / "summary_paired_vs_baseline.csv", index=False)

    lines += ["## Results per document", ""]
    for doc_id in docs.id:
        d = by_doc[by_doc.doc == doc_id].sort_values("recall@5", ascending=False)
        s = stats[(stats.experiment == "A") & (stats.doc == doc_id)].set_index("strategy")
        d = d.assign(chunks=d.strategy.map(s["chunks"]), avg_tokens=d.strategy.map(s["avg_index_tokens"]))
        lines += [f"### {docs.set_index('id').loc[doc_id, 'title']}", "",
                  f"Winner: **{d.iloc[0].strategy}** ({pct(d.iloc[0]['recall@5'])} recall@5); "
                  f"current app setting: {pct(d.set_index('strategy').loc[BASELINE, 'recall@5'])}.", "",
                  md_table(d, [("strategy", "Strategy"), ("recall@5", "Recall@5"), ("hit@5", "Hit@5"),
                               ("mrr", "MRR"), (budget_col, f"@{BUDGET} tok"), ("evidence_integrity", "Evidence intact"),
                               ("chunks", "Chunks"), ("avg_tokens", "Avg tokens")],
                           {c: pct for c in ["recall@5", "hit@5", budget_col, "evidence_integrity"]}
                           | {"avg_tokens": lambda v: f"{v:.0f}"}), ""]

    lines += ["## Results by question type", "",
              md_table(by_type.pivot_table(index="strategy", columns="type", values="recall@5")
                       .reindex(overall.strategy).reset_index(),
                       [("strategy", "Strategy")] + [(t, t) for t in sorted(by_type.type.unique())],
                       {t: pct for t in by_type.type.unique()}), ""]

    for name, title in [("summary_tables_tableqs.csv", f"Table handling (experiment B, table questions, text chunker {info['winner_A']})"),
                        ("summary_retriever.csv", "Retriever sensitivity (experiment C)")]:
        path = RESULTS / name
        if path.exists():
            t = pd.read_csv(path)
            cols = [c for c in ["strategy", "table_mode", "retriever"] if c in t.columns]
            lines += [f"## {title}", "",
                      md_table(t, [(c, c) for c in cols] + [("recall@5", "Recall@5"), ("hit@5", "Hit@5"), ("mrr", "MRR")],
                               {"recall@5": pct, "hit@5": pct}), ""]

    lines += ["## Answer quality (LLM-generated answers, judged)", ""]
    if answers is None:
        lines += ["Not run yet. On your laptop run `python -m chunking_benchmark.generate`, then this report again.", ""]
    else:
        lines += [md_table(answers, [("strategy", "Strategy"), ("answers", "Answers"), ("correctness", "Correctness"),
                                     ("faithfulness", "Faithfulness"), ("answer_relevance", "Relevance"),
                                     ("refusal_accuracy", "Refusal accuracy"), ("false_refusals", "False refusals")],
                           {c: pct for c in ["correctness", "faithfulness", "answer_relevance", "refusal_accuracy", "false_refusals"]}
                           | {"answers": lambda v: str(int(v))}), ""]

    lines += ["## Appendix: all questions and expected answers", ""]
    for doc_id in docs.id:
        lines += [f"### {DOC_SHORT.get(doc_id, doc_id)}", ""]
        q = questions[questions.doc == doc_id]
        lines += [md_table(q, [("id", "ID"), ("type", "Type"), ("question", "Question"),
                               ("expected_answer", "Expected answer"), ("gold_pages", "Pages")]), ""]
    (RESULTS / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    with pd.ExcelWriter(RESULTS / "chunking_results.xlsx") as xl:
        docs.to_excel(xl, sheet_name="Documents", index=False)
        questions.to_excel(xl, sheet_name="Questions", index=False)
        overall.to_excel(xl, sheet_name="Overall ranking", index=False)
        by_doc.pivot_table(index="strategy", columns="doc", values="recall@5").reindex(overall.strategy) \
            .to_excel(xl, sheet_name="Recall@5 by document")
        by_doc.to_excel(xl, sheet_name="By document (all)", index=False)
        by_type.to_excel(xl, sheet_name="By question type", index=False)
        stats.to_excel(xl, sheet_name="Chunk statistics", index=False)
        paired.to_excel(xl, sheet_name="Paired vs app setting", index=False)
        per_q.to_excel(xl, sheet_name="Per question retrieval", index=False)
        for name in ["summary_tables_tableqs.csv", "summary_tables_all.csv", "summary_retriever.csv"]:
            if (RESULTS / name).exists():
                pd.read_csv(RESULTS / name).to_excel(xl, sheet_name=name[8:-4][:31], index=False)
        if answers is not None:
            answers.to_excel(xl, sheet_name="Answer quality", index=False)
            pd.read_csv(RESULTS / "answers.csv").to_excel(xl, sheet_name="Generated answers", index=False)
    print("Wrote", RESULTS / "REPORT.md", "and", RESULTS / "chunking_results.xlsx")


if __name__ == "__main__":
    main()
