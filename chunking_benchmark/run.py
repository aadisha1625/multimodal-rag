"""Retrieval benchmark: every chunking strategy on every document, retriever held fixed.

    python -m chunking_benchmark.run                 # all experiments
    python -m chunking_benchmark.run --docs rag_survey --strategies fixed_512 recursive_512

Experiments
  A  text chunking:   all strategies, tables as one chunk per row, hybrid retrieval
  B  table handling:  the winner of A with tables as rows / whole tables / not separated
  C  retriever check: the top strategies and the app baseline with dense-only and BM25-only
                      retrieval, to see whether the ranking depends on the retriever

Writes to chunking_benchmark/results/: per_question.csv, summary_*.csv, chunk_stats.csv,
contexts/<experiment>__<strategy>.jsonl (top-5 contexts for the answer step) and run_info.json.
"""
import argparse
import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import chunkers, corpus
from .embedder import MAX_TOKENS, EmbeddingCache, backend, count_tokens
from .metrics import evaluate, evidence_integrity
from .retrieval import Index

HERE = corpus.HERE
RESULTS = HERE / "results"
TOP_K = 10            # ranked units kept for metrics
CONTEXT_K = 5         # units handed to the LLM
BUDGET = 1200         # equal-budget comparison, in MiniLM word pieces
BASELINE = "recursive_1000_per_page"


def load_questions(doc_id):
    path = HERE / "questions" / f"{doc_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


_token_cache = {}


def tokens_of(text):
    if text not in _token_cache:
        _token_cache[text] = count_tokens(text)
    return _token_cache[text]


def run_one(doc, questions, qvectors, cache, strategy, table_mode, mode, experiment):
    t0 = time.perf_counter()
    chunks = chunkers.build(doc, strategy, table_mode, cache=cache)
    t_chunk = time.perf_counter() - t0
    before = len(cache.vectors)
    t1 = time.perf_counter()
    index = Index(chunks, cache)
    t_index = time.perf_counter() - t1
    newly_embedded = len(cache.vectors) - before

    index_tokens = [tokens_of(c.index_text) for c in chunks]
    context_tokens = [tokens_of(c.context_text) for c in chunks if c.kind == "text"]
    stats = {
        "experiment": experiment, "doc": doc.doc_id, "strategy": strategy, "table_mode": table_mode,
        "retriever": mode, "chunks": len(chunks),
        "text_chunks": sum(c.kind == "text" for c in chunks),
        "avg_index_tokens": float(np.mean(index_tokens)),
        "median_index_tokens": float(np.median(index_tokens)),
        "p95_index_tokens": float(np.percentile(index_tokens, 95)),
        "avg_context_tokens": float(np.mean(context_tokens)) if context_tokens else 0.0,
        "pct_over_embedder_limit": 100 * float(np.mean([t > MAX_TOKENS for t in index_tokens])),
        "total_index_tokens": int(np.sum(index_tokens)),
        "chunk_seconds": t_chunk, "index_seconds": t_index, "newly_embedded": newly_embedded,
    }

    rows, contexts = [], []
    for q, qv in zip(questions, qvectors):
        results = index.search(q["question"], qv, top_k=TOP_K, mode=mode)
        counts = [tokens_of(r["text"]) for r in results]
        row = {"experiment": experiment, "doc": doc.doc_id, "strategy": strategy,
               "table_mode": table_mode, "retriever": mode, "qid": q["id"], "type": q["type"]}
        if q["evidence"]:
            row.update(evaluate(q, results, counts, budget=BUDGET))
            row["evidence_integrity"] = evidence_integrity(q, chunks)
        row["context_tokens@5"] = float(sum(counts[:CONTEXT_K]))
        rows.append(row)
        contexts.append({"qid": q["id"], "doc": doc.doc_id, "question": q["question"],
                         "contexts": [{"text": r["text"], "pages": r["pages"], "kind": r["kind"]}
                                      for r in results[:CONTEXT_K]]})
    return stats, rows, contexts


def summarize(df, by):
    answerable = df[df["hit@5"].notna()]
    metric_cols = ["hit@1", "hit@3", "hit@5", "mrr", "recall@1", "recall@3", "recall@5", "recall@10",
                   f"recall@{BUDGET}tok", "page_recall@5", "precision@5", "evidence_integrity"]
    out = answerable.groupby(by)[metric_cols].mean()
    out["context_tokens@5"] = df.groupby(by)["context_tokens@5"].mean()
    out["questions"] = answerable.groupby(by)["qid"].count()
    return out.reset_index()


def bootstrap_ci(df, strategy_col="strategy", metric="recall@5", n=1000, seed=0):
    """95% CI per strategy, resampling questions (paired: same resample for all strategies)."""
    rng = np.random.default_rng(seed)
    pivot = df.pivot_table(index=["doc", "qid"], columns=strategy_col, values=metric)
    values = pivot.to_numpy()
    samples = np.stack([values[rng.integers(0, len(values), len(values))].mean(axis=0) for _ in range(n)])
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame({strategy_col: pivot.columns, f"{metric}_ci_low": lo, f"{metric}_ci_high": hi})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", nargs="*")
    parser.add_argument("--strategies", nargs="*")
    parser.add_argument("--skip-b", action="store_true")
    parser.add_argument("--skip-c", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "contexts").mkdir(exist_ok=True)
    entries = [e for e in corpus.available() if not args.docs or e["id"] in args.docs]
    strategies = args.strategies or list(chunkers.STRATEGIES)
    print(f"Embedder: {backend().name}; documents: {[e['id'] for e in entries]}")

    loaded = []
    for e in entries:
        doc = corpus.load(e)
        questions = load_questions(e["id"])
        cache = EmbeddingCache(e["id"])
        qvectors = cache.encode([q["question"] for q in questions])
        loaded.append((doc, questions, qvectors, cache))

    all_stats, all_rows, contexts = [], [], {}

    def run(experiment, strategy, table_mode, mode):
        for doc, questions, qvectors, cache in loaded:
            stats, rows, ctx = run_one(doc, questions, qvectors, cache, strategy, table_mode, mode, experiment)
            all_stats.append(stats)
            all_rows.extend(rows)
            contexts.setdefault(f"{experiment}__{strategy}__{table_mode}__{mode}", []).extend(ctx)
            cache.save()
            print(f"  [{experiment}] {doc.doc_id:26s} {strategy:24s} {table_mode:5s} {mode:6s} "
                  f"chunks={stats['chunks']:5d} index={stats['index_seconds']:6.1f}s "
                  f"recall@5={np.nanmean([r.get('recall@5', np.nan) for r in rows]):.3f}", flush=True)

    print("Experiment A: text chunking")
    for s in strategies:
        run("A", s, "rows", "hybrid")
    df = pd.DataFrame(all_rows)
    summary_a = summarize(df[df.experiment == "A"], ["strategy"]).sort_values("recall@5", ascending=False)
    winner = summary_a.iloc[0]["strategy"]
    top = list(summary_a["strategy"][:3])

    if not args.skip_b:
        print(f"Experiment B: table handling with {winner}")
        for mode in chunkers.TABLE_MODES:
            run("B", winner, mode, "hybrid")
    if not args.skip_c:
        check = list(dict.fromkeys(top + ([BASELINE] if BASELINE in strategies else [])))
        print(f"Experiment C: retriever sensitivity for {check}")
        for s in check:
            for mode in ("dense", "bm25"):
                run("C", s, "rows", mode)

    df = pd.DataFrame(all_rows)
    stats = pd.DataFrame(all_stats)
    df.to_csv(RESULTS / "per_question.csv", index=False)
    stats.to_csv(RESULTS / "chunk_stats.csv", index=False)

    a = df[df.experiment == "A"]
    overall = summarize(a, ["strategy"])
    overall = overall.merge(bootstrap_ci(a[a["hit@5"].notna()]), on="strategy")
    cost = stats[stats.experiment == "A"].groupby("strategy").agg(
        chunks=("chunks", "sum"), avg_index_tokens=("avg_index_tokens", "mean"),
        avg_context_tokens=("avg_context_tokens", "mean"),
        pct_over_embedder_limit=("pct_over_embedder_limit", "mean"),
        total_index_tokens=("total_index_tokens", "sum"), index_seconds=("index_seconds", "sum")).reset_index()
    overall = overall.merge(cost, on="strategy")
    overall.insert(1, "family", overall["strategy"].map(lambda s: chunkers.STRATEGIES[s][0]))
    overall.insert(2, "settings", overall["strategy"].map(lambda s: chunkers.STRATEGIES[s][1]))
    overall.sort_values("recall@5", ascending=False).to_csv(RESULTS / "summary_overall.csv", index=False)
    summarize(a, ["doc", "strategy"]).to_csv(RESULTS / "summary_by_document.csv", index=False)
    summarize(a, ["type", "strategy"]).to_csv(RESULTS / "summary_by_question_type.csv", index=False)
    if not args.skip_b:
        summarize(df[df.experiment == "B"], ["table_mode"]).to_csv(RESULTS / "summary_tables_all.csv", index=False)
        b = df[(df.experiment == "B") & (df.type == "table")]
        summarize(b, ["table_mode"]).to_csv(RESULTS / "summary_tables_tableqs.csv", index=False)
    if not args.skip_c:
        c = pd.concat([a[a.strategy.isin(df[df.experiment == "C"].strategy.unique())], df[df.experiment == "C"]])
        summarize(c, ["strategy", "retriever"]).to_csv(RESULTS / "summary_retriever.csv", index=False)

    for key, items in contexts.items():
        with open(RESULTS / "contexts" / f"{key}.jsonl", "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    info = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "embedder": backend().name,
            "python": platform.python_version(), "machine": platform.platform(),
            "top_k": TOP_K, "context_k": CONTEXT_K, "budget_tokens": BUDGET, "winner_A": winner,
            "documents": [e["id"] for e in entries], "questions": int(len(a.qid.unique()) and
                                                                      a.groupby("doc").qid.nunique().sum())}
    (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Winner by evidence recall@5: {winner}")


if __name__ == "__main__":
    main()
