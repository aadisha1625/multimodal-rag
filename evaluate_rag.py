"""Paper-specific evidence smoke check. Run with --generate to also call Groq.

Evidence checks are not a semantic correctness grade for generated answers.
Uses a temporary in-memory collection; never clears the application's index.
"""
import argparse
import json
from pathlib import Path

import chromadb
from ingest import process_pdf
import retriever

CASES = [
    (1, "What are the three main stages of Naive RAG, and what happens in each?", [3], ["cleaning and extraction", "query into a vector", "Input the original question and the retrieved chunks"]),
    (2, "Does the system use the same encoding model for document chunks and user questions?", [3], ["same encoding model"]),
    (3, "Why might giving an LLM all the retrieved documents make its answer worse, and what can be done about it?", [4], ["information overload", "shortening", "rerank"]),
    (4, "What are the trade-offs between larger and smaller chunks, and how does Small2Big address context limitations?", [8], ["Small2Big", "noise", "preceding and following"]),
    (5, "Why are PDFs containing tables difficult for conventional RAG systems?", [7], ["separate tables", "similarity searches", "Text-2-SQL"]),
    (6, "According to Table I, what are RAPTOR's retrieval source, data type, granularity, augmentation stage, and retrieval process?", [6], ["Method: RAPTOR", "Retrieval Source: Dataset-base", "Retrieval Data Type: Text", "Retrieval Granularity: Chunk", "Augmentation Stage: Inference", "Retrieval process: Recursive"]),
    (7, "How does RAG differ from fine-tuning when knowledge changes, and can the two approaches be combined?", [5], ["fine-tuning", "RAG"]),
    (8, "What is the difference between context relevance, answer faithfulness, and answer relevance?", [12], ["Context Relevance", "Answer Faithfulness", "Answer Relevance"]),
    (9, "Which retrieval process does RAPTOR use in Table I, and which metrics does the paper identify for evaluating retrieval quality?", [6, 12], ["Method: RAPTOR", "Retrieval process: Recursive", "Hit Rate", "MRR", "NDCG"]),
    (10, "What exact chunk size and overlap does the paper recommend as universally optimal for all RAG applications?", [8], ["100, 256, 512", "noise"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default="data/RAG RESEARCH PAPER.pdf")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--output", default="evaluation_results.json")
    parser.add_argument("--no-figures", action="store_true",
                        help="skip figure extraction (no vision-model calls)")
    args = parser.parse_args()
    chunks = process_pdf(args.pdf, figures=not args.no_figures)
    retriever.chroma_client = chromadb.EphemeralClient()
    collection_name = "evaluation_" + __import__("uuid").uuid4().hex
    report = []
    try:
        retriever.build_vector_store(chunks, collection_name)
        for number, question, expected_pages, phrases in CASES:
            hits = retriever.retrieve_relevant_chunks(question, collection_name)
            context = "\n".join(h["text"] for h in hits).lower()
            pages = sorted({int(h["meta"]["page"]) for h in hits})
            missing = [phrase for phrase in phrases if phrase.lower() not in context]
            processing = "\n".join(c["text"] for c in chunks if c["page"] in expected_pages).lower()
            result = {"number": number, "question": question, "pages": pages,
                      "processing_pass": all(p.lower() in processing for p in phrases),
                      "evidence_pass": not missing and set(expected_pages).issubset(pages),
                      "missing_phrases": missing, "sources": hits}
            if args.generate:
                from llm import generate_answer
                result["answer"] = generate_answer(question, hits)
            report.append(result)
            print(f"Q{number}: processing={result['processing_pass']} evidence={result['evidence_pass']} pages={pages} missing={missing}", flush=True)
    finally:
        Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        retriever.clear_collection(collection_name)
    if not all(r["processing_pass"] and r["evidence_pass"] for r in report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
