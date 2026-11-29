"""Chunk-size-independent retrieval metrics.

Ground truth per question = evidence phrases (copied word for word from the PDF) plus the
pages they sit on. A retrieved unit is RELEVANT when it covers a gold page AND contains at
least one evidence phrase. Matching ignores case, punctuation and spacing, so it works the
same for a 256-character chunk and a whole page.
"""
import re
import unicodedata

import numpy as np


def norm(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return " " + re.sub(r"[^a-z0-9]+", " ", text).strip() + " "


def contains(text_norm, phrase):
    return norm(phrase) in text_norm


def evaluate(question, results, token_counts, budget=1200, ks=(1, 3, 5, 10)):
    """Metrics for one question. `results` are ranked units; token_counts[i] = tokens of unit i."""
    gold = set(question["pages"])
    phrases = question["evidence"]
    texts = [norm(r["text"]) for r in results]
    on_gold = [bool(gold & set(r["pages"])) for r in results]
    found = [[on_gold[i] and contains(texts[i], p) for p in phrases] for i in range(len(results))]
    relevant = [any(f) for f in found]

    out = {}
    first = next((i for i, r in enumerate(relevant) if r), None)
    out["mrr"] = 0.0 if first is None else 1 / (first + 1)
    for k in ks:
        top = range(min(k, len(results)))
        out[f"hit@{k}"] = float(any(relevant[i] for i in top))
        covered = [any(found[i][j] for i in top) for j in range(len(phrases))]
        out[f"recall@{k}"] = float(np.mean(covered)) if phrases else 0.0
        pages = {p for i in top for p in results[i]["pages"]}
        out[f"page_recall@{k}"] = len(gold & pages) / len(gold) if gold else 0.0
        out[f"precision@{k}"] = float(np.mean([relevant[i] for i in top])) if len(top) else 0.0
    out["context_tokens@5"] = float(sum(token_counts[:5]))

    # Equal token budget: take ranked units until `budget` tokens; cut the last one to fit.
    used, budget_text = 0, []
    for i, r in enumerate(results):
        if used >= budget:
            break
        n = token_counts[i]
        if used + n <= budget:
            budget_text.append((i, r["text"]))
            used += n
        else:
            keep = int(len(r["text"]) * (budget - used) / max(n, 1))
            budget_text.append((i, r["text"][:keep]))
            used = budget
    covered = [any(on_gold[i] and contains(norm(t), p) for i, t in budget_text) for p in phrases]
    out[f"recall@{budget}tok"] = float(np.mean(covered)) if phrases else 0.0
    return out


def evidence_integrity(question, chunks):
    """Share of the question's evidence phrases that sit whole inside at least one chunk
    (on a gold page). A low value means the chunker cuts facts in half."""
    gold = set(question["pages"])
    texts = [norm(c.context_text) for c in chunks if gold & set(c.pages)]
    if not question["evidence"]:
        return None
    return float(np.mean([any(contains(t, p) for t in texts) for p in question["evidence"]]))
