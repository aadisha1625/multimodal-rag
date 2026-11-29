"""The frozen retriever: identical for every chunking strategy.

Dense search (all-MiniLM-L6-v2, cosine) and BM25 are fused with reciprocal rank fusion
(k = 60), as in the app's retriever.py. The app's neighbour expansion and page-continuation
passages are deliberately left out: they enlarge every chunk and would hide the effect of
the chunker. The BM25 scoring and tokeniser below mirror retriever.py exactly (copied rather
than imported, because importing retriever.py opens the app's persistent Chroma database).
"""
from collections import Counter
import math
import re

import numpy as np

STOPWORDS = set("a an the is are was were be been of to in on for from by with and or "
                "what which how why does do it its this that these those as at "
                "can could would should according paper document use used".split())


def tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    words = ["fig" if w in ("figure", "figures") else w for w in words]
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w
            for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, documents):
        self.counts = [Counter(tokens(d)) for d in documents]
        self.df = Counter(w for c in self.counts for w in c)
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg = (sum(self.lengths) / max(1, len(self.lengths))) or 1
        self.n = len(self.counts)

    def rank(self, query):
        terms = set(tokens(query))
        scores = []
        for i, count in enumerate(self.counts):
            score = 0.0
            for w in terms:
                f = count[w]
                if f:
                    idf = math.log(1 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    score += idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * self.lengths[i] / self.avg))
            if score:
                scores.append((i, score))
        return [i for i, _ in sorted(scores, key=lambda x: -x[1])]


class Index:
    def __init__(self, chunks, cache):
        self.chunks = chunks
        self.vectors = cache.encode([c.index_text for c in chunks])
        self.bm25 = BM25([c.index_text for c in chunks])

    def search(self, query, query_vector, top_k=10, depth=50, mode="hybrid"):
        """Return up to top_k retrieved units (dicts) after parent de-duplication."""
        limit = min(len(self.chunks), depth)
        fused = Counter()
        if mode in ("hybrid", "dense"):
            dense = np.argsort(-(self.vectors @ query_vector))[:limit]
            for rank, i in enumerate(dense, 1):
                fused[int(i)] += 1 / (60 + rank)
        if mode in ("hybrid", "bm25"):
            for rank, i in enumerate(self.bm25.rank(query)[:limit], 1):
                fused[i] += 1 / (60 + rank)
        results, seen = [], set()
        for i, _ in fused.most_common():
            c = self.chunks[i]
            key = c.group or i
            if key in seen:
                continue
            seen.add(key)
            results.append({"text": c.context_text, "pages": c.pages, "kind": c.kind,
                            "matched": c.index_text if c.index_text != c.context_text else ""})
            if len(results) >= top_k:
                break
        return results
