"""Dense + lexical retrieval with neighbouring context for local document collections.

Chunks are prose ("text"), labelled table rows ("table") or figure descriptions ("image").
"""
from collections import Counter, defaultdict
from functools import lru_cache
import math
from pathlib import Path
import re
import uuid

import chromadb
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


chroma_client = chromadb.PersistentClient(path=str(Path(__file__).parent / "chroma_db"))


def build_vector_store(chunks, collection_name="rag_docs"):
    if not chunks:
        raise ValueError("No readable text found in this PDF.")
    collection = chroma_client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"})
    texts = [chunk["text"] for chunk in chunks]
    embeddings = get_model().encode(texts, show_progress_bar=True).tolist()
    metadatas = [{"page": str(c["page"]), "source": c["source"],
                  "type": c.get("type", "text"), "chunk_index": c.get("chunk_index", -1),
                  "image_path": c.get("image_path", ""), "caption": c.get("caption", "")}
                 for c in chunks]
    collection.add(documents=texts, embeddings=embeddings,
                   ids=[str(uuid.uuid4()) for _ in chunks], metadatas=metadatas)
    return collection


STOPWORDS = set("a an the is are was were be been of to in on for from by with and or "
                "what which how why does do it its this that these those as at "
                "can could would should according paper document use used".split())


def tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    words = ["fig" if w in ("figure", "figures") else w for w in words]  # "Fig. 3" == "Figure 3"
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w
            for w in words if w not in STOPWORDS]


def lexical_ranking(query, documents):
    """BM25 gives rare identifiers (e.g. method names) a direct retrieval path."""
    counts = [Counter(tokens(doc)) for doc in documents]
    df = Counter(word for count in counts for word in count)
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / max(1, len(lengths)) or 1
    scores = []
    for i, count in enumerate(counts):
        score = 0.0
        for word in set(tokens(query)):
            freq = count[word]
            if freq:
                idf = math.log(1 + (len(counts) - df[word] + 0.5) / (df[word] + 0.5))
                score += idf * freq * 2.5 / (freq + 1.5 * (0.25 + 0.75 * lengths[i] / average))
        if score:
            scores.append((i, score))
    return [i for i, _ in sorted(scores, key=lambda item: item[1], reverse=True)]


def query_parts(query):
    # Separate explicitly coordinated questions without an extra generation call.
    parts = re.split(r",?\s+and\s+(?=(?:which|what|why|how)\b)", query, flags=re.I)
    # A long premise can obscure the actual topic: retain its noun phrase as
    # an additional search, e.g. "chunk size and overlap" in a recommendation query.
    focus = re.match(r"^(?:what|which)\s+(?:exact\s+)?(.+?)\s+(?:does|do|is|are)\b", query, re.I)
    if focus and len(focus.group(1).split()) >= 3:
        parts.append(focus.group(1))
    return list(dict.fromkeys([query] + [p.strip() for p in parts if len(p.split()) >= 3]))


def retrieve_relevant_chunks(query, collection_name="rag_docs", top_k=8):
    if top_k <= 0:
        return []
    collection = chroma_client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"})
    if not collection.count():
        return []
    corpus = collection.get(include=["documents", "metadatas"])
    ids, documents, metas = corpus["ids"], corpus["documents"], corpus["metadatas"]
    positions = {key: i for i, key in enumerate(ids)}
    queries = query_parts(query)
    limit = min(len(ids), max(30, top_k * 4))
    dense = collection.query(query_embeddings=get_model().encode(queries).tolist(),
                             n_results=limit, include=["distances"])
    fused = defaultdict(float)
    for q, dense_ids in zip(queries, dense["ids"]):
        ranks = [[positions[key] for key in dense_ids], lexical_ranking(q, documents)[:limit]]
        for ranking in ranks:
            for rank, index in enumerate(ranking, 1):
                fused[index] += 1 / (60 + rank)
    ranked = sorted(fused, key=fused.get, reverse=True)
    # Expand text hits with adjacent chunks on the same page. Table rows already
    # carry their own headers and must not be mixed with neighbouring rows.
    neighbours = {(m["source"], m["page"], m.get("chunk_index")): i
                  for i, m in enumerate(metas) if m.get("type") == "text"
                  and m.get("chunk_index", -1) >= 0}
    results, covered = [], set()
    page_counts = Counter()
    kind_counts = Counter()
    for index in ranked:
        if index in covered:
            continue
        meta = metas[index]
        kind = meta.get("type", "text")
        page_key = (meta["source"], meta["page"])
        # Repeated table vocabulary should not fill the entire context budget, and one
        # figure per page is enough context for the generator.
        if page_counts[page_key] >= 2 or (kind != "text" and kind_counts[page_key + (kind,)] >= 1):
            continue
        page_counts[page_key] += 1
        kind_counts[page_key + (kind,)] += 1
        context_indices = [index]
        ordinal = meta.get("chunk_index", -1)
        if meta.get("type") == "text" and ordinal >= 0:
            context_indices = [neighbours[key] for offset in (-1, 0, 1)
                               if (key := (meta["source"], meta["page"], ordinal + offset)) in neighbours]
        covered.update(context_indices)
        results.append({"text": "\n\n".join(documents[i] for i in context_indices),
                        "meta": meta, "score": round(fused[index], 5)})
        if len(results) >= top_k:
            break
    # Sections can continue across a PDF page break. Include the boundary
    # passage as its own source so its page citation remains accurate.
    continuations = []
    for hit in results:
        meta = hit["meta"]
        if meta.get("type") != "text":
            continue
        page_indices = sorted((int(key[2]), value) for key, value in neighbours.items()
                              if key[:2] == (meta["source"], meta["page"]))
        if not page_indices:
            continue
        ordinal = meta.get("chunk_index", -1)
        targets = []
        if ordinal >= page_indices[-1][0] - 1:
            targets.append((str(int(meta["page"]) + 1), 0))
        if ordinal <= 1:
            previous = [(key[2], value) for key, value in neighbours.items()
                        if key[:2] == (meta["source"], str(int(meta["page"]) - 1))]
            if previous:
                targets.append((str(int(meta["page"]) - 1), max(previous)[0]))
        for page_number, chunk_index in targets:
            key = (meta["source"], page_number, chunk_index)
            other = neighbours.get(key)
            if other is not None and other not in covered:
                indices = [neighbours[k] for n in (chunk_index, chunk_index + 1)
                           if (k := (meta["source"], page_number, n)) in neighbours]
                covered.update(indices)
                continuations.append({"text": "\n\n".join(documents[i] for i in indices),
                                      "meta": metas[other], "score": hit["score"]})
        if len(continuations) >= 4:
            break
    return results + continuations[:4]


def clear_collection(collection_name="rag_docs"):
    names = [c.name for c in chroma_client.list_collections()]
    if collection_name in names:
        chroma_client.delete_collection(collection_name)
