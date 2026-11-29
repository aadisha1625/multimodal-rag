"""Every chunking strategy in the benchmark, behind one interface.

A strategy takes a Document and returns a list of Chunk objects:
  index_text   - the text that is embedded and searched (BM25 + dense)
  context_text - the text handed to the LLM when the chunk is retrieved (usually the same;
                 bigger for the hierarchical strategies)
  group        - chunks sharing a group return the same context once (parent-child)
  pages        - PDF pages the context covers, used for citations and page metrics

Text strategies chunk the whole document as one string, so chunks may cross page breaks,
except `recursive_1000_per_page`, which reproduces the app's current per-page splitting.
Table rows are added separately (see TABLE_MODES) so every text strategy gets identical
table handling in the main experiment.
"""
from dataclasses import dataclass, field
import re

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .embedder import backend


@dataclass
class Chunk:
    index_text: str
    context_text: str
    pages: list
    kind: str = "text"            # text | table
    group: str | None = None
    start: int = -1
    end: int = -1
    meta: dict = field(default_factory=dict)


# ---- helpers ------------------------------------------------------------------

def _span_chunk(doc, start, end, prefix="", group=None):
    text = doc.text[start:end].strip()
    if not text:
        return None
    lead = len(doc.text[start:end]) - len(doc.text[start:end].lstrip())
    start += lead
    end = start + len(text)
    return Chunk(prefix + text, text, doc.pages_for_span(start, end), "text", group, start, end)


def _recursive_spans(text, size, overlap, base=0):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                              add_start_index=True)
    out = []
    for d in splitter.create_documents([text]):
        s = base + d.metadata["start_index"]
        out.append((s, s + len(d.page_content)))
    return out


ABBREVIATIONS = {"e.g", "i.e", "et al", "fig", "figs", "no", "inc", "vs", "etc", "eq", "sec",
                 "art", "approx", "dr", "mr", "mrs", "ms", "st", "u.s", "co", "corp", "ltd",
                 "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])|\n\n")


def sentence_spans(text):
    """(start, end) of each sentence. Paragraph breaks always end a sentence."""
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):
        if m.group(0) != "\n\n":
            before = text[max(start, m.start() - 12):m.start()].rstrip(".!?\"')] ").lower()
            word = re.split(r"[\s(]", before)[-1] if before else ""
            if word in ABBREVIATIONS or re.fullmatch(r"[a-z]", word):
                continue
        end = m.start() + (len(m.group(0).rstrip()) if m.group(0) != "\n\n" else 0)
        if text[start:end].strip():
            spans.append((start, end))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    # trim whitespace
    return [(s + len(text[s:e]) - len(text[s:e].lstrip()), e - (len(text[s:e]) - len(text[s:e].rstrip())))
            for s, e in spans]


# ---- text strategies ---------------------------------------------------------

def fixed(doc, size, overlap=0):
    step = size - overlap
    return [c for s in range(0, len(doc.text), step)
            if (c := _span_chunk(doc, s, min(s + size, len(doc.text))))]


def recursive(doc, size, overlap):
    return [c for s, e in _recursive_spans(doc.text, size, overlap) if (c := _span_chunk(doc, s, e))]


def recursive_per_page(doc, size, overlap):
    chunks = []
    for i, page in enumerate(doc.pages):
        base = doc.page_starts[i]
        chunks += [c for s, e in _recursive_spans(page.text, size, overlap, base)
                   if (c := _span_chunk(doc, s, e))]
    return chunks


def token(doc, size, overlap):
    offsets = backend().offsets(doc.text)
    step, chunks = size - overlap, []
    for i in range(0, len(offsets), step):
        window = offsets[i:i + size]
        if c := _span_chunk(doc, window[0][0], window[-1][1]):
            chunks.append(c)
        if i + size >= len(offsets):
            break
    return chunks


def sentence_groups(doc, n, overlap=1):
    spans = sentence_spans(doc.text)
    step, chunks = n - overlap, []
    for i in range(0, len(spans), step):
        group = spans[i:i + n]
        if c := _span_chunk(doc, group[0][0], group[-1][1]):
            chunks.append(c)
        if i + n >= len(spans):
            break
    return chunks


def sliding_window(doc, window, step):
    return fixed(doc, window, window - step)


def paragraph(doc, target=800, hard_max=1500):
    """Merge consecutive PDF text blocks up to `target` characters; split blocks over `hard_max`."""
    chunks, cur_start, cur_end = [], None, None
    blocks = [span for spans in doc.block_spans for span in spans]
    for s, e in blocks:
        if e - s > hard_max:
            if cur_start is not None:
                chunks.append(_span_chunk(doc, cur_start, cur_end))
                cur_start = None
            chunks += [_span_chunk(doc, a, b) for a, b in _recursive_spans(doc.text[s:e], 1000, 150, s)]
            continue
        if cur_start is not None and e - cur_start > target:
            chunks.append(_span_chunk(doc, cur_start, cur_end))
            cur_start = None
        if cur_start is None:
            cur_start = s
        cur_end = e
    if cur_start is not None:
        chunks.append(_span_chunk(doc, cur_start, cur_end))
    return [c for c in chunks if c]


def _sections(doc, min_chars=300):
    """(start, end, heading) for each section; tiny sections merge into the next one."""
    heads = [(s, h) for s, h in doc.headings()]
    if not heads or heads[0][0] > 0:
        heads.insert(0, (0, doc.title))
    raw = [(s, heads[i + 1][0] if i + 1 < len(heads) else len(doc.text), h)
           for i, (s, h) in enumerate(heads)]
    merged = []
    for s, e, h in raw:
        if merged and merged[-1][1] - merged[-1][0] < min_chars:
            ps, _, ph = merged.pop()
            merged.append((ps, e, ph if len(ph) > 3 else h))
        else:
            merged.append((s, e, h))
    return merged


def section(doc, size=1000, overlap=180):
    chunks = []
    for s, e, _ in _sections(doc):
        chunks += [c for a, b in _recursive_spans(doc.text[s:e], size, overlap, s)
                   if (c := _span_chunk(doc, a, b))]
    return chunks


def recursive_with_headers(doc, size=512, overlap=100):
    """Recursive chunks with "Document: ... | Section: ..." prepended before embedding."""
    sections = _sections(doc)
    starts = [s for s, _, _ in sections]
    chunks = []
    for c in recursive(doc, size, overlap):
        i = max(0, int(np.searchsorted(starts, c.start, side="right")) - 1)
        c.index_text = f"Document: {doc.title} | Section: {sections[i][2][:80]}\n{c.context_text}"
        chunks.append(c)
    return chunks


def semantic(doc, percentile, min_chars=200, max_chars=1500, cache=None):
    """Start a new chunk where the embedding distance between adjacent sentences is in
    the top (100 - percentile)% for this document."""
    spans = sentence_spans(doc.text)
    texts = [doc.text[s:e] for s, e in spans]
    vectors = cache.encode(texts) if cache else backend().encode(texts)
    distance = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = np.percentile(distance, percentile)
    chunks, start = [], 0
    for i in range(len(spans)):
        size = spans[i][1] - spans[start][0]
        is_break = i == len(spans) - 1 or distance[i] >= threshold
        if (is_break and size >= min_chars) or size >= max_chars or i == len(spans) - 1:
            s, e = spans[start][0], spans[i][1]
            if e - s > max_chars * 1.5:   # one huge "sentence" (e.g. a table dump)
                chunks += [c for a, b in _recursive_spans(doc.text[s:e], max_chars, 0, s)
                           if (c := _span_chunk(doc, a, b))]
            elif c := _span_chunk(doc, s, e):
                chunks.append(c)
            start = i + 1
    return chunks


def small_to_big(doc, child=256, parent=1500):
    """Index small children; return their parent (the paper's "Small2Big")."""
    chunks = []
    for p_index, (ps, pe) in enumerate(_recursive_spans(doc.text, parent, 0)):
        parent_chunk = _span_chunk(doc, ps, pe)
        if not parent_chunk:
            continue
        for cs, ce in _recursive_spans(doc.text[ps:pe], child, 0, ps):
            text = doc.text[cs:ce].strip()
            if text:
                chunks.append(Chunk(text, parent_chunk.context_text, parent_chunk.pages, "text",
                                    f"p{p_index}", parent_chunk.start, parent_chunk.end))
    return chunks


def sentence_window(doc, radius=2):
    """Index single sentences; return the sentence with `radius` neighbours on each side."""
    spans = sentence_spans(doc.text)
    chunks = []
    for i, (s, e) in enumerate(spans):
        ws, we = spans[max(0, i - radius)][0], spans[min(len(spans) - 1, i + radius)][1]
        window = _span_chunk(doc, ws, we)
        text = doc.text[s:e].strip()
        if window and text:
            chunks.append(Chunk(text, window.context_text, window.pages, "text",
                                f"w{max(0, i - radius)}-{min(len(spans) - 1, i + radius)}", ws, we))
    return chunks


def page_level(doc):
    return [c for i in range(len(doc.pages))
            if (c := _span_chunk(doc, doc.page_starts[i], doc.page_starts[i] + len(doc.pages[i].text)))]


# ---- tables ------------------------------------------------------------------

def table_chunks(doc, mode):
    """rows: one chunk per row with its column labels (the app's behaviour);
    whole: one chunk per table; none: no separate table chunks."""
    chunks = []
    if mode == "none":
        return chunks
    for page in doc.pages:
        for table in page.tables:
            pieces = table if mode == "rows" else ["\n".join(table)]
            for text in pieces:
                chunks.append(Chunk(text, text, [page.number], "table"))
    return chunks


# ---- registry ----------------------------------------------------------------

STRATEGIES = {
    # name: (family, description, function, kwargs)
    "fixed_256":          ("Fixed size", "256 chars, no overlap", fixed, {"size": 256}),
    "fixed_512":          ("Fixed size", "512 chars, no overlap", fixed, {"size": 512}),
    "fixed_1000":         ("Fixed size", "1000 chars, no overlap", fixed, {"size": 1000}),
    "fixed_512_o100":     ("Fixed size", "512 chars, 100 overlap", fixed, {"size": 512, "overlap": 100}),
    "fixed_1000_o200":    ("Fixed size", "1000 chars, 200 overlap", fixed, {"size": 1000, "overlap": 200}),
    "recursive_256":      ("Recursive", "256 chars, 50 overlap", recursive, {"size": 256, "overlap": 50}),
    "recursive_512":      ("Recursive", "512 chars, 100 overlap", recursive, {"size": 512, "overlap": 100}),
    "recursive_1000":     ("Recursive", "1000 chars, 180 overlap", recursive, {"size": 1000, "overlap": 180}),
    "recursive_1000_per_page": ("Recursive", "1000/180 split page by page (current app)",
                                recursive_per_page, {"size": 1000, "overlap": 180}),
    "token_128":          ("Token", "128 tokens, 16 overlap", token, {"size": 128, "overlap": 16}),
    "token_256":          ("Token", "256 tokens, 32 overlap", token, {"size": 256, "overlap": 32}),
    "sentence_3":         ("Sentence", "3 sentences, 1 overlap", sentence_groups, {"n": 3}),
    "sentence_6":         ("Sentence", "6 sentences, 1 overlap", sentence_groups, {"n": 6}),
    "sliding_512_s128":   ("Sliding window", "512-char window, 128 step", sliding_window,
                           {"window": 512, "step": 128}),
    "paragraph":          ("Structure aware", "PDF blocks merged to ~800 chars", paragraph, {}),
    "section":            ("Structure aware", "split at headings, recursive 1000 inside", section, {}),
    "recursive_512_headers": ("Structure aware", "recursive 512 + document/section header",
                              recursive_with_headers, {}),
    "semantic_p90":       ("Semantic", "break at top 10% sentence distances", semantic, {"percentile": 90}),
    "semantic_p95":       ("Semantic", "break at top 5% sentence distances", semantic, {"percentile": 95}),
    "small_to_big":       ("Hierarchical", "search 256-char children, return 1500-char parent",
                           small_to_big, {}),
    "sentence_window":    ("Hierarchical", "search 1 sentence, return +/-2 sentences", sentence_window, {}),
    "page":               ("Page", "one chunk per PDF page", page_level, {}),
}

TABLE_MODES = ["rows", "whole", "none"]


def build(doc, name, table_mode="rows", cache=None):
    family, _, fn, kwargs = STRATEGIES[name]
    if fn is semantic:
        kwargs = {**kwargs, "cache": cache}
    return fn(doc, **kwargs) + table_chunks(doc, table_mode)
