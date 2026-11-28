"""Load a PDF once into a chunking-neutral form: page texts, layout blocks, headings and tables.

Every strategy receives exactly the same extracted text, so differences in the results come
from chunking alone. Extraction reuses the app's own helpers in ingest.py (clean_text and
extract_table_rows), so the benchmark sees what the app sees.
"""
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
import re
import statistics

import pymupdf

from ingest import clean_text, extract_table_rows

NUMBERED_HEADING = re.compile(
    r"^(?:[IVX]{1,5}\.\s+\S"              # "III. RETRIEVAL"
    r"|[A-H]\.\s+[A-Z]"                   # "B. Indexing Optimization"
    r"|\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z]"   # "3.2 Tracing", "4. Reporting"
    r"|(?:Chapter|Section|Article|Part|Item|Appendix)\s+[\dA-Z]"
    r")")
REFERENCES = re.compile(r"^(?:\d+\.?\s*)?(?:references|bibliography)$", re.I)


@dataclass
class Page:
    number: int
    blocks: list                  # cleaned text blocks in reading order
    tables: list                  # tables; each a list of "Caption | Col: val; ..." rows
    headings: list = field(default_factory=list)   # indices into blocks

    @property
    def text(self):
        return "\n\n".join(self.blocks)


@dataclass
class Document:
    doc_id: str
    title: str
    source: str
    pages: list
    references_page: int | None = None   # first page of the bibliography, if any

    def __post_init__(self):
        parts, self.page_starts, self.block_spans, pos = [], [], [], 0
        for i, page in enumerate(self.pages):
            if i:
                parts.append("\n\n")
                pos += 2
            self.page_starts.append(pos)
            spans = []
            for j, block in enumerate(page.blocks):
                if j:
                    pos += 2
                spans.append((pos, pos + len(block)))
                pos += len(block)
            self.block_spans.append(spans)
            parts.append(page.text)
        self.text = "".join(parts)
        assert len(self.text) == pos

    def pages_for_span(self, start, end):
        """PDF page numbers covered by the character span [start, end) of the document text."""
        first = max(bisect_right(self.page_starts, start) - 1, 0)
        last = max(bisect_right(self.page_starts, max(start, end - 1)) - 1, 0)
        return [self.pages[i].number for i in range(first, last + 1)]

    def headings(self):
        """(start offset, heading text) for every detected heading, in reading order."""
        found = []
        for page_index, page in enumerate(self.pages):
            for block_index in page.headings:
                found.append((self.block_spans[page_index][block_index][0], page.blocks[block_index]))
        return found

    def body_pages(self):
        """Pages before the bibliography (reference titles would match anything)."""
        if self.references_page is None:
            return {p.number for p in self.pages}
        return {p.number for p in self.pages if p.number < self.references_page}


def _group_tables(rows):
    """extract_table_rows returns a flat list; regroup consecutive rows by caption."""
    tables, current, caption = [], [], None
    for row in rows:
        head = row.split(" | ", 1)[0]
        if current and head != caption:
            tables.append(current)
            current = []
        caption = head
        current.append(row)
    if current:
        tables.append(current)
    return tables


def _block_style(block):
    sizes, bold, chars = [], 0, 0
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            n = len(span["text"].strip())
            if not n:
                continue
            sizes.append((span["size"], n))
            chars += n
            if span["flags"] & 16 or "bold" in span["font"].lower():
                bold += n
    if not chars:
        return 0.0, False
    size = max(s for s, _ in sizes)
    return size, bold / chars > 0.8


def _is_heading(text, size, bold, body_size):
    words = text.split()
    if not text or len(text) > 100 or len(words) > 14 or len(words) == 0:
        return False
    if re.fullmatch(r"[\d\s.,$%()\-–—|/]+", text):   # numbers, page numbers, table cells
        return False
    if text.endswith((".", ",", ";")) and not NUMBERED_HEADING.match(text):
        return False
    bigger = size >= body_size * 1.12
    numbered = bool(NUMBERED_HEADING.match(text)) and (bold or bigger or len(words) <= 8)
    return bigger or (bold and len(words) <= 10) or numbered


def load_pdf(path, doc_id=None, title=None):
    path = Path(path)
    pages, references_page, raw = [], None, []
    with pymupdf.open(path) as pdf:
        sizes = []
        for page in pdf:
            blocks = [b for b in page.get_text("dict")["blocks"] if b.get("type") == 0]
            raw.append((page, blocks))
            for b in blocks:
                for line in b["lines"]:
                    for span in line["spans"]:
                        sizes.extend([round(span["size"], 1)] * len(span["text"].strip()))
        body_size = statistics.median(sizes) if sizes else 10
        for number, (page, blocks) in enumerate(raw, 1):
            texts, headings = [], []
            for b in blocks:
                text = clean_text("\n".join("".join(s["text"] for s in line["spans"])
                                            for line in b["lines"]))
                if not text:
                    continue
                size, bold = _block_style(b)
                if _is_heading(text, size, bold, body_size):
                    headings.append(len(texts))
                if references_page is None and REFERENCES.match(text):
                    references_page = number
                texts.append(text)
            try:
                tables = _group_tables(extract_table_rows(page))
            except Exception:   # unusual layouts: keep the prose
                tables = []
            pages.append(Page(number, texts, tables, headings))
    return Document(doc_id or path.stem, title or path.stem, str(path), pages, references_page)
