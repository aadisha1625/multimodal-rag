"""Extract prose, labelled table rows and described figures from PDFs and images.

Processing has two stages so documents become usable quickly:
  1. read_document()  - fast, local: text and table chunks, plus figures still to describe.
  2. iter_described() - slow, rate-limited vision calls that turn each figure, scanned
                        page or uploaded image into more chunks.
process_document() runs both stages and returns every chunk (used by the evaluation scripts).
"""
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
from pathlib import Path
import re

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image, ImageOps

from config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY, FIGURE_DIR, IMAGE_TYPES, PDF_TYPES
from vision import describe_image

CAPTION = re.compile(r"^(?:Fig\.?|Figure)\s*\d+", re.I)
MIN_FIGURE_SIDE = 60     # points; skips icons, bullets and logos
MAX_RENDER_SIDE = 1600   # pixels sent to the vision model
VISION_WORKERS = 2       # concurrent vision calls; Groq's per-minute token limit is the real cap
# Application defaults, not a universal recommendation from a document.
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=180)


def _no_progress(stage, done, total):
    pass


def clean_text(text):
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def document_id(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def extract_table_rows(page):
    tables = page.find_tables().tables
    caption = ""
    if not tables:
        # Restrict text-alignment detection to captioned tables, avoiding prose.
        captions = [b for b in page.get_text("blocks")
                    if re.match(r"^TABLE\s+[IVXLC\d]+\b", b[4].strip())]
        if not captions:
            return []
        block = captions[0]
        caption = clean_text(block[4])
        clip = pymupdf.Rect(0, block[3] + 1, page.rect.width, page.rect.height)
        tables = page.find_tables(strategy="text", clip=clip).tables

    result = []
    for table in tables:
        rows = [[clean_text(c or "") for c in row] for row in table.extract()]
        rows = [row for row in rows if any(row)]
        if not rows:
            continue
        if table.header.external:
            headers = [clean_text(c or "") for c in table.header.names]
            body = rows
        else:
            # Multi-line headers may occupy several partially filled rows.
            end = 1
            while end < len(rows) and not all(rows[end]):
                end += 1
            headers = [" ".join(row[i] for row in rows[:end] if row[i])
                       for i in range(len(rows[0]))]
            body = rows[end:]
        for row in body:
            fields = [f"{header or 'Column ' + str(i + 1)}: {value}"
                      for i, (header, value) in enumerate(zip(headers, row)) if value]
            if fields:
                result.append(f"{caption or 'Table'} | " + "; ".join(fields))
    return result


# ---- Figures ---------------------------------------------------------------

def _grow(rect, margin=4):
    return pymupdf.Rect(rect.x0 - margin, rect.y0 - margin, rect.x1 + margin, rect.y1 + margin)


def _merge(rects):
    """Union overlapping regions, e.g. an image split into tiles plus its vector overlay."""
    rects = [pymupdf.Rect(r) for r in rects]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                if _grow(rects[i]).intersects(rects[j]):
                    rects[i] |= rects.pop(j)
                    merged = True
                    break
            if merged:
                break
    return rects


def _caption_gap(rect, block):
    """Vertical distance to a caption directly below (or just above) the region, else None."""
    caption = pymupdf.Rect(block[:4])
    if min(rect.x1, caption.x1) - max(rect.x0, caption.x0) <= 0:
        return None
    below, above = caption.y0 - rect.y1, rect.y0 - caption.y1
    if -5 <= below <= 60:
        return below
    if -5 <= above <= 40:
        return above + 20  # captions usually sit below figures; prefer those
    return None


def find_figures(page):
    """Return (region, caption) pairs for raster images and captioned vector diagrams."""
    captions = [b for b in page.get_text("blocks") if b[6] == 0 and CAPTION.match(b[4].strip())]
    rects = [pymupdf.Rect(info["bbox"]) & page.rect for info in page.get_image_info()]
    rects = [r for r in rects if min(r.width, r.height) >= MIN_FIGURE_SIDE]
    # Vector diagrams contain no embedded image. Only accept drawing clusters next to a
    # "Fig." caption, which keeps table rules and decorative lines out.
    if captions:
        try:
            clusters = page.cluster_drawings()
        except Exception:  # unusual drawing commands; raster figures still work
            clusters = []
        rects += [r for r in clusters if r.width >= 100 and r.height >= MIN_FIGURE_SIDE
                  and any(_caption_gap(r, c) is not None for c in captions)]
    figures = []
    for rect in _merge(rects):
        gaps = [(gap, c) for c in captions if (gap := _caption_gap(rect, c)) is not None]
        caption = clean_text(min(gaps, key=lambda item: item[0])[1][4]) if gaps else ""
        figures.append((rect, caption))
    return sorted(figures, key=lambda item: (item[0].y0, item[0].x0))


def is_scanned(page, text):
    """A page with no text layer whose area is mostly one image needs OCR."""
    if text:
        return False
    page_area = abs(page.rect)
    return any(abs(pymupdf.Rect(i["bbox"]) & page.rect) > 0.5 * page_area
               for i in page.get_image_info())


def render(page, rect):
    scale = min(2.5, MAX_RENDER_SIDE / max(rect.width, rect.height))
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, alpha=False).tobytes("png")


def figure_chunk_text(page, caption, description):
    label = f"Figure on page {page}" + (f" | Caption: {caption}" if caption else "")
    return f"{label} | Visual description:\n{description}"


# ---- Stage 1: fast local reading ---------------------------------------------

def fixed_overlap_windows(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Yield (page index, text) for fixed character windows over the whole document.

    Pages are joined with a blank line, so a passage that crosses a page break stays in one
    chunk. Each window is cited by the page that holds most of its characters. This is the
    fixed_1000_o200 strategy of chunking_benchmark/chunkers.py.
    """
    starts, pos = [], 0
    for i, page in enumerate(pages):
        pos += 2 if i else 0
        starts.append(pos)
        pos += len(page["text"])
    text = "\n\n".join(page["text"] for page in pages)
    ends = [s + len(p["text"]) for s, p in zip(starts, pages)]
    for start in range(0, len(text), size - overlap):
        end = min(start + size, len(text))
        if not text[start:end].strip():
            continue
        first = max(bisect_right(starts, start) - 1, 0)
        last = max(bisect_right(starts, end - 1) - 1, 0)
        best = max(range(first, last + 1), key=lambda i: min(end, ends[i]) - max(start, starts[i]))
        yield best, text[start:end].strip()


def chunk_text_pages(pages):
    chunks = []
    if CHUNK_STRATEGY == "fixed_overlap":
        per_page = {}
        for i, text in fixed_overlap_windows(pages):
            index = per_page[i] = per_page.get(i, -1) + 1
            chunks.append({"page": pages[i]["page"], "source": pages[i]["source"], "text": text,
                           "type": "text", "chunk_index": index})
    for page in pages:
        base = {"page": page["page"], "source": page["source"]}
        if CHUNK_STRATEGY != "fixed_overlap":
            for index, text in enumerate(SPLITTER.split_text(page["text"])):
                chunks.append({**base, "text": text, "type": "text", "chunk_index": index})
        for index, text in enumerate(page.get("tables", [])):
            chunks.append({**base, "text": text, "type": "table", "chunk_index": index})
    return chunks


def read_pdf(pdf_path, progress=_no_progress, figures=True):
    """Return (text and table chunks, pending vision items). Makes no API calls."""
    pages, pending = [], []
    out_dir = FIGURE_DIR / document_id(pdf_path)
    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, 1):
            progress("Reading pages", page_num - 1, len(doc))
            # Preserve the PDF's block order; join wrapped lines in paragraphs.
            text = "\n\n".join(clean_text(b[4]) for b in page.get_text("blocks")
                               if b[6] == 0 and clean_text(b[4]))
            base = {"page": page_num, "source": str(pdf_path)}
            pages.append({**base, "text": text, "tables": extract_table_rows(page)})
            if figures and is_scanned(page, text):
                pending.append({**base, "kind": "scan", "png": render(page, page.rect),
                                "caption": "", "image_path": "", "index": 0})
            elif figures:
                for n, (rect, caption) in enumerate(find_figures(page), 1):
                    png = render(page, rect)
                    name = f"p{page_num}_fig{n}.png"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / name).write_bytes(png)
                    pending.append({**base, "kind": "figure", "png": png, "caption": caption,
                                    "image_path": f"{out_dir.name}/{name}", "index": n - 1})
        progress("Reading pages", len(doc), len(doc))
    return chunk_text_pages(pages), pending


def read_image(image_path, progress=_no_progress):
    out_dir = FIGURE_DIR / document_id(image_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((2000, 2000))
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
    png = buffer.getvalue()
    (out_dir / "image.png").write_bytes(png)
    return [], [{"page": 1, "source": str(image_path), "kind": "image", "png": png,
                 "caption": Path(image_path).name, "image_path": f"{out_dir.name}/image.png",
                 "index": 0}]


def read_document(path, progress=_no_progress, figures=True):
    suffix = Path(path).suffix.lower()
    if suffix in PDF_TYPES:
        return read_pdf(path, progress, figures)
    if suffix in IMAGE_TYPES:
        return read_image(path, progress)
    raise ValueError(f"Unsupported file type: {suffix}")


# ---- Stage 2: vision descriptions --------------------------------------------

def describe_item(item):
    """Describe one pending figure, scanned page or uploaded image; return its chunks."""
    description = describe_image(item["png"], caption=item["caption"] if item["kind"] == "figure" else "",
                                 kind=item["kind"])
    base = {"page": item["page"], "source": item["source"]}
    if item["kind"] == "scan":
        text = "\n\n".join(p for p in (clean_text(x) for x in description.split("\n\n")) if p)
        return [{**base, "text": t, "type": "text", "chunk_index": i}
                for i, t in enumerate(SPLITTER.split_text(text))]
    if item["kind"] == "image":
        text = f"Uploaded image: {item['caption']} | Visual description:\n{description}"
    else:
        text = figure_chunk_text(item["page"], item["caption"], description)
    return [{**base, "text": text, "type": "image", "chunk_index": item["index"],
             "image_path": item["image_path"], "caption": item["caption"]}]


def iter_described(pending, workers=VISION_WORKERS):
    """Yield (item, chunks, error) as each description finishes; errors don't stop the rest."""
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(describe_item, item): item for item in pending}
        for future in as_completed(futures):
            try:
                yield futures[future], future.result(), None
            except Exception as error:
                yield futures[future], [], error


def process_document(path, progress=_no_progress, figures=True):
    chunks, pending = read_document(path, progress, figures)
    for done, (item, new_chunks, error) in enumerate(iter_described(pending), 1):
        if error:
            raise error
        chunks.extend(new_chunks)
        progress("Describing figures", done, len(pending))
    return chunks


def process_pdf(pdf_path, progress=_no_progress, figures=True):
    return process_document(pdf_path, progress, figures)
