"""Check that every evidence phrase occurs on its listed pages (run before any benchmark)."""
import json
import sys

from . import corpus
from .metrics import norm

HERE = corpus.HERE


def page_texts(doc):
    return {p.number: norm(p.text + "\n" + "\n".join("\n".join(t) for t in p.tables)) for p in doc.pages}


def main(ids=None):
    bad = 0
    for entry in corpus.available():
        if ids and entry["id"] not in ids:
            continue
        path = HERE / "questions" / f"{entry['id']}.json"
        if not path.exists():
            continue
        doc = corpus.load(entry)
        pages = page_texts(doc)
        for q in json.loads(path.read_text(encoding="utf-8")):
            for phrase in q["evidence"]:
                hits = [n for n, t in pages.items() if norm(phrase) in t]
                if not set(hits) & set(q["pages"]):
                    bad += 1
                    print(f"{q['id']}: '{phrase}' not on {q['pages']}; found on {hits[:8]}")
                elif not set(hits) <= set(q["pages"]) and len(hits) <= 3:
                    pass
    print("problems:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)


def fix_pages(doc_id):
    """Set each question's pages to the pages where its evidence phrases actually occur
    (ignoring phrases found on more than 3 pages, which are too generic to locate)."""
    entry = next(e for e in corpus.available() if e["id"] == doc_id)
    doc = corpus.load(entry)
    pages = page_texts(doc)
    body = doc.body_pages()
    path = HERE / "questions" / f"{doc_id}.json"
    questions = json.loads(path.read_text(encoding="utf-8"))
    for q in questions:
        located = set()
        for phrase in q["evidence"]:
            hits = {n for n, t in pages.items() if norm(phrase) in t and n in body}
            if 0 < len(hits) <= 3:
                located |= hits
            elif set(q["pages"]) & hits:
                located |= set(q["pages"]) & hits
        if located and located != set(q["pages"]):
            print(q["id"], q["pages"], "->", sorted(located))
            q["pages"] = sorted(located)
    path.write_text(json.dumps(questions, indent=1, ensure_ascii=False), encoding="utf-8")
