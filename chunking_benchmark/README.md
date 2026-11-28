# Chunking strategy benchmark

Compares 22 chunking strategies on 5 documents with 168 questions. The retriever (all-MiniLM-L6-v2 + BM25, reciprocal rank fusion) and the answer model stay fixed, so only the chunker changes between runs.

Results: [`results/REPORT.md`](results/REPORT.md) (tables and charts), [`results/chunking_results.xlsx`](results/chunking_results.xlsx) (every number, question and answer) and [`results/charts/`](results/charts/) (PNG charts for slides).

## Documents

| Document | Type | Pages |
| --- | --- | --- |
| RAG survey (Gao et al.), `data/RAG RESEARCH PAPER.pdf` | Research paper, two columns, tables | 21 |
| TraceMonkey (PLDI 2009) | Research paper, two columns, tables | 14 |
| FIA F1 Power Unit Financial Regulations | Long regulations, deep numbered headings | 62 |
| Uber Form 10-Q, Q1 2022 | Table-heavy financial report | 106 |
| Understanding Climate Change | Loosely structured prose | 33 |

The last four are in `documents/` (sources in `documents.json`). The RAG survey is read from the app's `data/` folder.

## Files

| File | Purpose |
| --- | --- |
| `document.py` | Reads a PDF once with the app's `ingest.py` helpers: page text, layout blocks, headings, table rows |
| `chunkers.py` | All 22 strategies behind one interface (`STRATEGIES`) plus 3 table modes |
| `embedder.py` | all-MiniLM-L6-v2 through sentence-transformers or Chroma's ONNX copy, with a disk cache |
| `retrieval.py` | The fixed hybrid retriever (BM25 identical to `retriever.py`), with no neighbour expansion |
| `metrics.py` | Hit rate, MRR, evidence recall, page recall, precision, equal-budget recall, evidence integrity |
| `questions/*.json` | 168 questions: question, type, evidence phrases, gold pages, expected answer |
| `validate.py` | Checks every evidence phrase is on its gold pages |
| `run.py` | Runs experiments A (text chunking), B (tables) and C (retriever check) |
| `generate.py` | Answer step: the app's `llm.generate_answer`, then an LLM judge (needs `GROQ_API_KEY`) |
| `charts.py`, `report.py` | Build the charts, `REPORT.md` and the Excel workbook |

## Running it (Windows PowerShell, from the repo root)

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m chunking_benchmark.validate      # evidence phrases are where they should be
.\venv\Scripts\python.exe -m chunking_benchmark.run           # retrieval benchmark, no API calls (about 1 hour on a laptop CPU)
.\venv\Scripts\python.exe -m chunking_benchmark.generate      # answers + judging with Groq (resumable)
.\venv\Scripts\python.exe -m chunking_benchmark.charts
.\venv\Scripts\python.exe -m chunking_benchmark.report
```

The retrieval results are already committed in `results/`, so you only need `generate`, `charts` and `report` to add answer quality. `generate` answers each question with the top 5 strategies plus the current app setting and `fixed_512`, saving after every call. If Groq's rate limit stops it, run the same command again and it continues from where it stopped. Use `--per-doc 10` for a quicker subset.
