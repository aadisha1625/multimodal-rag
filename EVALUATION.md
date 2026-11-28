# Running the app

```powershell
.\venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8000 and drop a PDF or an image (PNG, JPG, WEBP) onto the upload area. Text and tables are indexed within seconds; figures are described in the background and become searchable as each finishes. The active document survives a browser refresh (`app_state.json`).

The app uses Groq's free tier (`GROQ_API_KEY` in `.env`; models set in `config.py`): `qwen/qwen3.8-27b` describes figures and answers when figures are retrieved, and `openai/gpt-oss-20b` answers from text.

## How images and figures are handled

- **PDF figures:** embedded raster images, and vector diagrams that sit next to a "Fig./Figure N" caption, are rendered to PNG in `figures/<document id>/`. The vision model writes a description of each — visible text, structure and key points — which is indexed together with the PDF caption as an `image` source. Two figures are described at a time; Groq's free tier allows roughly 2–3 figures per minute.
- **Scanned pages:** a page with no text layer that is mostly one image is transcribed by the vision model and then chunked like ordinary text.
- **Uploaded images:** described (and transcribed if mostly text) as one `image` source on page 1.
- **Answering:** when figures are among the retrieved sources, up to two figure images are sent to the vision model with the passages. If that call is rate-limited, slow or fails, the text model answers from the descriptions instead.
- Descriptions are cached in `cache/descriptions.json`, so processing the same document again makes no API calls for its figures.

# Checking PDF answers

After changing ingestion, re-upload the document in the app. Existing vectors contain the old chunks until the document is processed again.

Run the paper-specific evidence check in PowerShell:

```powershell
.\venv\Scripts\python.exe evaluate_rag.py
```

To also generate answers through the configured Groq account:

```powershell
.\venv\Scripts\python.exe evaluate_rag.py --generate
```

Figures are included (using cached descriptions where available); add `--no-figures` to skip all vision-model calls. The check uses an isolated in-memory collection and writes `evaluation_results.json` with complete retrieved passages, page numbers, and optional answers. It does not modify the application's index. The ten questions concern `data/RAG RESEARCH PAPER.pdf`; they are evaluation fixtures, not retrieval rules.

A processing pass means the expected phrases exist on the expected pages. An evidence pass means those phrases and pages reached the context. These are smoke checks, not proof that every fact or generated answer is correct. Review generated answers against the expected answers, especially table column associations and Q10's unsupported universal recommendation.

The app combines embedding search and BM25 keyword search using reciprocal rank fusion. The displayed rank score is not a probability or cosine similarity. Text results include nearby chunks and up to four page-boundary continuations with their own citations; table rows include their extracted column labels. Borderless table detection is limited to captioned tables, and extraction still needs review for irregular layouts and merged cells. Scanned pages are read by the vision model rather than a dedicated OCR engine, so check transcriptions of dense or low-quality scans.

To rerun just the six reported failures using the saved evidence (without rebuilding embeddings):

```powershell
.\venv\Scripts\python.exe -u evaluate_generation.py
```

This writes `generation_results.json` and spaces requests to avoid rate-limit errors. It requires an existing `evaluation_results.json` from the evidence check.

Observed baseline failures: Q1 omitted page 3, Q6 omitted the RAPTOR row, and Q9 retrieved the metrics but omitted the table row. The original prompt incorrectly equated missing retrieved evidence with absence from the whole PDF. During live verification, the original 1024-token output budget also produced a truncated answer; generation now has a larger budget and rejects truncated or empty completions.
