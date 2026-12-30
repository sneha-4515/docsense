# DocSense

Ask questions across a set of PDFs and get answers that cite the page. FastAPI, ChromaDB, sentence-transformers and the OpenAI API, with a React interface.

![A question answered with page citations](docs/screenshot.png)

*Taken with the stand-in model in `backend/tests/fake_openai.py`, which copies sentences from the retrieved passages. A real model writes its own answer.*

- **Ask** with page-level citations. Click one to read the passage or open the PDF at that page
- **Extract** a table of risks, figures, dates, entities or claims. A full scan reads every page, not only the best matches
- **Compare** up to 8 documents on a topic
- **Verify** a claim: supported, partially supported or unsupported, with quotes for and against
- **Memo**: a summary with linked evidence
- **Evaluate** all of it on a 50-question benchmark

## Results

Measured on 45 real PDFs, about 4,200 pages: 28 papers, 14 company filings, 2 sets of meeting minutes and a government framework. "Found" means the page with the answer was among the passages the app retrieves, which is about 3,000 tokens of text.

| Page with the answer was found | First version | Now |
|---|---|---|
| [FinanceBench](https://github.com/patronus-ai/financebench): 57 questions written by people | 42% | **65%** |
| 30 single-document questions from this repository's benchmark | 70% | **87%** |

These are retrieval results. **Answer quality with a live OpenAI model has not been scored yet**: run `python scripts/run_eval.py` with your key. Method, chunk-size comparison and caveats: [docs/EVALUATION.md](docs/EVALUATION.md).

## How it works

```
PDF → parse (PyMuPDF, pdfplumber, Tesseract) → section-aware chunks → embeddings → ChromaDB ┐
                                                                    → BM25 keyword index    ┴→ rank fusion → reranker
question → retrieve → model answers citing [S1], [S2] → backend maps each id to document and page
```

The model never writes a page number. It cites a source id, and the backend looks up the page. Unknown ids are removed, quotes must appear word for word in the source, and figures that are not in the cited passage are flagged. If nothing related is found, the model is not asked.

More: [parsing and chunking](docs/CHUNKING_STRATEGY.md) · [evaluation](docs/EVALUATION.md) · [what is missing for production](docs/PRODUCTION_READINESS.md)

## Run it

### With Docker

```bash
cp backend/.env.example backend/.env      # Windows: copy backend\.env.example backend\.env     then put your key in OPENAI_API_KEY
docker compose up --build                 # http://localhost:8080
```

The image runs the embedding model through onnxruntime and leaves the reranker out, which keeps it near 1 GB.

### Without Docker

Needs Python 3.11+, Node 20+ and, for scanned pages, [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html).

```bash
cd backend
python -m venv venv
source venv/bin/activate                  # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                      # Windows: copy .env.example .env   then set OPENAI_API_KEY
python -m pytest tests -q
uvicorn api.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                               # http://localhost:5173
```

To look around without a key, run `python tests/fake_openai.py` from `backend/`. Its header explains how to connect it.

### Sample documents and evaluation

From the repository root, with the virtual environment active:

```bash
python scripts/download_pdfs.py           # the 45 PDFs in data/corpus_manifest.csv
python scripts/ingest_all.py              # allow 20 to 40 minutes on a laptop
python scripts/run_eval.py                # 50 questions through the whole pipeline (uses your key)
python scripts/sweep.py                   # chunk size × retrieval mode, no LLM calls
python scripts/get_financebench.py        # a second, human-written benchmark; pass it to sweep.py --questions
```

## Layout

```
backend/   api/ (routes, jobs, auth) · core/ (chunker, embedder, retriever, llm, evaluation) · utils/ (parser, citations) · tests/
frontend/  React + TypeScript + Vite
scripts/   download, ingest, benchmark, sweep
data/      corpus list and benchmark. Your PDFs and the index stay here and are never committed
docs/
```

## Privacy

Uploaded PDFs, extracted text and the index stay on your machine. The passages retrieved for a question are sent to OpenAI (or the endpoint in `OPENAI_BASE_URL`). Deleting a document in the app deletes its file, text and vectors.

## Author

**Sneha** · [GitHub](https://github.com/sneha-4515) · [LinkedIn](https://www.linkedin.com/in/snehagoyaljain/)
