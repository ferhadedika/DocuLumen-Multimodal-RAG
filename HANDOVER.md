# Project Handover: Visual PDF RAG MVP

**Project root:** repository root  
**Updated:** 1 December 2026
**Current objective:** A local web app that accepts a PDF, retrieves relevant rendered pages, and answers questions from those pages using a VLM (local or Gemini).

---

## Run the app

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.server:app --reload
```

Open `http://127.0.0.1:8000`.

**Requirements:** Python 3.13 virtual environment. CUDA-capable PyTorch is optional; CPU inference is supported but slower.

---

## What works

`app/server.py` — FastAPI backend:

- `GET /api/docs` — lists built-in sample + previous uploads.
- `POST /api/upload` — renders PDF pages at 150 DPI, extracts text, creates ColSmol visual embeddings + MiniLM text embeddings, and stores them under `data/uploads/<doc-id>/`.
- `POST /api/ask` — Hybrid RRF (text + visual ranking fusion), selects the top page by default (configurable with `top_k`), locally OCRs that page, crops the most query-relevant region, and answers via local `HuggingFaceTB/SmolVLM-256M-Instruct` or Gemini.

`rapidocr-onnxruntime` runs locally on CPU. Text PDFs use PyMuPDF's extracted text; scanned pages use OCR text. Relevant crops are sent at higher resolution, with a resized full-page fallback when OCR cannot match the query.

`app/static/index.html` — Browser UI:

- Document selector, Local/Gemini backend toggle, API key input, PDF upload, question input, answer display, retrieved-page pills, proof-page image viewer.

---

## Data state

Local PDFs, rendered page images, embeddings, and uploads are excluded from the repository. Generate a sample with `python src/01_load_dataset.py` or upload a PDF through the app.

---

## Scripts

| Script | Purpose |
|---|---|
| `src/01_load_dataset.py` | Prepares 15-page TAT-DQA sample |
| `src/02_late_interaction_math.py` | MaxSim math demo |
| `src/03_visual_retrieval_eval.py` | Visual retrieval eval on TAT-DQA sample |
| `src/04_visual_rag_qa.py` | CLI Visual RAG Q&A |
| `src/05_text_vs_visual_baseline.py` | Text-vs-visual comparison on synthetic report |
| `src/06_maxsim_patch_inspector.py` | Token-to-patch heatmap inspector |
| `src/07_download_corporate_pdfs.py` | Optional downloader for public report PDFs listed in its manifest |
| `src/09_eval_app.py` | Evaluates the web app with `eval_questions.json` and configurable top-k |
| `src/10_draft_questions.py` | Optional Gemini-assisted evaluation-question draft; review before replacing the curated question file |

---

## Historical benchmark

Previous local benchmark results are not included because their source documents are not part of this repository and the results are not reproducible from a fresh clone.

---

## What you can ask (PDF question examples)

The app works on **any PDF you upload**. The VLM reads the rendered page image, so it works even on scanned PDFs with no selectable text.

> **Tip:** Include a specific keyword (company name, year, metric) for best results.

| PDF Type | Example Questions |
|---|---|
| Annual Report | "What was net profit in 2025?" · "What is the return on equity?" · "How many employees does the company have?" |
| Invoice | "What is the total amount due?" · "What is the payment due date?" · "Who is the vendor?" |
| Bank Statement | "What was the closing balance in March?" · "What is the account number?" |
| Shipping / Freight Report | "What is the freight rate from Shanghai to Rotterdam?" · "What is the vessel name?" |
| Chart / KPI Dashboard | "Which quarter had the highest churn?" · "Which product had the lowest margin?" |
| Contract / Legal | "What is the penalty clause amount?" · "When does the agreement expire?" |
| Engineering Spec Sheet | "What is the maximum operating pressure?" · "What material is used for the housing?" |
| HR Policy PDF | "How many days annual leave are employees entitled to?" · "What is the notice period?" |
| Scanned PDFs | Same questions — works even without selectable text |
| Academic Paper | "What dataset was used for evaluation?" · "What is the reported accuracy?" |

**What it cannot do:**
- Answer facts not in the PDF (e.g. live stock prices, current news).
- Search across multiple documents at once — one document per query.
- Perfectly read very dense tables (local 256M VLM); use Gemini mode for best accuracy.

---

## UI component map (for redesign)

All UI lives in one file: `app/static/index.html`. No build step — edit and refresh.

### `<header>` — top bar

Background: `#1e293b`. Components left → right:

| Element | ID / Class | Purpose |
|---|---|---|
| `<h1>` | — | App title ("Visual PDF RAG") |
| `<select>` | `#docSelect` | Document picker (populated from `/api/docs`) |
| `<select>` | `#backendSelect` | Local vs Gemini toggle |
| `<input type="password">` | `#apiKeyInput` | Gemini API key (hidden unless Gemini selected) |
| `<input type="file">` | `#pdfInput` | PDF file picker |
| `<button>` | `#uploadBtn` | Triggers `POST /api/upload` |

### `<main>` left panel — `.panel` (left column)

Grid: `grid-template-columns: 1fr 1fr`. Left panel contains:

| Element | ID / Class | Purpose |
|---|---|---|
| `<div class="ask-row">` | `.ask-row` | Row wrapper for question input + Ask button |
| `<input type="text">` | `#queryInput` | User question text field |
| `<button>` | `#askBtn` | Triggers `POST /api/ask` |
| `<div>` | `#answerBox .answer-box` | Displays VLM answer text |
| `<div>` | `#hitsBox .hits` | Container for retrieved-page pills |
| `<span>` (repeated) | `.hit-pill` / `.hit-pill.active` | Each retrieved page pill; active = highlighted |
| `<div>` | `#statusText .status` | Status bar (loading / error messages) |

### `<main>` right panel — `.panel.viewer` (right column)

| Element | ID / Class | Purpose |
|---|---|---|
| `<div>` | `#pageLabel .status` | Shows page name + relevance score |
| `<img>` | `#pagePreview` | Proof page image (renders selected page PNG) |

### Key CSS values to change for theming

```css
body                     { background: #0f172a; }          /* page background */
.panel                   { background: #1e293b;             /* card background */
                           border: 1px solid #334155; }    /* card border */
header                   { background: #1e293b; }
button                   { background: #0284c7; }          /* primary button */
.hit-pill.active         { background: #0284c7; }          /* active page pill */
```

Mobile breakpoint at **800px** — panels stack vertically.

---

## Known limitations / next work

- PDF indexing runs inside `POST /api/upload` — large PDFs block the HTTP request (no background worker yet).
- Embeddings stored in local `.pt` files — no vector DB, no multi-tenancy, no auth.
- Local 256M VLM struggles with dense tables/charts; Gemini mode is significantly more accurate.
- App searches only the **selected document** — no cross-document queries.

---

## Gemini API key

The app accepts any free-tier Gemini API key. Get one at [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey). Paste it into the `#apiKeyInput` field after selecting "Gemini" in the backend dropdown. The key is sent per-request and never stored server-side.
