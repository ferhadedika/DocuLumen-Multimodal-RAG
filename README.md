I’ll compare the working tree with GitHub first. I’ll leave the README uncommitted for you and won’t upload local PDFs, model files, or other ignored data.

Ran terminal command: $env:GIT_TERMINAL_PROMPT='0'; git fetch origin; if ($?) { git status -sb; '--- local vs origin/main ---'; git rev-list --left-right --count HEAD...origin/main; '--- worktree changes ---'; git status --short --untracked-files=all; '--- tracked project files ---'; git ls-files; '--- ignored local data examples ---'; git check-ignore -v .venv data/tatdqa_sample data/uploads data/sample_report.pdf }

I checked the repo against GitHub. Local `main` and `origin/main` match at `c34ae8d`, and the worktree is clean. All current source files, tests, evaluation scripts, question files, and the logo are already in the repo. The ignored `.venv` and `data/` files are local, so I left them out.

Here’s a complete README replacement. I haven’t written or pushed it, so you can review and push it yourself.

````markdown
# DocuLumen Multimodal RAG

DocuLumen is a local app for asking questions about PDF documents. It finds relevant pages using visual retrieval, then uses a vision-language model to answer from the page.

Text-based PDFs also get text extraction with PyMuPDF. For scanned PDFs, the app uses local RapidOCR to find a relevant area and crop it for the answer model.

## What it uses

- **ColSmol** finds relevant pages by comparing visual page and question embeddings.
- **MiniLM** adds text retrieval for PDFs uploaded through the app. The visual and text rankings are combined.
- **SmolVLM** answers questions locally. Gemini is available as an optional cloud model.
- **RapidOCR** reads text from scanned pages and helps select a crop.

The built-in TAT-DQA sample uses visual retrieval. Uploaded PDFs use both visual and text retrieval.

## Run the app

### 1. Get the project

```powershell
git clone https://github.com/ferhadedika/DocuLumen-Multimodal-RAG.git
cd DocuLumen-Multimodal-RAG
```

### 2. Create and activate a virtual environment

Python 3.13 or 3.11 is recommended.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If you prefer Python 3.11, use `py -3.11` in the first command.

### 3. Install dependencies

CPU inference is supported, but it is slower. For an NVIDIA GPU, install a CUDA-enabled PyTorch build before installing the remaining dependencies. This is an example for CUDA 12.4:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Skip that command if you plan to use the CPU. Then install the project dependencies:

```powershell
pip install -r requirements.txt
```

### 4. Prepare the sample document

This step is optional if you plan to upload your own PDF. To use the built-in TAT-DQA sample, prepare its pages and build the visual index:

```powershell
python src/01_load_dataset.py
python src/03_visual_retrieval_eval.py
```

### 5. Start the app

```powershell
uvicorn app.server:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose the sample document or upload a PDF.

The first run may download model files. CPU inference works, but model loading and answering can take longer.

## Using Gemini

The app can use Gemini instead of the local answer model. You can enter an API key in the app, or set it in PowerShell before starting the server:

```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
```

Gemini mode sends the selected page content to Google's service. With the local backend, answer generation runs on your machine.

## Evaluation

The app evaluator requires the server to be running and the sample index to be prepared:

```powershell
python src/09_eval_app.py local --top-k 1
```

To use Gemini:

```powershell
python src/09_eval_app.py gemini --top-k 1
```

The evaluator reads `eval_questions.json`, checks whether the expected page was retrieved, and compares the answer with expected text. The current set has six questions. The separate `eval_questions.backup.json` file contains an older 15-question set.

The evaluator's default is top-k 3, so use `--top-k 1` when you want to test the app's top-1 default. Answer checks use text matching, not a semantic judge. Treat the scores as a small project check, not as a general measure of accuracy.

Run the OCR tests with:

```powershell
python -m unittest discover -s tests -v
```

## Project files

- `app/server.py`: FastAPI app, PDF upload and indexing, retrieval, and answer generation.
- `app/ocr.py`: local OCR and query-based crop selection.
- `app/static/index.html`: browser interface.
- `src/01_load_dataset.py`: downloads a small streamed sample from `vidore/tatdqa_test`.
- `src/02_late_interaction_math.py`: demonstrates MaxSim scoring with example tensors.
- `src/03_visual_retrieval_eval.py`: builds the sample's visual index and reports Recall@1, Recall@3, and Recall@5.
- `src/04_visual_rag_qa.py`: command-line visual retrieval and question answering.
- `src/05_text_vs_visual_baseline.py`: compares text and visual retrieval on a generated example PDF.
- `src/06_maxsim_patch_inspector.py`: creates a visual illustration of MaxSim patch matches.
- `src/07_download_corporate_pdfs.py`: optional downloader for public report PDFs.
- `src/09_eval_app.py`: sends the evaluation questions to a running app.
- `src/10_draft_questions.py`: optionally drafts evaluation questions with Gemini. It writes to `eval_questions.json`, so review the output before using it.
- `tests/test_ocr.py`: tests OCR crop selection and its fallback behavior.

## Notes and limits

- The app works with one selected document at a time. It does not search across a collection of PDFs.
- Indexing runs during the upload request. Large PDFs can take time to process.
- The local model can misread dense tables, even when retrieval finds the right page.
- The CLI example in `src/04_visual_rag_qa.py` is separate from the web app. It retrieves top-k pages but sends only the top-ranked page to its answer model.
- The app has no user authentication. Keep it local and do not expose it directly to the internet.

PDFs, page images, embeddings, uploads, and generated files are stored under `data/`. That directory is ignored by Git and is not included in the repository.
````
