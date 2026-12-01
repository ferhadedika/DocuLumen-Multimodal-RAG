# Multimodal RAG Fundamentals

This project is a practical introduction to finding answers in PDFs. It compares ordinary text search with visual page retrieval, using financial documents as examples. The web app can read text from a PDF or use local OCR for scanned pages, then send the relevant page or crop to a vision-language model.

## Why use visual retrieval?

PDF text extraction is useful, but it can lose the layout of tables and multi-column pages. It also cannot capture information that only appears in a chart or image.

The visual approach keeps the page layout intact. It renders each page as an image, uses ColSmol embeddings and MaxSim to find relevant pages, then gives those pages to a vision-language model. For text-based PDFs, the app also uses text extracted with PyMuPDF. For scanned PDFs, it runs RapidOCR locally and uses the OCR text to find a useful region to crop.

## Setup

Use Python 3.13 or 3.11. CPU inference works, though it will be slower. An NVIDIA GPU is optional.

### 1. Create a virtual environment

```powershell
py -3.13 -m venv .venv
# Or use: py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch

For an NVIDIA GPU, install a CUDA-enabled build of PyTorch before the project dependencies. This command installs the CUDA 12.4 build:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

If you plan to use the CPU, skip this step.

### 3. Install the project dependencies

```powershell
pip install -r requirements.txt
```

## Run the web app

To use the included TAT-DQA sample, prepare it and build its visual index:

```powershell
python src/01_load_dataset.py
python src/03_visual_retrieval_eval.py
```

Then start the app:

```powershell
uvicorn app.server:app --reload
```

Open `http://127.0.0.1:8000`. You can use the sample document or upload a PDF of your own.

## Learning roadmap

Run these scripts in order:

| Step | Command | What it covers |
|---|---|---|
| 1 | `python src/01_load_dataset.py` | Streams a small sample from Hugging Face's `vidore/tatdqa_test` dataset. |
| 2 | `python src/02_late_interaction_math.py` | Shows how MaxSim scoring works and compares it with single-vector cosine similarity. |
| 3 | `python src/03_visual_retrieval_eval.py` | Indexes page images with `vidore/colSmol-256M` and measures Recall@1, Recall@3, and Recall@5. |
| 4 | `python src/04_visual_rag_qa.py` | Retrieves page images and answers questions with local SmolVLM or the Gemini API. |

## Things to try next

- Render pages from one of your own PDFs with PyMuPDF and test retrieval on them.
- Compare visual retrieval with a text baseline using `all-MiniLM-L6-v2`.
- Save page embeddings to `.pt` or `.safetensors` files so you can reuse them without indexing again.

## Local data

PDFs, page images, embeddings, uploads, and temporary files stay on your machine under `data/`. They are ignored by Git and are not included in the repository. You can create the sample data with the first script above or upload a PDF through the app.
