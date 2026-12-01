# Multimodal RAG Fundamentals

A hands-on learning project comparing text-only retrieval with visual, late-interaction retrieval (ColSmol / MaxSim) on financial PDFs. The web app combines visual page retrieval with PDF text extraction or local OCR to answer questions from text-based and scanned pages.

## Why This Matters (Real-World Problem)
Standard RAG pipelines extract text from PDFs, chunk it, and embed chunks into single vectors. On real documents—financial statements, multi-column reports, invoices, and charts—text extraction scrambles table rows and drops charts completely.

**Visual retrieval** renders each PDF page as an image, embeds image patches into multi-vector representations, and retrieves relevant pages using **MaxSim (late interaction)**. For answer generation, text PDFs use PyMuPDF extraction while scanned pages use local OCR; the relevant page image or crop is then passed to a Vision-Language Model (VLM).

---

## Setup
Use a Python 3.13 or 3.11 virtual environment. GPU acceleration is optional; CPU-only PyTorch works but is slower. For an NVIDIA GPU, install a CUDA-enabled PyTorch build before the project dependencies.

### 1. Create a Virtual Environment (Recommended: Python 3.13 or 3.11)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install CUDA-Enabled PyTorch (Optional, for NVIDIA GPU acceleration)
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
*(Or skip this step and use CPU PyTorch for small 20–50 page experiments.)*

### 3. Install Project Dependencies
```powershell
pip install -r requirements.txt
```

---

## Learning Roadmap (Run in Order)

| Step | Script | Fundamental Concept Learned |
|---|---|---|
| **1** | `python src/01_load_dataset.py` | Streaming a Hugging Face dataset (`vidore/tatdqa_test`) without downloading GBs; inspecting real financial table QA pairs. |
| **2** | `python src/02_late_interaction_math.py` | Implementing **ColBERT / ColPali MaxSim** late-interaction scoring from scratch in PyTorch and comparing it to single-vector cosine similarity. |
| **3** | `python src/03_visual_retrieval_eval.py` | Indexing PDF page images with `vidore/colSmol-256M`, computing `Recall@1`, `Recall@3`, `Recall@5`, and inspecting failure cases. |
| **4** | `python src/04_visual_rag_qa.py` | End-to-end Visual RAG: retrieving top-k page images and generating grounded answers with a VLM (Gemini API or local `SmolVLM`). |

---

## Suggested Extension Challenges
Once the 4 scripts work:
1. **Add your own PDFs:** Use `pymupdf` (`fitz`) to render pages of a real PDF (e.g., an annual report or textbook chapter) at 150 DPI into `data/custom_pages/` and query it.
2. **Build a Naive Text RAG Baseline:** Run `pymupdf` text extraction + a text embedding model (e.g. `all-MiniLM-L6-v2`) on your custom PDFs and compare `Recall@5` against `colSmol-256M` on table-heavy questions.
3. **Cache Embeddings to Disk:** Save page multi-vectors as `.pt` or `.safetensors` files so querying is instant on subsequent runs.

## Local Data
PDFs, rendered pages, embeddings, uploads, and temporary files are local-only and are not included in this repository. Run `python src/01_load_dataset.py` to create the small TAT-DQA sample, or upload a PDF through the app. Generated files stay under `data/` and are ignored by Git.

The app uses PyMuPDF text for text-based PDFs and local RapidOCR for scanned pages. At question time, OCR text helps locate a relevant table region; the app crops that region and sends it to the answer model at higher resolution.
