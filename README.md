# OCR-Free Multimodal RAG Fundamentals

A hands-on learning project comparing **traditional text-only RAG** against **OCR-free Visual RAG (ColSmol / late-interaction MaxSim)** on real financial PDFs and messy tables (`vidore/tatdqa_test`).

## Why This Matters (Real-World Problem)
Standard RAG pipelines extract text from PDFs, chunk it, and embed chunks into single vectors. On real documents—financial statements, multi-column reports, invoices, and charts—text extraction scrambles table rows and drops charts completely.

**Visual RAG** renders each PDF page as an image, embeds image patches into multi-vector representations, retrieves the most relevant pages using **MaxSim (late interaction)**, and passes the raw page images directly to a Vision-Language Model (VLM).

---

## Hardware Detected & Setup
Your laptop has an **NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM)**, and your global Python currently has CPU-only PyTorch (`2.15.0+cpu`).  
Using **`vidore/colSmol-256M`** (256M parameters) fits comfortably inside 4 GB VRAM in `float16`/`bfloat16`—and also runs on CPU for small test sets (30–50 pages).

### 1. Create a Virtual Environment (Recommended: Python 3.13 or 3.11)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install CUDA-Enabled PyTorch (Optional, for ~10x faster indexing on RTX 3050 Ti)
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
