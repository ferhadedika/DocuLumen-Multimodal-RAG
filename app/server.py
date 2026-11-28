"""
FastAPI MVP Backend for Visual Document RAG.

Endpoints:
- GET  /               -> Split-screen Web UI
- GET  /api/docs       -> List indexed documents (includes tatdqa_sample + uploads)
- POST /api/upload     -> Upload a PDF, render pages (150 DPI), index with colSmol-256M
- POST /api/ask        -> Retrieve top-k pages via MaxSim & answer with SmolVLM-256M
"""

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pymupdf
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from sentence_transformers import MultiVectorEncoder, SentenceTransformer
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"

RETRIEVER_ID = "vidore/colSmol-256M"
TEXT_RETRIEVER_ID = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_VLM_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"

MODELS: dict = {}


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@asynccontextmanager
async def lifespan(_: FastAPI):
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Loading retrievers on {device}...", flush=True)
    MODELS["retriever"] = MultiVectorEncoder(RETRIEVER_ID, device=device)
    MODELS["text_retriever"] = SentenceTransformer(TEXT_RETRIEVER_ID, device=device)
    MODELS["device"] = device
    yield
    MODELS.clear()


app = FastAPI(title="Visual PDF RAG MVP", lifespan=lifespan)
app.mount("/files", StaticFiles(directory=str(DATA_DIR)), name="files")


class AskRequest(BaseModel):
    doc_id: str
    query: str
    top_k: int = 3
    backend: str = "local"
    api_key: str | None = None


def get_vlm():
    if "vlm_model" not in MODELS:
        device = MODELS["device"]
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Loading local VLM `{LOCAL_VLM_ID}` on {device}...", flush=True)
        MODELS["vlm_processor"] = AutoProcessor.from_pretrained(LOCAL_VLM_ID)
        MODELS["vlm_model"] = AutoModelForImageTextToText.from_pretrained(
            LOCAL_VLM_ID, dtype=dtype
        ).to(device)
    return MODELS["vlm_processor"], MODELS["vlm_model"]


def load_images_for_vlm(image_paths: list[Path], max_side: int = 1024) -> list[Image.Image]:
    """Resize large pages so 3 pages fit comfortably in 4 GB VRAM."""
    imgs = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail((max_side, max_side))
        imgs.append(img)
    return imgs


def answer_local(query: str, image_paths: list[Path]) -> str:
    processor, model = get_vlm()
    device = MODELS["device"]
    images = load_images_for_vlm(image_paths)
    content = [{"type": "image"} for _ in images] + [
        {
            "type": "text",
            "text": f"Answer concisely using ONLY these document pages. Question: {query}",
        }
    ]
    messages = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=150)
    trimmed = out[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def answer_gemini(query: str, image_paths: list[Path], api_key: str | None = None) -> str:
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise HTTPException(
            status_code=400,
            detail="Missing Gemini API key. Paste your key in the UI or set GEMINI_API_KEY.",
        )
    from google import genai

    client = genai.Client(api_key=key)
    images = load_images_for_vlm(image_paths, max_side=1600)
    try:
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[*images, f"Answer concisely using only these document pages. Question: {query}"],
        )
        return (res.text or "").strip()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}")


def resolve_doc_paths(doc_id: str) -> tuple[Path, Path, str]:
    """Return (index_path, pages_dir, url_prefix) for a doc_id."""
    if doc_id == "tatdqa_sample":
        base = DATA_DIR / "tatdqa_sample"
        return base / "page_embeddings.pt", base / "pages", "/files/tatdqa_sample/pages"
    base = UPLOADS_DIR / doc_id
    return base / "page_embeddings.pt", base / "pages", f"/files/uploads/{doc_id}/pages"


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/docs")
def list_docs():
    docs = []
    sample_idx = DATA_DIR / "tatdqa_sample" / "page_embeddings.pt"
    if sample_idx.exists():
        saved = torch.load(sample_idx, weights_only=False)
        docs.append({"doc_id": "tatdqa_sample", "name": "Sample Financial Pages (15p)", "pages": len(saved["page_names"])})

    if UPLOADS_DIR.exists():
        for folder in sorted(UPLOADS_DIR.iterdir()):
            idx_file = folder / "page_embeddings.pt"
            if folder.is_dir() and idx_file.exists():
                saved = torch.load(idx_file, weights_only=False)
                docs.append({"doc_id": folder.name, "name": saved.get("title", folder.name), "pages": len(saved["page_names"])})
    return {"docs": docs}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")

    doc_id = f"{Path(file.filename).stem[:24]}_{uuid.uuid4().hex[:6]}"
    doc_dir = UPLOADS_DIR / doc_id
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    pdf_bytes = await file.read()
    pdf_path = doc_dir / "source.pdf"
    pdf_path.write_bytes(pdf_bytes)

    pdf = pymupdf.open(pdf_path)
    page_names = []
    images = []
    texts = []
    for i, page in enumerate(pdf):
        texts.append(page.get_text("text"))
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        name = f"page_{i:03d}.png"
        img.save(pages_dir / name, format="PNG")
        page_names.append(name)
        images.append(img)
    pdf.close()

    if not images:
        raise HTTPException(status_code=400, detail="PDF has no pages.")

    doc_embeddings = MODELS["retriever"].encode_document(images, batch_size=2)
    text_embeddings = MODELS["text_retriever"].encode(
        texts, batch_size=16, convert_to_tensor=True, normalize_embeddings=True
    )
    torch.save(
        {
            "title": file.filename,
            "page_names": page_names,
            "doc_embeddings": doc_embeddings,
            "text_embeddings": text_embeddings,
        },
        doc_dir / "page_embeddings.pt",
    )
    return {"doc_id": doc_id, "name": file.filename, "pages": len(page_names)}


@app.post("/api/ask")
def ask_question(req: AskRequest):
    index_path, pages_dir, url_prefix = resolve_doc_paths(req.doc_id)
    if not index_path.exists():
        raise HTTPException(status_code=404, detail=f"Document `{req.doc_id}` not found.")

    saved = torch.load(index_path, weights_only=False)
    page_names: list[str] = saved["page_names"]
    doc_embeddings = saved["doc_embeddings"]
    text_embeddings = saved.get("text_embeddings")

    retriever: MultiVectorEncoder = MODELS["retriever"]
    q_emb = retriever.encode_query([req.query])
    v_scores = retriever.similarity(q_emb, doc_embeddings)[0]
    v_order = torch.argsort(v_scores, descending=True).tolist()

    k = max(1, min(req.top_k, len(page_names)))

    # Use Hybrid RRF when text embeddings exist (uploaded PDFs), else Visual-only
    if text_embeddings is not None:
        t_q = MODELS["text_retriever"].encode(
            [req.query], convert_to_tensor=True, normalize_embeddings=True
        )
        t_scores = (t_q @ text_embeddings.to(t_q.device).T)[0]
        t_order = torch.argsort(t_scores, descending=True).tolist()

        rrf: dict[int, float] = {}
        for rank, idx in enumerate(t_order):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(v_order):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        top_indices = sorted(rrf, key=rrf.get, reverse=True)[:k]
        hits = [
            {
                "page_name": page_names[idx],
                "image_url": f"{url_prefix}/{page_names[idx]}",
                "score": round(float(rrf[idx]), 4),
            }
            for idx in top_indices
        ]
    else:
        top_indices = v_order[:k]
        hits = [
            {
                "page_name": page_names[idx],
                "image_url": f"{url_prefix}/{page_names[idx]}",
                "score": round(float(v_scores[idx]), 3),
            }
            for idx in top_indices
        ]

    top_image_paths = [pages_dir / h["page_name"] for h in hits]
    if req.backend == "gemini":
        answer = answer_gemini(req.query, top_image_paths, req.api_key)
    else:
        answer = answer_local(req.query, top_image_paths)

    return {"answer": answer, "hits": hits}
