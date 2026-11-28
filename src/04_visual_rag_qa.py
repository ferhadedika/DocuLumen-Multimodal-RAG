"""
Milestone 4: End-to-End OCR-Free Visual RAG.

1. Loads the pre-computed `colSmol-256M` visual page index from Milestone 3.
2. Retrieves the Top-K most relevant PDF page images for a question.
3. Sends the retrieved page image(s) directly to a VLM to generate the answer.

Generator options:
- Default: `HuggingFaceTB/SmolVLM-256M-Instruct` (runs locally on laptop CPU/4GB GPU)
- Optional: Set `GEMINI_API_KEY` and pass `--backend gemini` for cloud VLM comparison.
"""

import argparse
import json
from pathlib import Path

print("Loading PyTorch and Sentence-Transformers...", flush=True)
import torch
from PIL import Image
from sentence_transformers import MultiVectorEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tatdqa_sample"
PAGES_DIR = DATA_DIR / "pages"
INDEX_PATH = DATA_DIR / "page_embeddings.pt"
MANIFEST_PATH = DATA_DIR / "queries.json"

RETRIEVER_ID = "vidore/colSmol-256M"
LOCAL_VLM_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"


def retrieve_top_k(query: str, k: int = 2) -> list[tuple[str, float]]:
    if not INDEX_PATH.exists():
        raise FileNotFoundError("Run `python src/03_visual_retrieval_eval.py` first.")

    saved = torch.load(INDEX_PATH, weights_only=False)
    page_names: list[str] = saved["page_names"]
    doc_embeddings = saved["doc_embeddings"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    retriever = MultiVectorEncoder(RETRIEVER_ID, device=device)
    q_emb = retriever.encode_query([query])
    scores = retriever.similarity(q_emb, doc_embeddings)[0]

    top_indices = torch.argsort(scores, descending=True)[:k].tolist()
    return [(page_names[idx], float(scores[idx])) for idx in top_indices]


def answer_with_local_vlm(query: str, image_path: Path) -> str:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(LOCAL_VLM_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        LOCAL_VLM_ID, torch_dtype=dtype
    ).to(device)

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        "Answer the question concisely using ONLY the document page image. "
                        f"Question: {query}"
                    ),
                },
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=150)

    trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def answer_with_gemini(query: str, image_path: Path) -> str:
    import os
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)
    image = Image.open(image_path).convert("RGB")
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            image,
            f"Answer concisely using only this document page. Question: {query}",
        ],
    )
    return response.text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, default=None, help="Question to ask")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--backend", choices=["local", "gemini"], default="local"
    )
    args = parser.parse_args()

    query = args.query
    ground_truth = None
    if query is None and MANIFEST_PATH.exists():
        first = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))[0]
        query = first["query"]
        ground_truth = first.get("answer")

    if not query:
        raise ValueError("Provide --query '...' or run 01_load_dataset.py first.")

    print(f"Question: {query}")
    hits = retrieve_top_k(query, k=args.top_k)

    print("\nTop retrieved pages:")
    for name, score in hits:
        print(f"  - {name} (MaxSim score: {score:.4f})")

    top_page_path = PAGES_DIR / hits[0][0]
    print(f"\nGenerating answer from `{hits[0][0]}` using backend={args.backend}...")

    if args.backend == "gemini":
        answer = answer_with_gemini(query, top_page_path)
    else:
        answer = answer_with_local_vlm(query, top_page_path)

    print(f"\nAnswer: {answer}")
    if ground_truth is not None:
        print(f"Dataset Ground Truth: {ground_truth}")


if __name__ == "__main__":
    main()
