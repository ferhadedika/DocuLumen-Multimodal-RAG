"""
Milestone 3: Index PDF page images with `vidore/colSmol-256M` and evaluate
Visual Retrieval Recall@1, Recall@3, Recall@5 on the `vidore/tatdqa_test` subset.

Why `vidore/colSmol-256M`?
At ~256M parameters, it fits inside 4 GB VRAM (RTX 3050 Ti) and also runs
reasonably on CPU for 20-50 pages.
"""

import json
from pathlib import Path

print("Loading PyTorch and Sentence-Transformers...", flush=True)
import torch
from PIL import Image
from sentence_transformers import MultiVectorEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tatdqa_sample"
PAGES_DIR = DATA_DIR / "pages"
MANIFEST_PATH = DATA_DIR / "queries.json"
INDEX_PATH = DATA_DIR / "page_embeddings.pt"

MODEL_ID = "vidore/colSmol-256M"


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("Run `python src/01_load_dataset.py` first.")

    records = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    unique_pages = sorted({r["image_file"] for r in records})
    page_paths = [str(PAGES_DIR / name) for name in unique_pages]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading `{MODEL_ID}` on device: {device}")
    model = MultiVectorEncoder(MODEL_ID, device=device)

    print(f"Encoding {len(page_paths)} page images...")
    images = [Image.open(p).convert("RGB") for p in page_paths]
    doc_embeddings = model.encode_document(images, batch_size=2, show_progress_bar=True)

    # Save index to disk so Step 4 can query immediately without re-encoding
    torch.save(
        {"page_names": unique_pages, "doc_embeddings": doc_embeddings},
        INDEX_PATH,
    )
    print(f"Saved visual index to: {INDEX_PATH}")

    queries = [r["query"] for r in records]
    print(f"Encoding {len(queries)} queries...")
    query_embeddings = model.encode_query(queries, batch_size=8, show_progress_bar=True)

    # Matrix of MaxSim scores: shape (num_queries, num_pages)
    scores = model.similarity(query_embeddings, doc_embeddings)

    # Evaluate Recall@K
    r1 = r3 = r5 = 0
    misses = []

    for i, rec in enumerate(records):
        target_idx = unique_pages.index(rec["image_file"])
        ranked = torch.argsort(scores[i], descending=True).tolist()

        if target_idx == ranked[0]:
            r1 += 1
        if target_idx in ranked[:3]:
            r3 += 1
        if target_idx in ranked[:5]:
            r5 += 1
        if target_idx != ranked[0]:
            misses.append(
                {
                    "query": rec["query"],
                    "expected": rec["image_file"],
                    "predicted_top1": unique_pages[ranked[0]],
                }
            )

    n = len(records)
    print("\n=== Visual Retrieval Evaluation (vidore/colSmol-256M) ===")
    print(f"Queries evaluated: {n} | Corpus pages: {len(unique_pages)}")
    print(f"Recall@1: {r1 / n:.2%} ({r1}/{n})")
    print(f"Recall@3: {r3 / n:.2%} ({r3}/{n})")
    print(f"Recall@5: {r5 / n:.2%} ({r5}/{n})")

    if misses:
        print("\nSample Top-1 Miss (good to inspect visually):")
        print(json.dumps(misses[0], indent=2))


if __name__ == "__main__":
    main()
