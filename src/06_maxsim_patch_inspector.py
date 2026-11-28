"""
Milestone 6: Inspect MaxSim Token-to-Patch Matches in `vidore/colSmol-256M`.

Shows WHICH document image patch each query token matched best, and saves
a visual overlay (`data/tatdqa_sample/patch_heatmap.png`) highlighting the
top-matched grid regions on `page_000.png`.
"""

import argparse
from pathlib import Path

print("Loading libraries...", flush=True)
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sentence_transformers import MultiVectorEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tatdqa_sample"
DEFAULT_IMAGE = DATA_DIR / "pages" / "page_000.png"
HEATMAP_OUT = DATA_DIR / "patch_heatmap.png"
MODEL_ID = "vidore/colSmol-256M"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, default="What was the total assets from AMER in 2018?")
    parser.add_argument("--image", type=str, default=str(DEFAULT_IMAGE))
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiVectorEncoder(MODEL_ID, device=device)

    img = Image.open(img_path).convert("RGB")
    q_emb = model.encode_query([args.query])[0]      # (Q_tokens, 128)
    d_emb = model.encode_document([img])[0]          # (D_patches, 128)

    # Normalize and compute token x patch cosine similarity matrix
    q_norm = F.normalize(q_emb.float(), p=2, dim=-1)
    d_norm = F.normalize(d_emb.float(), p=2, dim=-1)
    sim = q_norm @ d_norm.T                          # (Q_tokens, D_patches)

    max_scores, best_patches = sim.max(dim=-1)
    total_maxsim = float(max_scores.sum())

    # Get token strings for the query
    inputs = model.tokenizer(args.query, add_special_tokens=False)
    raw_tokens = model.tokenizer.convert_ids_to_tokens(inputs["input_ids"])

    # In colSmol, prompt prefix + padding surround the query tokens;
    # inspect the active query tokens aligned to the end of the non-pad sequence.
    print(f"\nQuery: {args.query}")
    print(f"Image: {img_path.name} | Total MaxSim Score: {total_maxsim:.4f}")
    print(f"Query vectors: {q_emb.shape[0]} | Doc patch vectors: {d_emb.shape[0]}\n")

    print("Top Token -> Best Patch Matches:")
    top_k_indices = torch.argsort(max_scores, descending=True)[:10].tolist()
    for rank, t_idx in enumerate(top_k_indices, start=1):
        label = raw_tokens[t_idx] if t_idx < len(raw_tokens) else f"tok[{t_idx}]"
        p_idx = int(best_patches[t_idx])
        score = float(max_scores[t_idx])
        print(f"  {rank:2d}. token_pos={t_idx:2d} ({label:<12}) -> patch #{p_idx:4d} (sim={score:.4f})")

    # Draw a simple 32x32 approximate grid highlight for the top-5 matched patches
    overlay = img.copy().convert("RGBA")
    draw = ImageDraw.Draw(overlay)
    grid_cols = 32
    cell_w = img.width / grid_cols
    cell_h = img.height / grid_cols

    for t_idx in top_k_indices[:5]:
        p_idx = int(best_patches[t_idx]) % (grid_cols * grid_cols)
        row, col = divmod(p_idx, grid_cols)
        x0, y0 = col * cell_w, row * cell_h
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline=(255, 0, 0, 220), width=3)

    overlay.convert("RGB").save(HEATMAP_OUT)
    print(f"\nSaved patch highlight preview to: {HEATMAP_OUT}")


if __name__ == "__main__":
    main()
