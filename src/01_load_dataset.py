"""
Milestone 1: Stream a small, laptop-friendly subset of `vidore/tatdqa_test`
(financial PDF pages with tables + text) and save pages/queries locally.

Why streaming?
Real-world HF datasets can be gigabytes. Streaming downloads only the exact
samples you need (here, 30 unique pages + their QA pairs).
"""

import json
from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tatdqa_sample"
PAGES_DIR = DATA_DIR / "pages"
MAX_UNIQUE_PAGES = 15


def main() -> None:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    print("Streaming `vidore/tatdqa_test` from Hugging Face...")
    stream = load_dataset("vidore/tatdqa_test", split="test", streaming=True)

    records = []
    seen_pages: dict[str, str] = {}

    for idx, row in enumerate(stream):
        # Deduplicate page images by filename (or docId + page)
        page_key = row.get("image_filename") or f"{row.get('docId')}_{row.get('page')}"
        if page_key not in seen_pages and len(seen_pages) >= MAX_UNIQUE_PAGES:
            break
        safe_name = f"page_{len(seen_pages):03d}.png"

        if page_key not in seen_pages:
            img = row["image"].convert("RGB")
            img_path = PAGES_DIR / safe_name
            img.save(img_path, format="PNG")
            seen_pages[page_key] = safe_name

        records.append(
            {
                "id": row.get("questionId", str(idx)),
                "query": row["query"],
                "answer": row.get("answer"),
                "page_key": page_key,
                "image_file": seen_pages[page_key],
                "page_num": row.get("page"),
                "source": row.get("source", "tatdqa"),
            }
        )

    manifest_path = DATA_DIR / "queries.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    print(f"Saved {len(seen_pages)} unique page images to: {PAGES_DIR}")
    print(f"Saved {len(records)} QA records to: {manifest_path}")
    print("\nSample record:")
    print(json.dumps(records[0], indent=2))


if __name__ == "__main__":
    main()
