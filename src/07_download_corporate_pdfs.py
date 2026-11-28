"""
Download and trim public corporate annual/integrated/sustainability PDFs
(Petronas Chemicals Group, Maybank, Petronas Group) into `data/full/` and `data/pdfs/`.
"""

import pathlib
import pymupdf as fitz
import requests

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
FULL = ROOT_DIR / "data" / "full"
TRIM = ROOT_DIR / "data" / "pdfs"
FULL.mkdir(parents=True, exist_ok=True)
TRIM.mkdir(parents=True, exist_ok=True)

DEFAULT_PAGES = 100  # highlights, financial summary, segment review

# name: (url, max_pages)  -> None = keep the whole file
FILES = {
    "pcg_ir_2025.pdf": (
        "https://www.petronas.com/assets/pcg/sites/default/files/uploads/content/2026/PCG%20IR2025%20%5BInteractive%20PDF%5D%203.pdf",
        100,
    ),
    "pcg_fr_2025.pdf": (
        "https://www.petronas.com/assets/pcg/sites/default/files/uploads/content/2026/IR%20Suite%202025/PCG%20FR2025%20%5BInteractive%20PDF%5D.pdf",
        60,
    ),
    "pcg_sr_2025.pdf": (
        "https://www.petronas.com/assets/pcg/sites/default/files/uploads/content/2026/IR%20Suite%202025/PCG%20SR2025%20%5BInteractive%20PDF%5D.pdf",
        50,
    ),
    "maybank_iar_2025.pdf": (
        "https://www.banktrack.org/download/annual_report_2025_28",
        100,
    ),
    "maybank_iar_2024.pdf": (
        "https://www.banktrack.org/download/annual_report_2024_28",
        100,
    ),
    "maybank_iar_2023.pdf": (
        "https://www.banktrack.org/download/annual_report_2023_51",
        100,
    ),
    "petronas_group_ir_2025.pdf": (
        "https://www.petronas.com/integrated-report-2025/assets/pdf/PETRONAS_IR25_Interactive.pdf",
        None,
    ),
}


def trim(src: pathlib.Path, dst: pathlib.Path, max_pages):
    doc = fitz.open(src)
    total = len(doc)
    if max_pages and total > max_pages:
        doc.select(list(range(max_pages)))  # keep pages 1..max_pages
    doc.save(dst, garbage=3, deflate=True)
    kept = len(doc)
    doc.close()
    return total, kept


def main() -> None:
    for name, (url, max_pages) in FILES.items():
        full_path = FULL / name
        if not full_path.exists():
            print(f"Downloading {name}...", flush=True)
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=180)
                if not (r.ok and r.content[:4] == b"%PDF"):
                    print(f"FAIL {name} (status={r.status_code}) - download manually", flush=True)
                    continue
                full_path.write_bytes(r.content)
            except Exception as exc:
                print(f"FAIL {name} ({exc}) - download manually", flush=True)
                continue
        total, kept = trim(full_path, TRIM / name, max_pages)
        print(f"OK   {name}: {total} pages -> kept {kept}", flush=True)


if __name__ == "__main__":
    main()
