"""
Fills "expected_page" in questions.json by searching each PDF for "page_needle".
Pages are 1-indexed PDF pages (what the app shows), not printed page numbers.
"""

import json
import pathlib
import pymupdf as fitz

ROOT_DIR = pathlib.Path(__file__).resolve().parent
TRIM = ROOT_DIR / "data" / "pdfs"
FULL = ROOT_DIR / "data" / "full"

qs = json.loads((ROOT_DIR / "questions.json").read_text(encoding="utf-8"))


def hits(path: pathlib.Path, needle: str):
    if not path.exists():
        return None
    doc = fitz.open(path)
    out = [i + 1 for i, p in enumerate(doc) if p.search_for(needle)]
    doc.close()
    return out


for q in qs:
    needle = q.get("page_needle")
    if not needle:
        continue
    in_trim = hits(TRIM / q["pdf"], needle)
    in_full = hits(FULL / q["pdf"], needle)
    q["expected_page"] = in_trim or None
    q["pages_in_full_pdf"] = in_full
    if not in_trim and in_full:
        q["status"] += " | NOT IN TRIMMED PDF: raise page limit"
    print(f"Q{q['id']:>2}  trimmed={in_trim}  full={in_full}  ({q['pdf']})")

(ROOT_DIR / "questions_filled.json").write_text(
    json.dumps(qs, indent=2), encoding="utf-8"
)
print("Wrote questions_filled.json. Review each hit; short needles match many pages.")
