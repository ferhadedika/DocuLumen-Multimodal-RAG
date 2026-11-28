"""
Milestone 5: Naive Text RAG (PyMuPDF + all-MiniLM-L6-v2) vs Visual RAG (colSmol-256M).

Builds a realistic 8-page financial PDF (`data/sample_report.pdf`) containing:
- Multi-column text
- Financial tables
- Vector-drawn bar charts (no selectable text for bar values)

Then compares Recall@1 and Recall@3 between Text RAG and Visual RAG.
"""

from pathlib import Path

print("Loading libraries...", flush=True)
import pymupdf
import torch
from PIL import Image
from sentence_transformers import MultiVectorEncoder, SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PDF_PATH = DATA_DIR / "sample_report.pdf"


def build_sample_pdf(pdf_path: Path) -> list[dict]:
    """Create an 8-page PDF with text, multi-column tables, and vector bar charts."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()

    # Page 0: Executive Summary (pure text - Text RAG should do fine)
    p0 = doc.new_page()
    p0.insert_text((50, 60), "ACME Corp - Annual Report 2025", fontsize=16)
    p0.insert_text(
        (50, 100),
        "Executive Summary:\n"
        "In fiscal year 2025, ACME Corp expanded cloud infrastructure in APAC.\n"
        "Total headcount reached 4,200 employees across 12 offices.\n"
        "Our flagship product Zenith accounted for 41% of recurring subscriptions.",
        fontsize=11,
    )

    # Page 1: Multi-column layout (Text extraction often scrambles reading order)
    p1 = doc.new_page()
    p1.insert_text((50, 60), "Regional Strategy Overview", fontsize=15)
    p1.insert_text((50, 100), "AMER Region\nFocus: Enterprise AI\nTarget Margin: 28%\nLead: J. Rivera", fontsize=11)
    p1.insert_text((300, 100), "EMEA Region\nFocus: FinTech Compliance\nTarget Margin: 22%\nLead: M. Lindqvist", fontsize=11)

    # Page 2: Financial Table A (Operating Costs)
    p2 = doc.new_page()
    p2.insert_text((50, 60), "Table 1: Operating Expenses ($ Millions)", fontsize=14)
    rows_p2 = [
        ("Department", "2023", "2024", "2025"),
        ("R&D", "112.4", "134.8", "158.2"),
        ("Marketing", "64.0", "71.5", "69.3"),
        ("Cloud Ops", "48.2", "62.1", "89.7"),
    ]
    for r_idx, row in enumerate(rows_p2):
        y = 105 + r_idx * 24
        for c_idx, val in enumerate(row):
            p2.insert_text((50 + c_idx * 120, y), val, fontsize=11)

    # Page 3: Financial Table B (Regional Revenue - similar numbers to test precision)
    p3 = doc.new_page()
    p3.insert_text((50, 60), "Table 2: Regional Revenue ($ Millions)", fontsize=14)
    rows_p3 = [
        ("Region", "2023", "2024", "2025"),
        ("AMER", "210.5", "245.0", "288.4"),
        ("APAC", "130.2", "158.2", "194.6"),
        ("EMEA", "98.4", "105.1", "119.0"),
    ]
    for r_idx, row in enumerate(rows_p3):
        y = 105 + r_idx * 24
        for c_idx, val in enumerate(row):
            p3.insert_text((50 + c_idx * 120, y), val, fontsize=11)

    # Page 4: Vector Bar Chart (NO text for bar heights—only visual bars & title!)
    p4 = doc.new_page()
    p4.insert_text((50, 60), "Chart 1: Quarterly Customer Churn Rate (%)", fontsize=14)
    bars = [("Q1", 60, (0.2, 0.5, 0.8)), ("Q2", 90, (0.2, 0.5, 0.8)), ("Q3", 170, (0.85, 0.2, 0.2)), ("Q4", 75, (0.2, 0.5, 0.8))]
    for idx, (label, height, color) in enumerate(bars):
        x0 = 80 + idx * 100
        rect = pymupdf.Rect(x0, 320 - height, x0 + 55, 320)
        p4.draw_rect(rect, color=color, fill=color)
        p4.insert_text((x0 + 18, 340), label, fontsize=11)
    p4.insert_text((50, 380), "Note: Red bar highlights peak annual churn quarter.", fontsize=10)

    # Page 5: Vector Chart 2 (Latency Comparison)
    p5 = doc.new_page()
    p5.insert_text((50, 60), "Chart 2: Model Inference Latency (ms)", fontsize=14)
    bars2 = [("v1", 200, (0.4, 0.4, 0.4)), ("v2", 120, (0.4, 0.4, 0.4)), ("v3", 45, (0.1, 0.7, 0.3))]
    for idx, (label, height, color) in enumerate(bars2):
        x0 = 100 + idx * 120
        rect = pymupdf.Rect(x0, 320 - height, x0 + 60, 320)
        p5.draw_rect(rect, color=color, fill=color)
        p5.insert_text((x0 + 22, 340), label, fontsize=11)
    p5.insert_text((50, 380), "Green bar marks fastest deployment release.", fontsize=10)

    # Page 6 & 7: Distractor boilerplate pages
    p6 = doc.new_page()
    p6.insert_text((50, 60), "Legal & Compliance Disclosures", fontsize=14)
    p6.insert_text((50, 100), "Forward-looking statements involve risks and uncertainties.", fontsize=11)

    p7 = doc.new_page()
    p7.insert_text((50, 60), "Board of Directors & Governance", fontsize=14)
    p7.insert_text((50, 100), "Audit committee met 6 times during fiscal year 2025.", fontsize=11)

    doc.save(pdf_path)
    doc.close()

    return [
        {"query": "Which product accounted for 41% of recurring subscriptions?", "expected_page": 0, "type": "text"},
        {"query": "Who leads the EMEA region and what is its target margin?", "expected_page": 1, "type": "multi-col"},
        {"query": "What were Cloud Ops expenses in 2025?", "expected_page": 2, "type": "table"},
        {"query": "What was APAC revenue in 2025?", "expected_page": 3, "type": "table"},
        {"query": "Which quarter had the highest customer churn bar in red?", "expected_page": 4, "type": "chart"},
        {"query": "Which model version had the lowest latency green bar?", "expected_page": 5, "type": "chart"},
    ]


def eval_text_rag(pdf_path: Path, qa_cases: list[dict], device: str) -> tuple[list[list[int]], list[str]]:
    doc = pymupdf.open(pdf_path)
    page_texts = [page.get_text("text") for page in doc]
    doc.close()

    text_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    doc_embs = text_model.encode(page_texts, convert_to_tensor=True, normalize_embeddings=True)
    q_embs = text_model.encode([c["query"] for c in qa_cases], convert_to_tensor=True, normalize_embeddings=True)

    scores = q_embs @ doc_embs.T
    rankings = [torch.argsort(scores[i], descending=True).tolist() for i in range(len(qa_cases))]
    return rankings, page_texts


def eval_visual_rag(pdf_path: Path, qa_cases: list[dict], device: str) -> list[list[int]]:
    doc = pymupdf.open(pdf_path)
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=150)
        images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()

    vis_model = MultiVectorEncoder("vidore/colSmol-256M", device=device)
    doc_embs = vis_model.encode_document(images, batch_size=2)
    q_embs = vis_model.encode_query([c["query"] for c in qa_cases], batch_size=4)

    scores = vis_model.similarity(q_embs, doc_embs)
    return [torch.argsort(scores[i], descending=True).tolist() for i in range(len(qa_cases))]


def summarize(name: str, rankings: list[list[int]], qa_cases: list[dict]) -> None:
    r1 = sum(1 for r, c in zip(rankings, qa_cases) if r[0] == c["expected_page"])
    r3 = sum(1 for r, c in zip(rankings, qa_cases) if c["expected_page"] in r[:3])
    n = len(qa_cases)
    print(f"{name:<14} | Recall@1: {r1}/{n} ({r1/n:.0%}) | Recall@3: {r3}/{n} ({r3/n:.0%})")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qa_cases = build_sample_pdf(PDF_PATH)

    print(f"Running Text RAG vs Visual RAG on `{PDF_PATH.name}` ({device})...\n")
    text_ranks, page_texts = eval_text_rag(PDF_PATH, qa_cases, device)
    vis_ranks = eval_visual_rag(PDF_PATH, qa_cases, device)

    print("\n=== Summary ===")
    summarize("Text RAG", text_ranks, qa_cases)
    summarize("Visual RAG", vis_ranks, qa_cases)

    print("\n=== Per-Query Breakdown ===")
    for i, c in enumerate(qa_cases):
        t_ok = "PASS" if text_ranks[i][0] == c["expected_page"] else f"MISS (got p{text_ranks[i][0]})"
        v_ok = "PASS" if vis_ranks[i][0] == c["expected_page"] else f"MISS (got p{vis_ranks[i][0]})"
        print(f"[{c['type']:<9}] exp=p{c['expected_page']} | Text={t_ok:<14} | Visual={v_ok} | {c['query']}")

    print("\n=== What PyMuPDF Text Extraction Saw on Page 4 (Bar Chart) ===")
    print(page_texts[4].strip())


if __name__ == "__main__":
    main()
