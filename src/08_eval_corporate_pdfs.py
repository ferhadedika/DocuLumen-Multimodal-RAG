"""
Milestone 8: Benchmark Text RAG vs Visual RAG on real corporate PDFs
(`maybank_iar_2025.pdf` + `petronas_group_ir_2025.pdf`) using `questions_filled.json`.
"""

import argparse
import json
import os
from pathlib import Path

print("Loading libraries...", flush=True)
import pymupdf
import torch
from PIL import Image
from sentence_transformers import MultiVectorEncoder, SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT_DIR / "data" / "pdfs"
CACHE_DIR = ROOT_DIR / "data" / "corporate_cache"
QUESTIONS_PATH = ROOT_DIR / "questions_filled.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark text, visual and hybrid PDF retrieval."
    )
    parser.add_argument(
        "--answer-eval",
        action="store_true",
        help="Generate Hybrid RRF answers with Gemini and have Gemini judge them.",
    )
    parser.add_argument(
        "--gemini-api-key",
        help="Gemini API key (defaults to the GEMINI_API_KEY environment variable).",
    )
    parser.add_argument(
        "--pdf",
        help="Evaluate one PDF filename only (useful for targeted runs).",
    )
    return parser.parse_args()


def load_pdf_pages(pdf_path: Path) -> tuple[list[str], list[Image.Image]]:
    doc = pymupdf.open(pdf_path)
    texts, images = [], []
    for page in doc:
        texts.append(page.get_text("text"))
        pix = page.get_pixmap(dpi=120)
        images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()
    return texts, images


def gemini_answer_and_judge(
    question: str,
    expected_answer: str,
    images: list[Image.Image],
    api_key: str,
) -> tuple[str, bool, str]:
    """Answer from retrieved pages, then judge factual completeness against the ground truth."""
    from google import genai

    client = genai.Client(api_key=api_key)
    resized = []
    for image in images:
        page = image.copy()
        page.thumbnail((1600, 1600))
        resized.append(page)

    answer_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            *resized,
            (
                "Answer the question using only the supplied report pages. "
                "Be concise, include all requested figures or qualifications, and say when "
                "the pages do not provide enough evidence.\n\n"
                f"Question: {question}"
            ),
        ],
    )
    answer = (answer_response.text or "").strip()

    judge_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=(
            "You are grading a grounded financial-document answer. Compare the candidate "
            "with the reference answer. Reply on the first line with exactly PASS or FAIL. "
            "PASS only if every material requested fact is correct and present; permit harmless "
            "wording or rounding differences. On a second line, give one short reason.\n\n"
            f"Question: {question}\n"
            f"Reference answer: {expected_answer}\n"
            f"Candidate answer: {answer}"
        ),
    )
    verdict = (judge_response.text or "").strip()
    return answer, verdict.splitlines()[0].strip().upper() == "PASS", verdict


def main() -> None:
    args = parse_args()
    gemini_key = (args.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if args.answer_eval and not gemini_key:
        raise SystemExit(
            "--answer-eval requires --gemini-api-key or the GEMINI_API_KEY environment variable."
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    qs = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    eval_qs = [q for q in qs if q.get("expected_page") and (PDF_DIR / q["pdf"]).exists()]
    if args.pdf:
        eval_qs = [q for q in eval_qs if q["pdf"] == args.pdf]
        if not eval_qs:
            raise SystemExit(f"No evaluable questions found for `{args.pdf}`.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    text_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    vis_model = MultiVectorEncoder("vidore/colSmol-256M", device=device)

    by_pdf: dict[str, list[dict]] = {}
    for q in eval_qs:
        by_pdf.setdefault(q["pdf"], []).append(q)

    t_r1 = t_r3 = t_r5 = 0
    v_r1 = v_r3 = v_r5 = 0
    h_r1 = h_r3 = h_r5 = 0
    answer_correct = 0
    answer_total = 0
    total = len(eval_qs)

    for pdf_name, items in by_pdf.items():
        pdf_path = PDF_DIR / pdf_name
        print(f"\nIndexing `{pdf_name}` ({len(items)} questions)...", flush=True)
        texts, images = load_pdf_pages(pdf_path)

        # Text RAG
        t_doc = text_model.encode(texts, batch_size=16, convert_to_tensor=True, normalize_embeddings=True)
        t_q = text_model.encode([q["question"] for q in items], convert_to_tensor=True, normalize_embeddings=True)
        t_scores = t_q @ t_doc.T

        # Visual RAG (cache embeddings per PDF)
        cache_file = CACHE_DIR / f"{pdf_path.stem}.pt"
        if cache_file.exists():
            v_doc = torch.load(cache_file, weights_only=False)
        else:
            v_doc = vis_model.encode_document(images, batch_size=2, show_progress_bar=True)
            torch.save(v_doc, cache_file)
        v_q = vis_model.encode_query([q["question"] for q in items], batch_size=4)
        v_scores = vis_model.similarity(v_q, v_doc)

        for i, q in enumerate(items):
            expected = set(q["expected_page"])  # 1-indexed PDF pages
            t_order = [idx + 1 for idx in torch.argsort(t_scores[i], descending=True).tolist()]
            v_order = [idx + 1 for idx in torch.argsort(v_scores[i], descending=True).tolist()]

            # Reciprocal Rank Fusion (RRF): combines Text + Visual ranks cleanly
            rrf_scores: dict[int, float] = {}
            for rank, page in enumerate(t_order):
                rrf_scores[page] = rrf_scores.get(page, 0.0) + 1.0 / (60 + rank)
            for rank, page in enumerate(v_order):
                rrf_scores[page] = rrf_scores.get(page, 0.0) + 1.0 / (60 + rank)
            h_order = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

            t_r1 += int(t_order[0] in expected)
            t_r3 += int(bool(set(t_order[:3]) & expected))
            t_r5 += int(bool(set(t_order[:5]) & expected))

            v_r1 += int(v_order[0] in expected)
            v_r3 += int(bool(set(v_order[:3]) & expected))
            v_r5 += int(bool(set(v_order[:5]) & expected))

            h_r1 += int(h_order[0] in expected)
            h_r3 += int(bool(set(h_order[:3]) & expected))
            h_r5 += int(bool(set(h_order[:5]) & expected))

            print(
                f"  Q{q['id']:>2} | exp={sorted(expected)[:4]} | "
                f"Text={t_order[:3]} | Visual={v_order[:3]} | Hybrid={h_order[:3]}"
            )

            if args.answer_eval:
                answer, passed, verdict = gemini_answer_and_judge(
                    q["question"],
                    q["expected_answer"],
                    [images[page - 1] for page in h_order[:3]],
                    gemini_key,
                )
                answer_total += 1
                answer_correct += int(passed)
                print(
                    f"       Answer {'PASS' if passed else 'FAIL'} | {answer}\n"
                    f"       Judge: {verdict}"
                )

    print("\n=== Corporate PDFs Benchmark ===")
    print(f"Questions evaluated: {total}")
    print(f"Text RAG   | R@1: {t_r1}/{total} ({t_r1/total:.0%}) | R@3: {t_r3}/{total} ({t_r3/total:.0%}) | R@5: {t_r5}/{total} ({t_r5/total:.0%})")
    print(f"Visual RAG | R@1: {v_r1}/{total} ({v_r1/total:.0%}) | R@3: {v_r3}/{total} ({v_r3/total:.0%}) | R@5: {v_r5}/{total} ({v_r5/total:.0%})")
    print(f"Hybrid RRF | R@1: {h_r1}/{total} ({h_r1/total:.0%}) | R@3: {h_r3}/{total} ({h_r3/total:.0%}) | R@5: {h_r5}/{total} ({h_r5/total:.0%})")
    if args.answer_eval:
        print(
            f"Gemini grounded-answer accuracy | {answer_correct}/{answer_total} "
            f"({answer_correct/answer_total:.0%})"
        )


if __name__ == "__main__":
    main()
