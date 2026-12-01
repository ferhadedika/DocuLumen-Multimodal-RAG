from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR


@dataclass(frozen=True)
class OCRLine:
    text: str
    bounds: tuple[int, int, int, int]

    @property
    def center_y(self) -> float:
        return (self.bounds[1] + self.bounds[3]) / 2


@lru_cache(maxsize=1)
def _engine() -> RapidOCR:
    return RapidOCR()


@lru_cache(maxsize=256)
def _recognize_cached(image_path: str, _modified_ns: int) -> tuple[OCRLine, ...]:
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"))

    result, _ = _engine()(image)
    lines = []
    for points, text, _ in result or []:
        if not text.strip():
            continue
        x_values = [float(point[0]) for point in points]
        y_values = [float(point[1]) for point in points]
        lines.append(
            OCRLine(
                text=text.strip(),
                bounds=(
                    int(min(x_values)),
                    int(min(y_values)),
                    int(max(x_values)),
                    int(max(y_values)),
                ),
            )
        )
    return tuple(sorted(lines, key=lambda line: (line.center_y, line.bounds[0])))


def recognize_page(image_path: Path) -> tuple[OCRLine, ...]:
    return _recognize_cached(str(image_path), image_path.stat().st_mtime_ns)


_STOP_WORDS = {
    "a", "an", "and", "as", "at", "by", "during", "for", "in", "is", "of",
    "on", "the", "to", "was", "were", "what", "which", "with", "year",
}


def _tokens(text: str) -> set[str]:
    tokens = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token.endswith("ies") and len(token) > 5:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        if token and token not in _STOP_WORDS:
            tokens.add(token)
    return tokens


def select_relevant_crop(
    image: Image.Image, lines: tuple[OCRLine, ...], query: str
) -> tuple[Image.Image | None, str]:
    if not lines:
        return None, ""

    query_tokens = _tokens(query)
    if not query_tokens:
        return None, "\n".join(line.text for line in lines)

    frequencies = Counter(
        token for line in lines for token in _tokens(line.text)
    )
    heights = [max(1, line.bounds[3] - line.bounds[1]) for line in lines]
    median_height = median(heights)
    search_radius = max(180, int(median_height * 9))
    top_padding = max(100, int(median_height * 4))
    bottom_padding = max(220, int(median_height * 9))
    line_scores = []
    for line in lines:
        overlap = query_tokens & _tokens(line.text)
        score = sum(1 / frequencies[token] ** 0.5 for token in overlap)
        if score > 0:
            line_scores.append((line, score))

    if not line_scores:
        return None, "\n".join(line.text for line in lines)

    best_score = -1.0
    center_y = 0.0
    for candidate, _ in line_scores:
        nearby = [
            (line, score)
            for line, score in line_scores
            if abs(line.center_y - candidate.center_y) <= search_radius
        ]
        score_total = sum(score for _, score in nearby)
        if score_total > best_score:
            best_score = score_total
            center_y = sum(
                line.center_y * score for line, score in nearby
            ) / score_total

    top = max(0, int(center_y - top_padding))
    bottom = min(image.height, int(center_y + bottom_padding))
    region_lines = [
        line for line in lines
        if line.bounds[3] >= top and line.bounds[1] <= bottom
    ]
    region_text = "\n".join(line.text for line in region_lines)
    if bottom <= top:
        return None, region_text
    return image.crop((0, top, image.width, bottom)), region_text
