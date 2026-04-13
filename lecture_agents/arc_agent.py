"""Build lecture arc (structure) from premise + slide descriptions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from lecture_agents.utils import call_gemini_text_only, load_json, parse_json_from_text, save_json

LOG = logging.getLogger(__name__)

ARC_PROMPT = """You are structuring a lecture for narration.

Premise JSON:
---
{premise_blob}
---

Slide descriptions JSON:
---
{slide_blob}
---

Create a coherent ARC: how the lecture should flow across slides.

Return JSON with keys:
- flow_summary: 1-2 paragraphs
- phases: array of objects with keys: name, slide_indices (array of integers, 1-based), purpose
- acts: optional array of high-level acts with: title, slide_range (e.g. "1-5"), summary

Rules:
- slide_indices must cover all slides exactly once collectively (every slide appears in one phase).
- Keep phases 2-5 for typical lectures unless the deck is tiny.

Output ONLY valid JSON, no markdown."""


def run_arc_agent(premise_path: Path, slide_description_path: Path, out_path: Path) -> dict[str, Any]:
    premise = load_json(premise_path)
    slides = load_json(slide_description_path)
    premise_blob = json.dumps(premise, ensure_ascii=False, indent=2)
    slide_blob = json.dumps(slides, ensure_ascii=False, indent=2)
    LOG.info("Arc agent: building structure")
    raw = call_gemini_text_only(
        ARC_PROMPT.format(premise_blob=premise_blob, slide_blob=slide_blob)
    )
    arc = parse_json_from_text(raw)
    save_json(out_path, arc)
    LOG.info("Wrote %s", out_path)
    return arc
