"""Infer lecture premise from structured slide descriptions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from lecture_agents.utils import call_gemini_text_only, load_json, parse_json_from_text, save_json

LOG = logging.getLogger(__name__)

PREMISE_PROMPT = """You are given structured descriptions of every slide in a lecture (JSON below).

Slide descriptions JSON:
---
{slide_blob}
---

Infer the lecture's PREMISE for planning narration. Do not invent content that contradicts the slide descriptions.

Return JSON with keys:
- thesis: one clear thesis statement
- scope: what the lecture covers / boundaries
- learning_objectives: array of 3-6 specific learning objectives
- audience: implied audience (level, background)

Output ONLY valid JSON, no markdown."""


def run_premise_agent(slide_description_path: Path, out_path: Path) -> dict[str, Any]:
    data = load_json(slide_description_path)
    blob = json.dumps(data, ensure_ascii=False, indent=2)
    LOG.info("Premise agent: processing slide_description.json")
    raw = call_gemini_text_only(PREMISE_PROMPT.format(slide_blob=blob))
    premise = parse_json_from_text(raw)
    save_json(out_path, premise)
    LOG.info("Wrote %s", out_path)
    return premise
