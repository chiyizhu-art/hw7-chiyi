"""Generate per-slide narration with full context and style."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from lecture_agents.utils import (
    call_gemini_text_and_optional_image,
    load_json,
    parse_json_from_text,
    save_json,
)

LOG = logging.getLogger(__name__)

_SLIDE_NAME = re.compile(r"^slide_(\d+)\.png$", re.IGNORECASE)


def _list_slide_images(slide_images_dir: Path) -> list[Path]:
    paths = []
    for p in sorted(slide_images_dir.glob("slide_*.png")):
        m = _SLIDE_NAME.match(p.name)
        if m:
            paths.append(p)
    paths.sort(key=lambda x: int(_SLIDE_NAME.match(x.name).group(1)))
    return paths


def _one_slide_narration(
    *,
    slide_index: int,
    total_slides: int,
    image_path: Path,
    style: dict[str, Any],
    premise: dict[str, Any],
    arc: dict[str, Any],
    slide_descriptions: dict[str, Any],
    previous_narrations: list[dict[str, Any]],
) -> dict[str, Any]:
    style_blob = json.dumps(style, ensure_ascii=False, indent=2)
    premise_blob = json.dumps(premise, ensure_ascii=False, indent=2)
    arc_blob = json.dumps(arc, ensure_ascii=False, indent=2)
    desc_blob = json.dumps(slide_descriptions, ensure_ascii=False, indent=2)
    prev_blob = json.dumps(previous_narrations, ensure_ascii=False, indent=2)

    special = ""
    if slide_index == 1:
        special = """
SPECIAL RULE FOR SLIDE 1:
- The speaker must introduce themselves briefly (invent a plausible instructor name + role if unknown).
- Then briefly summarize what the lecture is about (topic + why it matters).
- Keep this warm and aligned with the STYLE JSON.
"""

    prompt = f"""You are writing spoken lecture narration for ONE slide, to be read aloud (TTS).

Slide: {slide_index} / {total_slides}

STYLE (voice / delivery — follow closely):
{style_blob}

PREMISE:
{premise_blob}

ARC (structure):
{arc_blob}

ALL SLIDE DESCRIPTIONS (for global consistency):
{desc_blob}

PREVIOUS SLIDE NARRATIONS (do not repeat verbatim; maintain continuity):
{prev_blob}
{special}
Instructions:
- Narrate ONLY this slide's content, grounded in the slide image + descriptions.
- Natural spoken English. Short paragraphs ok; prefer one continuous script per slide.
- Length: about 45-120 spoken seconds for typical slides (shorter if the slide is tiny).
- No stage directions. No bullet markers. Say things like "On this slide" sparingly.

Return JSON:
{{"slide_index": {slide_index}, "narration_text": "..."}}

Output ONLY valid JSON, no markdown."""

    raw = call_gemini_text_and_optional_image(prompt, image_path=image_path)
    data = parse_json_from_text(raw)
    data["slide_index"] = slide_index
    if "narration_text" not in data:
        raise KeyError("narration_text missing in model output")
    return data


def run_narration_agent(
    *,
    style_path: Path,
    premise_path: Path,
    arc_path: Path,
    slide_description_path: Path,
    slide_images_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    style = load_json(style_path)
    premise = load_json(premise_path)
    arc = load_json(arc_path)
    slide_desc = load_json(slide_description_path)

    images = _list_slide_images(slide_images_dir)
    if not images:
        raise FileNotFoundError(f"No slide images in {slide_images_dir}")

    narrations: list[dict[str, Any]] = []
    total = len(images)
    for i, img in enumerate(images, start=1):
        LOG.info("Narration agent: slide %d / %d", i, total)
        item = _one_slide_narration(
            slide_index=i,
            total_slides=total,
            image_path=img,
            style=style,
            premise=premise,
            arc=arc,
            slide_descriptions=slide_desc,
            previous_narrations=narrations.copy(),
        )
        narrations.append(item)

    payload = {"slides": narrations, "slide_count": len(narrations)}
    save_json(out_path, payload)
    LOG.info("Wrote %s", out_path)
    return payload
