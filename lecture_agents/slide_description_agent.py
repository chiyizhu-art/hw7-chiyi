"""Describe each slide image with cumulative context from previous slides."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from lecture_agents.utils import call_gemini_text_and_optional_image, parse_json_from_text, save_json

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


def _describe_one_slide(
    image_path: Path,
    slide_index: int,
    previous: list[dict[str, Any]],
) -> dict[str, Any]:
    prev_blob = json_dumps_compact(previous)
    prompt = f"""You are describing ONE lecture slide image for accessibility and narration planning.

Slide number: {slide_index}

Previously described slides (JSON array, may be empty):
{prev_blob}

Instructions:
- Describe ONLY what is visible on THIS slide image (text, diagrams, layout).
- Be specific and structured.
- Do not repeat full text of previous slides; prior entries are for context only.

Return JSON with keys:
- slide_index: {slide_index}
- title: short title if a title is visible, else a 4-8 word descriptive title
- bullets: array of key bullet strings visible on the slide (empty array if none)
- visual_elements: what stands out visually (colors, images, charts)
- key_message: one sentence takeaway for this slide

Output ONLY valid JSON, no markdown."""
    raw = call_gemini_text_and_optional_image(prompt, image_path=image_path)
    data = parse_json_from_text(raw)
    data["slide_index"] = slide_index
    return data


def json_dumps_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def run_slide_description_agent(slide_images_dir: Path, out_path: Path) -> dict[str, Any]:
    images = _list_slide_images(slide_images_dir)
    if not images:
        raise FileNotFoundError(f"No slide_*.png files in {slide_images_dir}")

    slides: list[dict[str, Any]] = []
    for i, img in enumerate(images, start=1):
        LOG.info("Slide description agent: slide %d / %d", i, len(images))
        desc = _describe_one_slide(img, slide_index=i, previous=slides.copy())
        slides.append(desc)

    payload = {"slides": slides, "slide_count": len(slides)}
    save_json(out_path, payload)
    LOG.info("Wrote %s", out_path)
    return payload
