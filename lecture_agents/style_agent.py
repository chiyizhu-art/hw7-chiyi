"""STEP 1: Extract speaking style from transcript only (not slide content)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from lecture_agents.utils import call_gemini_text_only, parse_json_from_text, repo_root, save_json

LOG = logging.getLogger(__name__)

# Must match the transcript filename in repo root (same as run_lecture_pipeline.TRANSCRIPT_FILENAME).
EXPECTED_TRANSCRIPT_BASENAME = (
    "MGT 575 01-02 (SP26)_  Generative AI and Social Media Lecture 11 Section 2_Captions_English (United States).txt"
)

STYLE_PROMPT = """You are analyzing a classroom lecture TRANSCRIPT. The transcript may not match the slides you will see later.
Your ONLY job is to infer the instructor's SPEAKING STYLE for a voice-over.

Transcript:
---
{transcript}
---

Return a single JSON object with these keys (strings or lists of strings as noted):
- tone: overall tone (e.g. conversational, enthusiastic)
- pacing: how fast/slow they tend to speak; use of pauses
- fillers: array of typical filler words/phrases they use (e.g. "um", "you know")
- humor: how humor appears (dry, self-deprecating, none, etc.)
- teaching_style: how they explain (examples-first, Socratic, narrative, etc.)
- transitions: how they move between topics (phrases/patterns)

Respond with ONLY a JSON object (no markdown, no code fences, no commentary)."""


_FENCE_ANY = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```", re.MULTILINE)


def _parse_style_json(raw: str) -> dict[str, Any]:
    """
    Parse model output into a dict. Tolerates markdown fences and extra prose;
    raises the underlying exception if nothing valid is found (never returns {} silently).
    """
    if raw is None:
        raise ValueError("Gemini returned None (no text)")
    s = raw.strip()
    if not s:
        raise ValueError("Gemini returned empty string")

    errors: list[Exception] = []

    try:
        data = parse_json_from_text(s)
        if not isinstance(data, dict):
            raise TypeError(f"Top-level JSON must be an object, got {type(data).__name__}")
        return data
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        errors.append(e)

    for m in _FENCE_ANY.finditer(s):
        chunk = m.group(1).strip()
        if not chunk:
            continue
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError as e:
            errors.append(e)
            continue
        if isinstance(data, dict):
            return data
        errors.append(TypeError(f"Fenced block is not a JSON object: {type(data).__name__}"))

    start, end = s.find("{"), s.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(s[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError as e:
            errors.append(e)

    msg = f"Could not parse style JSON. First 800 chars of raw response: {s[:800]!r}"
    raise json.JSONDecodeError(msg, s, 0) from (errors[-1] if errors else None)


def default_transcript_path() -> Path:
    return repo_root() / EXPECTED_TRANSCRIPT_BASENAME


def run_style_agent(transcript_path: Path, style_json_out: Path) -> dict[str, Any]:
    transcript_path = transcript_path.expanduser().resolve()
    LOG.info("Style agent: transcript path = %s", transcript_path)
    if not transcript_path.is_file():
        root = repo_root()
        hint = sorted(p.name for p in root.glob("*.txt")) if root.is_dir() else []
        raise FileNotFoundError(
            f"Transcript not found: {transcript_path}. "
            f"Expected basename '{EXPECTED_TRANSCRIPT_BASENAME}'. "
            f"Repo .txt files: {hint}"
        )

    text = transcript_path.read_text(encoding="utf-8", errors="replace")
    LOG.info("Style agent: transcript length = %d characters", len(text))

    prompt = STYLE_PROMPT.format(transcript=text[:200_000])
    raw = call_gemini_text_only(prompt)

    print("\n--- RAW GEMINI RESPONSE (style agent, before parse) ---\n", flush=True)
    print(raw, flush=True)
    print("\n--- END RAW RESPONSE ---\n", flush=True)

    LOG.info("Style agent: raw model response length = %d characters", len(raw))
    LOG.debug("Style agent: raw model response = %r", raw)

    try:
        data = _parse_style_json(raw)
    except Exception:
        LOG.exception("Style agent: JSON parse failed; raw response was logged above")
        raise

    LOG.info("Style agent: parsed keys = %s", list(data.keys()))
    LOG.info("Style agent: parsed style preview = %s", json.dumps(data, ensure_ascii=False)[:500])

    save_json(style_json_out, data)
    LOG.info("Style agent: wrote %s", style_json_out.resolve())
    return data


if __name__ == "__main__":
    import sys

    from lecture_agents.utils import load_env, setup_logging

    setup_logging(logging.DEBUG)
    load_env()
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else repo_root() / "style.json"
    transcript = default_transcript_path()
    run_style_agent(transcript, out)
