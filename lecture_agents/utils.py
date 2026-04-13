"""Shared helpers: env, Gemini calls, JSON parsing, logging."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

LOG = logging.getLogger(__name__)

# After each failed attempt, wait ~these seconds (plus jitter) before the next try.
_RETRY_BACKOFF_SEC = [2, 4, 8, 16, 24, 30]
_MAX_RETRY_ATTEMPTS = 6  # six retries after the first call = up to 7 total attempts

# Default for text + vision agents (style, slides, premise, arc, narration). Override with GEMINI_MODEL.
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_REPO_ROOT: Path | None = None


def repo_root() -> Path:
    global _REPO_ROOT
    if _REPO_ROOT is None:
        _REPO_ROOT = Path(__file__).resolve().parents[1]
    return _REPO_ROOT


def load_env() -> None:
    env_path = repo_root() / ".env"
    load_dotenv(env_path)
    # Fallback: tolerate leading whitespace / minor formatting issues in .env
    if not os.environ.get("GEMINI_API_KEY", "").strip() and env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = s.split("=", 1)[1].strip().strip('"').strip("'")
                break


def get_api_key() -> str:
    load_env()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set it in .env or the environment.")
    return key


def default_model() -> str:
    load_env()
    m = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return m or DEFAULT_GEMINI_MODEL


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.MULTILINE)


def parse_json_from_text(text: str) -> dict[str, Any]:
    """Extract JSON object from model output (handles optional ```json fences)."""
    text = text.strip()
    m = _JSON_FENCE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_text_from_gemini_response(response: Any) -> str:
    """Prefer response.text; fall back to concatenating candidate part texts (SDK edge cases)."""
    t = getattr(response, "text", None)
    if t is not None and str(t).strip():
        return str(t)
    chunks: list[str] = []
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for p in getattr(content, "parts", None) or []:
            pt = getattr(p, "text", None)
            if pt:
                chunks.append(pt)
    return "".join(chunks)


def _genai_client() -> Any:
    """Gemini Developer API client; API key comes from env after load_env / get_api_key."""
    get_api_key()  # ensure .env loaded and key present
    return genai.Client()


def _is_transient_gemini_error(exc: Exception) -> bool:
    """True only for HTTP 503 or UNAVAILABLE (REST status or gRPC), per retry policy."""
    code = getattr(exc, "code", None)
    if code == 503:
        return True
    status = getattr(exc, "status", None)
    if isinstance(status, str) and status.upper() == "UNAVAILABLE":
        return True
    try:
        from google.api_core import exceptions as google_exceptions

        if isinstance(exc, google_exceptions.ServiceUnavailable):
            return True
    except ImportError:
        pass
    try:
        import grpc

        if isinstance(exc, grpc.RpcError) and exc.code() == grpc.StatusCode.UNAVAILABLE:
            return True
    except ImportError:
        pass
    return False


def _sleep_backoff(attempt_index: int) -> None:
    """attempt_index 0..5 maps to backoff 2,4,8,16,24,30s plus jitter."""
    base = _RETRY_BACKOFF_SEC[attempt_index]
    delay = base * random.uniform(0.85, 1.15)
    LOG.warning(
        "Gemini API transient error (503/UNAVAILABLE): sleeping ~%.2fs before retry %d/%d (base=%ds)",
        delay,
        attempt_index + 1,
        _MAX_RETRY_ATTEMPTS,
        base,
    )
    time.sleep(delay)


def call_gemini_text_and_optional_image(
    prompt: str,
    image_path: Path | None = None,
    model_name: str | None = None,
) -> str:
    from google.genai import types

    client = _genai_client()
    model_name = model_name or default_model()

    safety_settings = [
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
    ]
    config = types.GenerateContentConfig(safety_settings=safety_settings)

    for attempt in range(_MAX_RETRY_ATTEMPTS + 1):
        try:
            if image_path is None:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            else:
                image_bytes = image_path.read_bytes()
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_text(text=prompt),
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    ],
                    config=config,
                )

            text = _collect_text_from_gemini_response(response)
            if not text.strip():
                raise RuntimeError(
                    f"Empty Gemini response text. prompt_feedback={getattr(response, 'prompt_feedback', None)!r} "
                    f"candidates={getattr(response, 'candidates', None)!r}"
                )
            return text
        except Exception as e:
            if not _is_transient_gemini_error(e):
                raise
            if attempt >= _MAX_RETRY_ATTEMPTS:
                LOG.error(
                    "Gemini API: giving up after %d attempts (503/UNAVAILABLE): %s",
                    _MAX_RETRY_ATTEMPTS + 1,
                    e,
                )
                raise
            LOG.warning(
                "Gemini API generate_content failed (will retry if transient): %s | attempt %d/%d",
                e,
                attempt + 1,
                _MAX_RETRY_ATTEMPTS + 1,
            )
            _sleep_backoff(attempt)

    raise RuntimeError("Gemini generate_content: unexpected retry loop exit")


def call_gemini_text_only(prompt: str, model_name: str | None = None) -> str:
    return call_gemini_text_and_optional_image(prompt, image_path=None, model_name=model_name)


def pdf_to_slide_images(pdf_path: Path, out_dir: Path, dpi: int = 150) -> int:
    """Rasterize each PDF page to slide_NNN.png. Returns page count."""
    import fitz

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    try:
        for i in range(len(doc)):
            page = doc.load_page(i)
            pix = page.get_pixmap(dpi=dpi)
            out_file = out_dir / f"slide_{i + 1:03d}.png"
            pix.save(str(out_file))
        return len(doc)
    finally:
        doc.close()
