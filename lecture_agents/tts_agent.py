"""Text-to-speech: one MP3 per slide via Gemini TTS (preview), WAV→MP3 with ffmpeg."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from lecture_agents.utils import DEFAULT_GEMINI_MODEL, get_api_key, load_json

LOG = logging.getLogger(__name__)

DEFAULT_TTS_VOICE = "Charon"  # informative / lecture-friendly


def _tts_model() -> str:
    # Default matches other agents; if the API rejects AUDIO for this model, set GEMINI_TTS_MODEL
    # to a speech-capable id from the Gemini TTS docs (e.g. models/gemini-2.5-flash-preview-tts).
    return os.environ.get("GEMINI_TTS_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def _tts_voice() -> str:
    return os.environ.get("GEMINI_TTS_VOICE", DEFAULT_TTS_VOICE).strip() or DEFAULT_TTS_VOICE


def _write_wav(path: Path, pcm: bytes, *, channels: int = 1, rate: int = 24000, sample_width: int = 2) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(pcm)


def _wav_to_mp3(wav: Path, mp3: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "4",
            str(mp3),
        ],
        check=True,
    )


def _synthesize_slide_to_wav(client: genai.Client, text: str, model: str, voice: str, wav_out: Path) -> None:
    prompt = (
        "You are voicing a university lecture slide. Read the narration below naturally and clearly. "
        "Do not add meta-commentary, introductions, or disclaimers—only speak the narration.\n\n"
        f"{text}"
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice),
                )
            ),
        ),
    )
    cand = response.candidates
    if not cand:
        raise RuntimeError("Gemini TTS returned no candidates")
    parts = cand[0].content.parts
    if not parts:
        raise RuntimeError("Gemini TTS returned no parts")
    part = parts[0]
    if not part.inline_data or not part.inline_data.data:
        raise RuntimeError("Gemini TTS returned no audio bytes")
    _write_wav(wav_out, part.inline_data.data)


def run_tts_agent(narration_json: Path, audio_dir: Path) -> None:
    data = load_json(narration_json)
    slides: list[dict[str, Any]] = data.get("slides") or []
    if not slides:
        raise ValueError(f"No slides in {narration_json}")

    audio_dir.mkdir(parents=True, exist_ok=True)
    model = _tts_model()
    voice = _tts_voice()
    get_api_key()
    client = genai.Client()

    LOG.info("TTS (Gemini): model=%s voice=%s slides=%d", model, voice, len(slides))
    for s in slides:
        idx = int(s["slide_index"])
        text = (s.get("narration_text") or "").strip()
        if not text:
            raise ValueError(f"Empty narration_text for slide {idx}")
        out_mp3 = audio_dir / f"slide_{idx:03d}.mp3"
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / f"slide_{idx:03d}.wav"
            LOG.info("TTS: slide %03d", idx)
            _synthesize_slide_to_wav(client, text, model, voice, wav_path)
            _wav_to_mp3(wav_path, out_mp3)
    LOG.info("TTS: wrote audio to %s", audio_dir)
