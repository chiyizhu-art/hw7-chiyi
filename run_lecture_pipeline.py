#!/usr/bin/env python3
"""
Homework 7: Agentic Video Lecture Pipeline — end-to-end runner.

Sequence:
1) style.json from transcript (style only)
2) project folder + dirs
3) PDF → PNG slides
4) slide descriptions
5) premise
6) arc
7) narrations
8) TTS → MP3
9) ffmpeg → final MP4
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

from lecture_agents.arc_agent import run_arc_agent
from lecture_agents.narration_agent import run_narration_agent
from lecture_agents.premise_agent import run_premise_agent
from lecture_agents.slide_description_agent import run_slide_description_agent
from lecture_agents.style_agent import run_style_agent
from lecture_agents.tts_agent import run_tts_agent
from lecture_agents.utils import load_env, pdf_to_slide_images, repo_root, setup_logging
from lecture_agents.video_assembler import assemble_video

LOG = logging.getLogger(__name__)

# Actual files in this repo (do not rename)
PDF_FILENAME = "Lecture_17_AI_screenplays.pdf"
TRANSCRIPT_FILENAME = (
    "MGT 575 01-02 (SP26)_  Generative AI and Social Media Lecture 11 Section 2_Captions_English (United States).txt"
)
STYLE_JSON = "style.json"
VIDEO_BASENAME = "Lecture_17_AI_screenplays.mp4"
FINAL_VIDEO_ALIAS = "final_video.mp4"


def main() -> None:
    setup_logging()
    load_env()
    root = repo_root()

    pdf_path = root / PDF_FILENAME
    transcript_path = root / TRANSCRIPT_FILENAME
    style_path = root / STYLE_JSON

    if not pdf_path.is_file():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Missing transcript: {transcript_path}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_dir = root / "projects" / f"project_{stamp}"
    slide_images = project_dir / "slide_images"
    audio_dir = project_dir / "audio"

    slide_desc_path = project_dir / "slide_description.json"
    premise_path = project_dir / "premise.json"
    arc_path = project_dir / "arc.json"
    narration_path = project_dir / "slide_description_narration.json"
    lecture_video = project_dir / VIDEO_BASENAME
    final_video_copy = project_dir / FINAL_VIDEO_ALIAS

    LOG.info("=== STEP 1: Style agent (transcript only) ===")
    run_style_agent(transcript_path, style_path)

    LOG.info("=== STEP 2: Create project folder ===")
    project_dir.mkdir(parents=True, exist_ok=True)
    slide_images.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Project: %s", project_dir)

    LOG.info("=== STEP 3: PDF → slide images ===")
    n_pages = pdf_to_slide_images(pdf_path, slide_images)
    LOG.info("Rendered %d slide PNGs → %s", n_pages, slide_images)

    LOG.info("=== STEP 4: Slide description agent ===")
    run_slide_description_agent(slide_images, slide_desc_path)

    LOG.info("=== STEP 5: Premise agent ===")
    run_premise_agent(slide_desc_path, premise_path)

    LOG.info("=== STEP 6: Arc agent ===")
    run_arc_agent(premise_path, slide_desc_path, arc_path)

    LOG.info("=== STEP 7: Narration agent ===")
    run_narration_agent(
        style_path=style_path,
        premise_path=premise_path,
        arc_path=arc_path,
        slide_description_path=slide_desc_path,
        slide_images_dir=slide_images,
        out_path=narration_path,
    )

    LOG.info("=== STEP 8: TTS (Gemini TTS → MP3; needs ffmpeg for WAV→MP3) ===")
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "ffmpeg not found on PATH. It is required for Gemini TTS (WAV→MP3) and for final video assembly. "
            "Install: brew install ffmpeg"
        )
    run_tts_agent(narration_path, audio_dir)

    LOG.info("=== STEP 9: Video assembly (ffmpeg) ===")
    assemble_video(slide_images, audio_dir, lecture_video)
    shutil.copyfile(lecture_video, final_video_copy)
    LOG.info("Done. Primary: %s", lecture_video)
    LOG.info("Done. Alias copy: %s", final_video_copy)


if __name__ == "__main__":
    main()
