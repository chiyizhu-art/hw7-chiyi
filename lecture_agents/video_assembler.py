"""Assemble slide images + per-slide audio into one MP4 via ffmpeg."""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from pathlib import Path

LOG = logging.getLogger(__name__)

_SLIDE_NAME = re.compile(r"^slide_(\d+)\.png$", re.IGNORECASE)


def _list_slides_pair(slide_images_dir: Path, audio_dir: Path) -> list[tuple[int, Path, Path]]:
    pairs: list[tuple[int, Path, Path]] = []
    for png in sorted(slide_images_dir.glob("slide_*.png")):
        m = _SLIDE_NAME.match(png.name)
        if not m:
            continue
        idx = int(m.group(1))
        mp3 = audio_dir / f"slide_{idx:03d}.mp3"
        if not mp3.is_file():
            raise FileNotFoundError(f"Missing audio for slide {idx}: {mp3}")
        pairs.append((idx, png, mp3))
    pairs.sort(key=lambda x: x[0])
    if not pairs:
        raise FileNotFoundError(f"No slide/audio pairs under {slide_images_dir} / {audio_dir}")
    return pairs


def _run(cmd: list[str]) -> None:
    LOG.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def assemble_video(
    slide_images_dir: Path,
    audio_dir: Path,
    output_mp4: Path,
    *,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    pairs = _list_slides_pair(slide_images_dir, audio_dir)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=yuv420p"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        seg_paths: list[Path] = []
        for i, (_, img, aud) in enumerate(pairs, start=1):
            seg = tmp_path / f"seg_{i:03d}.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-framerate",
                "1",
                "-i",
                str(img),
                "-i",
                str(aud),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                str(seg),
            ]
            _run(cmd)
            seg_paths.append(seg)

        list_file = tmp_path / "concat.txt"
        lines = []
        for seg in seg_paths:
            # concat demuxer needs escaped paths
            p = seg.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{p}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        _run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                str(output_mp4),
            ]
        )

    LOG.info("Final video: %s", output_mp4)
    return output_mp4
