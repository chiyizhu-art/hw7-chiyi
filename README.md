# Homework 7 — Agentic Video Lecture Pipeline

This repository implements a **multi-agent Python pipeline** that turns `Lecture_17_AI_screenplays.pdf` into a **narrated lecture video**. A separate **caption transcript** (style-only) drives speaking style in `style.json`; all slide **content** comes from the PDF and vision agents. The pipeline runs end-to-end with **`python run_lecture_pipeline.py`**, using the **Google Gen AI SDK** (`from google import genai`) for every LLM and TTS step, then **ffmpeg** for audio packaging and final MP4 assembly.

---

## Pipeline steps

1. **Style agent** — reads the transcript **only for delivery** (tone, pacing, fillers, humor, teaching style, transitions) → `style.json`
2. **Project folder** — `projects/project_<timestamp>/` with `slide_images/` and `audio/`
3. **PDF → images** — one PNG per slide (`slide_001.png`, …)
4. **Slide description agent** — per slide: image + **all previous** descriptions → `slide_description.json`
5. **Premise agent** — input: `slide_description.json` → `premise.json`
6. **Arc agent** — input: `premise.json` + `slide_description.json` → `arc.json`
7. **Narration agent** — per slide: image + `style.json` + `premise.json` + `arc.json` + full `slide_description.json` + **all previous narrations** → `slide_description_narration.json` (slide 1 includes self-intro + topic summary)
8. **TTS** — Gemini native speech → WAV → ffmpeg → `audio/slide_NNN.mp3`
9. **Video** — per-slide image + audio (`-shortest`), concat → `Lecture_17_AI_screenplays.mp4` + copy `final_video.mp4`

---

## Repository layout (submission)

| Path | Role |
|------|------|
| `run_lecture_pipeline.py` | Single entrypoint |
| `lecture_agents/` | `style_agent`, `slide_description_agent`, `premise_agent`, `arc_agent`, `narration_agent`, `tts_agent`, `video_assembler`, `utils` |
| `Lecture_17_AI_screenplays.pdf` | Source deck |
| `style.json` | Speaking style (not lecture content) |
| `projects/project_*/` | Example **JSON** artifacts only in this submission branch (no `slide_images/`, `audio/`, or `.mp4` checked in) |

**Sample JSON folder:** `projects/project_20260412_235544/` contains `premise.json`, `arc.json`, `slide_description.json`, and `slide_description_narration.json`. The narration file here is a **compact reconstruction** from slide descriptions so the repo stays small without a full re-run; a complete local run overwrites it with **model-generated** narrations.

---

## Setup

```bash
cd /path/to/hw7
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/verify_genai_import.py
```

Install **ffmpeg** and ensure it is on your `PATH` (required for TTS MP3 encoding and final video).

### Environment variables (`.env`)

Copy `.env.example` to `.env` and set:

```
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash
```

Optional: `GEMINI_TTS_MODEL`, `GEMINI_TTS_VOICE` (see Google [speech generation](https://ai.google.dev/gemini-api/docs/speech-generation) docs).

---

## Run

```bash
python run_lecture_pipeline.py
```

Each run creates a **new** `projects/project_YYYYMMDD_HHMMSS/` with fresh images, audio, and video. **Images, audio, and video are excluded from version control** (see `.gitignore`); only commit lightweight JSON if you want to preserve a sample run.

---

## Design explanation

A **single monolithic prompt** would struggle to hold global lecture intent, per-slide visuals, and coherent speech across eighteen slides. This homework uses a **multi-agent pipeline** so each step has a clear contract:

- **Premise** summarizes *what* the deck is about from structured slide descriptions.
- **Arc** plans *how* the story should unfold across slides, conditioned on that premise.
- **Slide descriptions** accumulate **visual context** so later slides are not interpreted in isolation.
- **Narration** consumes **style + premise + arc + all slide text + prior narrations**, so delivery stays consistent with the inferred instructor voice and the planned arc.

That **hierarchical structure** (premise → arc → slide-level detail → narration) matches how human instructors outline, then drill down, then speak—while keeping each Gemini call focused and gradeable.

---

## Troubleshooting

- **`from google import genai` fails:** run `bash scripts/fix_genai_environment.sh` (see script comments). Never `pip install google`.
- **GenAI import check:** `python scripts/verify_genai_import.py` should print `GenAI import OK`.

---

## Submission checklist

- [ ] `pip install -r requirements.txt` succeeds  
- [ ] `python scripts/verify_genai_import.py` prints **GenAI import OK**  
- [ ] `python run_lecture_pipeline.py` completes locally (requires **ffmpeg** + valid **GEMINI_API_KEY**)  
- [ ] Required files present: `run_lecture_pipeline.py`, `Lecture_17_AI_screenplays.pdf`, non-empty `style.json`, `lecture_agents/*.py`, sample `projects/project_*/` JSON  
- [ ] No large binaries committed: **no** `slide_images/`, **no** `audio/`, **no** `*.mp4` (per `.gitignore`)  
- [ ] `.env` **not** committed (use `.env.example` only in repo)
