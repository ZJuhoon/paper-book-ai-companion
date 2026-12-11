# 纸书智伴 · Paper-Book AI Companion

A multimodal pipeline that turns a **physical picture book** into an animated, narrated, and
**interactive** reading experience.

Import a picture-book PDF (or images / DOCX / EPUB) and the system runs a full production
chain: page-level text + image extraction → dual-model visual observation → *grounded* story
adaptation → cross-page scene continuity → director-style shot planning → parallel illustration,
image-to-video and narration → FFmpeg composition → a searchable index → a browser reader with
look-up, ask-a-question and click-to-identify.

> Built for the *AI+* student innovation competition (2026). This repository contains the
> application source, the technical write-up and UI screenshots. Generated media, solver caches
> and the source picture book are **not** included.

---

## Pipeline

```
PDF / images / DOCX / EPUB
        │
        ▼
[ import ]  page text + page image + red-highlight extraction + OCR
        │
        ▼
[ grounded story ]  two VLM observers work in parallel; only facts both agree on (or that do
        │           not conflict) enter the story; conflicts are logged, never silently resolved.
        │           story JSON must cover every source page exactly once (page-coverage check)
        ▼
[ scene continuity ]  per page: time, place, visible weather, lighting, transition evidence
        │
        ▼
[ director ]  whole-book shot plan: framing, action, camera motion, duration weight, scene
        │      changes, image prompt + motion prompt per shot (structurally validated)
        ▼
[ media agents ]  illustrations · image-to-video shots · TTS narration   (parallel)
        │
        ▼
[ compose ]  FFmpeg: shot stitching, subtitle cues / VTT, static reading pages, cover
        │
        ▼
[ index ]  frame sampling + perceptual hash + object boxes + SQLite cache
        │
        ▼
[ reader ]  find-a-scene · find-text · click-to-identify · voice Q&A · voice commands
```

---

## What makes it more than an API wrapper

| Mechanism | Where it lives |
|---|---|
| **Two-evidence grounding** — story must cite both page text and visual observation; details without visual evidence are marked as inference and not written as fact | `app/agents/grounded_story.py` |
| **Structural validation** — page coverage, order, shot-count bounds, framing whitelist, weight range; three retries then a deterministic fallback | `grounded_story._parse_story`, `director_plan._validate` |
| **Cross-page consistency chain** — book-level visual brief → adjacent-page style reference → scene state hand-off → first/last-frame anchoring between shots | `visual_style.py`, `scene_continuity.py`, `director_plan.py` |
| **Review → feedback → revision loop** — visual reviewers emit `issues`; the orchestrator records a hand-off and the producer rewrites the prompt and regenerates | `book_vision.py`, `book_pipeline.generate()` |
| **Resumable, auditable runs** — `manifest.json` stores model names, prompt versions, per-page artefacts, trace (stage / duration / result) and hand-offs, so a single generation can be reconstructed | `pipeline/book_output.py` |
| **Deterministic degradation** — video timeout (10 min), policy refusal, review failure and missing cache each have a defined fallback (local Ken-Burns style motion, first-shot fallback, on-demand identification) instead of breaking the chain | `book_pipeline.py` |
| **Multi-level local cache** — book text keyed by size+mtime, visual observation by image hash+model, click-identification by frame hash+grid, object boxes by page+hash, narration by voice+text hash | `services/library_db.py` |

---

## Architecture

| Layer | Responsibility | Main code |
|---|---|---|
| Web | bookshelf, import, generation centre, reader (movie / static page), cursor, subtitle, glyph-origin cards | `app/web/`, `app/services/story_tts_server.py` |
| Orchestration | fixed-stage DAG, trace, hand-offs, cancellation, failure persistence | `app/pipeline/book_pipeline.py` |
| Reasoning agents | story, scene continuity, visual style, director, vision QA | `app/agents/` |
| Model adapters | LLM · VLM · text-to-image · image-to-video · TTS · ASR, with polling and retry | `app/media_agents/`, `app/interaction/` |
| Interaction | evidence retrieval, scene location, subtitle search, frame Q&A, click identification | `app/interaction/book_questions.py` |
| Import | PDF / image / archive / DOCX / EPUB / HTML parsing, scan enhancement, OCR) | `app/pipeline/local_book.py`, `book_import.py` |
| Storage | SQLite: books, identification results, page objects, visual hints, reading history | `app/services/library_db.py` |

---

## Quick start

Requires **Python 3.12** (64-bit) and **FFmpeg** on `PATH`.

```bash
cd demo
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.local.example .env.local      # then fill in your own keys
.venv\Scripts\python.exe main.py
```

Open <http://127.0.0.1:5000/>. Generation is **not** started automatically — you import a book
and start it from the generation centre.

### Configuration

Keys are read from the environment first, then from `demo/.env.local`:

```
DEEPSEEK_API_KEY=      # LLM
ARK_API_KEY=           # Seedream image, Seedance video, Seed TTS
DOUBAO_VOICE_API_KEY=  # voice cloning / preview
```

Model names and endpoints are overridable in `app/services/config.py`, so the reasoning layer can
be re-pointed at another provider without touching business code.

> No credentials are committed in this repository, and none should be. `.env.local` is ignored.

---

## Repository layout

```
demo/
  main.py                     entry point (Flask app, 127.0.0.1:5000)
  requirements.txt
  .env.local.example          empty credential template
  app/
    agents/                   story · scene continuity · visual style · director · vision QA
    pipeline/                 import · generation · composition · movie index · readiness
    interaction/              Q&A, scene location, ASR commands, voice speech
    media_agents/             image · video · TTS · ASR · audio/music adapters
    services/                 Flask server, config, SQLite library, voice preview
    web/                      pages, CSS, JS (reader, bookshelf, generation centre)
docs/
  项目说明书正文.md            technical write-up (Chinese)
  SUBMISSION_README_zh.md     original submission readme (Chinese)
assets/screenshots/           reader and workflow screenshots
```

---

## Screenshots

**Bookshelf**

![Bookshelf](assets/screenshots/01_bookshelf.png)

**Import a picture book**

![Import](assets/screenshots/02_import_book.png)

**Generation centre**

![Generation centre](assets/screenshots/03_generation_center.png)

**Reader — movie mode**

![Reader movie mode](assets/screenshots/04_reading_movie_mode.png)

**Reader — ask a question about the current page**

![Reader Q&A](assets/screenshots/05_reading_qa.png)

**Reader — static picture-book mode**

![Reader static mode](assets/screenshots/06_reading_static_pages.png)

---

## Honest limitations

These are design boundaries, stated deliberately:

- **Fixed DAG, not autonomous agents.** The orchestrator schedules a predetermined sequence; there
  is no bidding or negotiation between agents.
- **Quality-review loop is code-complete but gated.** `BOOK_QUALITY_REVIEW` / `BOOK_STORY_AUDIT`
  control it; one demo batch ran with it on, another with it off (`review: disabled`,
  all review records `skipped`).
- **Reviewer stages do not guarantee quality.** They raise issues; whether the regenerated output
  is better is judged per run in `manifest.json`, not claimed here.
- **Structural model, not physical simulation.** Time/weather/lighting continuity is inferred from
  page evidence; it cannot invent evidence it cannot see.
- **Demo media excluded.** Generated videos, page images, the source picture book and the SQLite
  cache are not in this repository (size and source rights). Regenerating requires your own API
  credentials.

## Stack

Python 3.12 · Flask · PyMuPDF · Pillow · OpenCV · FFmpeg · SQLite ·
DeepSeek (LLM) · Seedream (text-to-image) · Seedance (image-to-video) · Seed TTS · Seed ASR
