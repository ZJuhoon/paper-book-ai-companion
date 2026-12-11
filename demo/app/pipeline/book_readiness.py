"""Run the first book-level OCR and grounded-script smoke test."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import threading

from book_import import LIBRARY, book_pages, _configured
from config import image_analysis_url, image_api_key, simple_story_writer_url, simple_story_writer_api_key
from grounded_story import generate_book_story
import local_book


JOBS = LIBRARY / "test_jobs"
_pool = ThreadPoolExecutor(max_workers=1)
_lock = threading.Lock()
_io_lock = threading.Lock()


def readiness(slug: str) -> dict:
    pages = book_pages(slug)
    has_transcript = (LIBRARY / slug / "index.md").is_file()
    missing = [] if has_transcript else [page["index"] + 1 for page in pages if not page["original"].strip()]
    visual_ready = _configured(image_analysis_url) and image_api_key not in {"", "xxxx"}
    text_ready = _configured(simple_story_writer_url) and simple_story_writer_api_key not in {"", "xxxx"}
    return {"book": slug, "pages": len(pages), "missing_text_pages": missing,
            "visual_api_ready": visual_ready, "text_api_ready": text_ready,
            "can_run": text_ready and (not missing or visual_ready),
            "scope": "整本 OCR + 有原书页码依据的故事稿；此检查只验证配置存在，不验证账户余额。视频、TTS、ASR 尚未接入此测试入口"}


def _path(job_id: str) -> Path:
    if not job_id.startswith("book-") or not job_id[5:].isdigit():
        raise FileNotFoundError(job_id)
    return JOBS / f"{job_id}.json"


def _write(job: dict) -> None:
    with _io_lock:
        JOBS.mkdir(parents=True, exist_ok=True)
        path = _path(job["id"])
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)


def get_job(job_id: str) -> dict:
    with _io_lock:
        path = _path(job_id)
        if not path.is_file():
            raise FileNotFoundError(job_id)
        return json.loads(path.read_text(encoding="utf-8"))


def _run(job: dict) -> None:
    try:
        job.update(status="running", stage="OCR", completed=0)
        _write(job)
        slug = job["book"]
        pages = book_pages(slug)
        has_transcript = (LIBRARY / slug / "index.md").is_file()
        for page in pages:
            if not has_transcript and not page["original"].strip():
                result = book_pages(slug, recognize=True, recognize_index=page["index"])[page["index"]]
                if not result["original"].strip():
                    raise ValueError(f"第 {page['index'] + 1} 页 OCR 未识别到文字，请校对后重试")
                if (local_book.ROOT / slug).is_dir():
                    local_book.save_page(slug, page["index"], result["original"], False)
            job["completed"] += 1
            _write(job)
        job["stage"] = "故事稿"
        _write(job)
        story = generate_book_story(slug, job["language"])
        job.update(status="complete", stage="完成", story=story)
    except Exception as exc:
        job.update(status="failed", error=str(exc))
    finally:
        _write(job)


def start(slug: str, language: str = "简体中文") -> dict:
    if not language.strip() or len(language) > 50:
        raise ValueError("请提供目标语言")
    ready = readiness(slug)
    if not ready["can_run"]:
        raise RuntimeError("接口未就绪：请设置 DEEPSEEK_API_KEY；扫描页还需要支持视觉输入的模型")
    with _lock:
        job_id = "book-" + datetime.now().strftime("%Y%m%d%H%M%S%f")
        job = {"id": job_id, "book": slug, "language": language, "status": "queued", "stage": "排队", "completed": 0, "total": ready["pages"]}
        _write(job)
        _pool.submit(_run, job)
    return {"id": job_id, "status": "queued"}
