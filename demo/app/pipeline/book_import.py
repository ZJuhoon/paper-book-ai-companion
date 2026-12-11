"""Import local picture books, read scanned pages, and translate page text."""

from __future__ import annotations

import base64
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import re

import pymupdf as fitz
from PIL import Image, ImageEnhance, ImageOps
import requests

from config import image_analysis_url, image_api_key, image_model
from config import simple_story_writer_url, simple_story_writer_api_key, simple_story_writer_model
import local_book
import library_db


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "dateset"
USER_BOOKS = LIBRARY / "uploads"
TRANSLATIONS = LIBRARY / "translations"
ALLOWED_UPLOADS = local_book.SUPPORTED


def _configured(url: str) -> bool:
    return bool(url and url != "xxxx" and url.startswith(("http://", "https://")))


def _book_path(slug: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        raise ValueError("无效书目 ID")
    try:
        local_book.load(slug)
        return local_book.ROOT / slug
    except FileNotFoundError:
        pass
    pdf = LIBRARY / f"{slug}.pdf"
    if pdf.is_file():
        return pdf
    folder = LIBRARY / slug
    if (folder / "index.md").is_file():
        return folder
    html = LIBRARY / f"{slug}.html"
    if html.is_file():
        return html
    for suffix in ALLOWED_UPLOADS:
        path = USER_BOOKS / f"{slug}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(slug)


def list_books() -> list[dict]:
    records = json.loads((LIBRARY / "sources.json").read_text(encoding="utf-8")) if (LIBRARY / "sources.json").exists() else {}
    books = []
    if local_book.ROOT.exists():
        for folder in sorted(local_book.ROOT.iterdir()):
            if folder.is_dir():
                try:
                    item = local_book.load(folder.name)
                    books.append({"id": item["id"], "title": item["title"], "format": item["format"], "source": "本地导入", "license": "由上传者确认"})
                except (FileNotFoundError, ValueError, KeyError):
                    continue
    for slug, info in records.items():
        try:
            path = _book_path(slug)
        except FileNotFoundError:
            continue
        books.append({"id": slug, "title": slug.replace("-", " ").title(), "format": "bookdash" if path.is_dir() else path.suffix[1:], "source": info.get("source_page"), "license": info.get("license")})
    if USER_BOOKS.exists():
        for path in sorted(USER_BOOKS.iterdir()):
            if path.suffix.lower() in ALLOWED_UPLOADS:
                books.append({"id": path.stem, "title": path.stem.replace("-", " ").title(), "format": path.suffix[1:], "source": "本地导入", "license": "由上传者确认"})
    return books


def _markdown_pages(path: Path) -> list[dict]:
    raw = (path / "index.md").read_text(encoding="utf-8-sig")
    matches = list(re.finditer(r"!\[([^]]*)\]\([^)]*/(\d{2}\.jpg)\)", raw))
    pages = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        text = raw[match.end():end].strip()
        pages.append({"index": i, "original": text, "illustration_hint": match.group(1), "image_url": f"/api/library/{path.name}/page/{i}/image", "method": "source text"})
    return pages


class _PlainHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1
        elif tag in {"p", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _html_pages(path: Path) -> list[dict]:
    parser = _PlainHTML()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    text = re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()
    start = text.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    end = text.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if start >= 0:
        text = text[text.find("\n", start) + 1:end if end >= 0 else None].strip()
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pages, chunk = [], ""
    for paragraph in paragraphs:
        if chunk and len(chunk) + len(paragraph) > 1200:
            pages.append({"index": len(pages), "original": chunk.strip(), "image_url": None, "method": "source text"})
            chunk = ""
        chunk += paragraph + "\n\n"
    if chunk.strip():
        pages.append({"index": len(pages), "original": chunk.strip(), "image_url": None, "method": "source text"})
    return pages


def _pdf_page_text(page) -> str:
    text = page.get_text("text").strip()
    replacement_ratio = text.count("\ufffd") / max(len(text), 1)
    return text if len(text) >= 25 and replacement_ratio < 0.05 else ""


def _vision_ocr(image_bytes: bytes) -> str:
    if not _configured(image_analysis_url):
        raise RuntimeError("尚未配置 IMAGE_ANALYSIS_URL，无法识别扫描页")
    encoded = base64.b64encode(image_bytes).decode("ascii")
    response = requests.post(
        image_analysis_url,
        headers={"Authorization": f"Bearer {image_api_key}", "Content-Type": "application/json"},
        json={"model": image_model, "temperature": 0, "messages": [
            {"role": "system", "content": "You are an OCR transcriber. Read all visible book text in reading order. Preserve the original language. Return only the transcription; never invent missing words."},
            {"role": "user", "content": [{"type": "text", "text": "Transcribe this page. Old typefaces may be present."}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}]},
        ]}, timeout=90,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def _enhance_scan(image_bytes: bytes) -> bytes:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    if image.width < 1600:
        image = image.resize((1600, round(image.height * 1600 / image.width)), Image.Resampling.LANCZOS)
    gray = ImageOps.grayscale(image)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Sharpness(gray).enhance(1.4)
    output = BytesIO()
    gray.save(output, format="PNG")
    return output.getvalue()


def page_image(slug: str, index: int) -> bytes:
    path = _book_path(slug)
    if path.parent == local_book.ROOT:
        manifest = local_book.load(slug)
        if not 0 <= index < len(manifest["pages"]) or not manifest["pages"][index]["image"]:
            raise IndexError(index)
        return (path / manifest["pages"][index]["image"]).read_bytes()
    if path.is_dir():
        image = path / f"{index + 1:02}.jpg"
        if not image.is_file():
            raise IndexError(index)
        return image.read_bytes()
    if path.suffix.lower() == ".pdf":
        with fitz.open(path) as document:
            if not 0 <= index < len(document):
                raise IndexError(index)
            return document[index].get_pixmap(matrix=fitz.Matrix(1.6, 1.6)).tobytes("png")
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and index == 0:
        return path.read_bytes()
    raise IndexError(index)


def _read_book_pages(slug: str, *, recognize: bool = False, recognize_index: int | None = None) -> list[dict]:
    path = _book_path(slug)
    if path.parent == local_book.ROOT:
        manifest = local_book.load(slug)
        pages = []
        for item in manifest["pages"]:
            page = dict(item)
            page["image_url"] = f"/api/library/{slug}/page/{page['index']}/image" if page["image"] else None
            if recognize and page["image"] and recognize_index in (None, page["index"]):
                text = _vision_ocr(_enhance_scan((path / page["image"]).read_bytes()))
                if text:
                    page["original"], page["method"] = text, "enhanced OCR"
                    local_book.save_page(slug, page["index"], text, False)
            pages.append(page)
        return pages
    if path.is_dir():
        return _markdown_pages(path)
    if path.suffix.lower() == ".html":
        return _html_pages(path)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        text = _vision_ocr(_enhance_scan(path.read_bytes())) if recognize and recognize_index in (None, 0) else ""
        return [{"index": 0, "original": text, "image_url": f"/api/library/{slug}/page/0/image", "method": "OCR" if text else "needs OCR"}]
    pages = []
    with fitz.open(path) as document:
        for index, page in enumerate(document):
            text = _pdf_page_text(page)
            method = "PDF text" if text else "needs OCR"
            if recognize and recognize_index in (None, index):
                recognized = _vision_ocr(_enhance_scan(page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")))
                if recognized:
                    text, method = recognized, "enhanced OCR"
            pages.append({"index": index, "original": text, "image_url": f"/api/library/{slug}/page/{index}/image", "method": method})
    return pages


def book_pages(slug: str, *, recognize: bool = False, recognize_index: int | None = None) -> list[dict]:
    """Reuse saved transcription while the source document is unchanged."""
    path = _book_path(slug)
    source = path / ("manifest.json" if path.parent == local_book.ROOT else "index.md") if path.is_dir() else path
    stat = source.stat()
    signature = f"{stat.st_size}:{stat.st_mtime_ns}"
    if not recognize:
        cached = library_db.get(slug, signature)
        if cached is not None:
            return cached
    pages = _read_book_pages(slug, recognize=recognize, recognize_index=recognize_index)
    # OCR on one page must not discard other corrected pages in the cache.
    if recognize:
        previous = library_db.get(slug, signature)
        if previous and len(previous) == len(pages):
            for index, page in enumerate(pages):
                if recognize_index is not None and index != recognize_index:
                    pages[index] = previous[index]
                elif not page.get("original") and previous[index].get("original"):
                    pages[index] = previous[index]
        stat = source.stat()
        signature = f"{stat.st_size}:{stat.st_mtime_ns}"
    library_db.put(slug, signature, pages)
    return pages


def translate_page(slug: str, index: int, target_language: str, original: str) -> dict:
    _book_path(slug)
    if not 0 <= index < len(book_pages(slug)):
        raise IndexError(index)
    if not original.strip():
        raise ValueError("原文为空，请先识别或手动校正")
    if not target_language.strip() or len(target_language) > 50:
        raise ValueError("请提供目标语言")
    if not _configured(simple_story_writer_url):
        raise RuntimeError("尚未配置 SIMPLE_STORY_WRITER_URL，无法调用翻译模型")
    response = requests.post(
        simple_story_writer_url,
        headers={"Authorization": f"Bearer {simple_story_writer_api_key}", "Content-Type": "application/json"},
        json={"model": simple_story_writer_model, "temperature": 0.2, "messages": [
            {"role": "system", "content": "You translate children's picture books. Preserve meaning, names, reading level and page boundaries. Return only the translation. Do not add facts or omit uncertain text."},
            {"role": "user", "content": f"Translate the following page into {target_language}. Original:\n{original}"},
        ]}, timeout=90,
    )
    response.raise_for_status()
    translated = response.json()["choices"][0]["message"]["content"].strip()
    output_dir = TRANSLATIONS / slug
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_language = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff-]", "_", target_language)[:50]
    record = {"book": slug, "page": index, "target_language": target_language, "original": original, "translation": translated, "model": simple_story_writer_model, "reviewed": False}
    (output_dir / f"{safe_language}_{index + 1:03}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record
