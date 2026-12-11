"""Safe, page-preserving imports and local book preparation."""

from __future__ import annotations

from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZipFile, BadZipFile
import xml.etree.ElementTree as ET

import pymupdf
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1] / "dateset" / "imports"
SUPPORTED = {".pdf"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
MAX_BYTES = 80 * 1024 * 1024
MAX_PAGES = 150
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1
        elif tag in {"p", "div", "h1", "h2", "h3", "br", "li"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文本编码")


def _plain_html(data: bytes) -> str:
    parser = _Text()
    parser.feed(_decode_text(data))
    return re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()


def _chunks(text: str, size: int = 1100) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    pages, current = [], ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) > size:
            pages.append(current.strip())
            current = ""
        current += paragraph + "\n\n"
    if current.strip():
        pages.append(current.strip())
    return pages


def _marked_pages(text: str) -> list[str] | None:
    """Preserve explicit page markers in text or Markdown exports."""
    markers = list(re.finditer(r"(?im)^\s*(?:===\s*PAGE\s+(\d+)\s*===|##\s*Page\s+(\d+))\s*$", text))
    if len(markers) < 2:
        return None
    numbers = [int(match.group(1) or match.group(2)) for match in markers]
    if numbers != list(range(1, len(numbers) + 1)):
        return None
    return [text[match.end():markers[i + 1].start() if i + 1 < len(markers) else len(text)].strip()
            for i, match in enumerate(markers)]


def _html_pages(data: bytes) -> list[str]:
    html = _decode_text(data)
    sections = re.findall(r'<section\b[^>]*\bdata-book-page=["\']\d+["\'][^>]*>(.*?)</section\s*>',
                          html, flags=re.I | re.S)
    if len(sections) >= 2:
        return [_plain_html(section.encode('utf-8')) for section in sections]
    return _chunks(_plain_html(data))


def _safe_archive(zf: ZipFile):
    items = zf.infolist()
    if len(items) > 1000 or sum(i.file_size for i in items) > 300 * 1024 * 1024:
        raise ValueError("压缩包内容过大")
    for item in items:
        name = PurePosixPath(item.filename.replace("\\", "/"))
        if name.is_absolute() or ".." in name.parts or item.file_size > MAX_BYTES:
            raise ValueError("压缩包包含不安全的路径或大文件")
    return items


def _natural(path: str):
    return [int(x) if x.isdigit() else x.casefold() for x in re.split(r"(\d+)", path)]


def _image_pages(data: bytes, label: str):
    try:
        with Image.open(BytesIO(data)) as image:
            for frame in ImageSequence.Iterator(image):
                if frame.width * frame.height > MAX_PIXELS:
                    raise ValueError("图片像素过大")
                rgb = ImageOps.exif_transpose(frame).convert("RGB")
                rgb.thumbnail((1800, 2400), Image.Resampling.LANCZOS)
                out = BytesIO()
                rgb.save(out, "PNG", optimize=True)
                yield {"original": "", "method": "needs OCR", "source": label, "image": out.getvalue()}
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"无法读取图片：{label}") from exc


def _pdf_pages(data: bytes):
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("加密 PDF 请先解锁")
            if len(doc) > MAX_PAGES:
                raise ValueError("页数超过上限")
            for i, page in enumerate(doc):
                pix = page.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False)
                if pix.width * pix.height > MAX_PIXELS:
                    raise ValueError("PDF 页面像素过大")
                raw = page.get_text("text").strip()
                text = raw if len(raw) >= 10 and raw.count("\ufffd") / max(1, len(raw)) < .05 else ""
                red_terms = []
                for block in page.get_text('dict')['blocks']:
                    for line in block.get('lines', []):
                        for span in line['spans']:
                            color = int(span['color'])
                            red, green, blue = color >> 16 & 255, color >> 8 & 255, color & 255
                            term = span['text'].strip()
                            if (red > 120 and red > green * 1.3 and red > blue * 1.3
                                    and span['bbox'][1] < page.rect.height * .86 and term):
                                red_terms.append(term)
                yield {"original": text, "method": "PDF text" if text else "needs OCR", "source": f"PDF 第 {i+1} 页", "image": pix.tobytes("png"), "source_red_terms": sorted(set(red_terms))}
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
        raise ValueError("无效 PDF") from exc


def _docx_pages(data: bytes):
    with ZipFile(BytesIO(data)) as zf:
        _safe_archive(zf)
        try:
            root = ET.fromstring(zf.read("word/document.xml"))
        except (KeyError, ET.ParseError) as exc:
            raise ValueError("无效 DOCX") from exc
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        pages, current = [], []
        for paragraph in root.findall(".//w:p", ns):
            if paragraph.find(".//w:pageBreakBefore", ns) is not None or any(
                br.attrib.get(f'{{{ns["w"]}}}type') == 'page'
                for br in paragraph.findall('.//w:br', ns)
            ):
                pages.append('\n\n'.join(current).strip())
                current = []
            text = ''.join(t.text or '' for t in paragraph.findall('.//w:t', ns))
            if text.strip():
                current.append(text.strip())
        if pages:
            pages.append('\n\n'.join(current).strip())
            return pages
        return _chunks('\n\n'.join(current))


def _epub_pages(data: bytes):
    with ZipFile(BytesIO(data)) as zf:
        _safe_archive(zf)
        try:
            container = ET.fromstring(zf.read("META-INF/container.xml"))
            opf_name = container.find(".//{*}rootfile").attrib["full-path"]
            opf = ET.fromstring(zf.read(opf_name))
            base = PurePosixPath(opf_name).parent
            manifest = {e.attrib["id"]: e.attrib for e in opf.findall(".//{*}manifest/{*}item")}
            ids = [e.attrib["idref"] for e in opf.findall(".//{*}spine/{*}itemref")]
            texts = [_plain_html(zf.read(str(base / manifest[i]["href"]))) for i in ids if i in manifest]
        except (KeyError, AttributeError, ET.ParseError, BadZipFile) as exc:
            raise ValueError("无效 EPUB") from exc
    return texts


def prepare(slug: str, filename: str, data: bytes) -> dict:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError("不支持此文件格式")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("文件为空或超过 80 MB")
    if not re.fullmatch(r"upload-[0-9]+", slug):
        raise ValueError("无效书目 ID")
    pages = []
    if suffix == ".pdf":
        pages.extend(_pdf_pages(data))
    elif suffix in IMAGE_TYPES:
        pages.extend(_image_pages(data, filename))
    elif suffix in {".zip", ".cbz"}:
        try:
            with ZipFile(BytesIO(data)) as zf:
                items = _safe_archive(zf)
                names = sorted((i.filename for i in items if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in IMAGE_TYPES), key=_natural)
                if not names:
                    raise ValueError("压缩包中没有可用图片")
                for name in names:
                    pages.extend(_image_pages(zf.read(name), name))
                    if len(pages) > MAX_PAGES:
                        raise ValueError("页数超过上限")
        except BadZipFile as exc:
            raise ValueError("无效 ZIP/CBZ") from exc
    else:
        if suffix == ".docx":
            texts = _docx_pages(data)
        elif suffix == ".epub":
            texts = _epub_pages(data)
        elif suffix in {".html", ".htm"}:
            texts = _html_pages(data)
        else:
            plain = _decode_text(data)
            texts = _marked_pages(plain) or _chunks(plain)
        pages = [{"original": text, "method": "source text", "source": filename} for text in texts]
    return _write_pages(slug, Path(filename).stem, suffix[1:], filename, pages)


def prepare_images(slug: str, files: list[tuple[str, bytes]], title: str = "") -> dict:
    """Import ordered image files as one book."""
    if not re.fullmatch(r"upload-[0-9]+", slug):
        raise ValueError("无效书目 ID")
    if not files or len(files) > MAX_PAGES:
        raise ValueError("图片页数必须在 1 到 150 页之间")
    if sum(len(data) for _, data in files) > MAX_BYTES:
        raise ValueError("整本图片总大小超过 80 MB")
    pages = []
    for filename, data in sorted(files, key=lambda pair: _natural(pair[0])):
        if Path(filename).suffix.lower() not in IMAGE_TYPES or not data:
            raise ValueError("多文件导入仅支持图片")
        pages.extend(_image_pages(data, filename))
        if len(pages) > MAX_PAGES:
            raise ValueError("页数超过上限")
    book_title = title.strip()[:100] or Path(files[0][0]).stem
    return _write_pages(slug, book_title, "images", ", ".join(name for name, _ in files), pages)


def _write_pages(slug: str, title: str, format_name: str,
                 original_filename: str, pages: list[dict]) -> dict:
    if not pages or len(pages) > MAX_PAGES:
        raise ValueError("没有可用页面或页数超过 150")
    folder = ROOT / slug
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    for i, page in enumerate(pages):
        image = page.pop("image", None)
        if image is not None:
            (folder / f"{i+1:04}.png").write_bytes(image)
        records.append({"index": i, **page, "image": f"{i+1:04}.png" if image is not None else None, "reviewed": False})
    manifest = {"id": slug, "title": title, "format": format_name,
                "original_filename": original_filename, "pages": records}
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load(slug: str) -> dict:
    if not re.fullmatch(r"upload-[0-9]+", slug):
        raise FileNotFoundError(slug)
    path = ROOT / slug / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(slug)
    return json.loads(path.read_text(encoding="utf-8"))


def save_page(slug: str, index: int, text: str, reviewed: bool) -> dict:
    manifest = load(slug)
    if not 0 <= index < len(manifest["pages"]):
        raise IndexError(index)
    if len(text) > 20000:
        raise ValueError("单页文字过长")
    page = manifest["pages"][index]
    page.update(original=text.strip(), method="manual edit", reviewed=bool(reviewed))
    path = ROOT / slug / "manifest.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    return page


def report(slug: str) -> dict:
    pages = load(slug)["pages"]
    missing = [p["index"] + 1 for p in pages if not p["original"].strip()]
    unreviewed = [p["index"] + 1 for p in pages if not p["reviewed"]]
    return {"pages": len(pages), "missing_text_pages": missing, "unreviewed_pages": unreviewed,
            "ready_for_story": not missing, "note": "无图像的纯文本导入只能用于文字处理，不能验证原书视觉一致性。" if not any(p["image"] for p in pages) else ""}


def delete(slug: str) -> None:
    load(slug)
    folder = (ROOT / slug).resolve()
    if folder.parent != ROOT.resolve():
        raise ValueError("无效书目路径")
    shutil.rmtree(folder)
