"""Covers, movies, subtitles, and the interactive book reader."""

from __future__ import annotations

from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageStat


# Shelf cover

def _hanzi_column_crop(original: Image.Image) -> Image.Image:
    """Extract each teaching card from the footer onto a clean background."""
    width, height = original.size
    pixels = np.asarray(original.convert('RGB'))
    row = pixels[int(height * .965), :int(width * .5)]
    neutral = ((row.max(axis=1).astype(int) - row.min(axis=1).astype(int) < 12)
               & (row.mean(axis=1) > 95) & (row.mean(axis=1) < 180))
    runs = []
    start = None
    for x, marked in enumerate(neutral):
        if marked and start is None:
            start = x
        elif start is not None and not marked:
            if x - start >= max(10, int(width * .018)):
                runs.append((start, x))
            start = None
    if not runs:
        raise ValueError('未定位到汉字源流卡片')
    top, bottom = int(height * .927), int(height * .975)
    gap = max(7, int(width * .005))
    cards = []
    for left, right in runs:
        card = pixels[top:bottom, left:right].copy()
        # The source illustration can extend behind the footer. Remove colored spill
        # while keeping the dark red glyphs and neutral card outlines.
        upper = card[:max(1, int(height * .028))]
        high = upper.max(axis=2).astype(int)
        low = upper.min(axis=2).astype(int)
        saturated = high - low > 38
        dark_red = ((upper[:, :, 0] < 190) & (upper[:, :, 1] < 120)
                    & (upper[:, :, 2] < 120)
                    & (upper[:, :, 0] > upper[:, :, 1] * 1.2))
        upper[saturated & ~dark_red] = (255, 255, 255)
        rim = upper[:max(1, int(height * .012))]
        rim_red = dark_red[:rim.shape[0]]
        rim[~rim_red] = (255, 255, 255)
        clean_card = Image.fromarray(card, 'RGB')
        ImageDraw.Draw(clean_card).rounded_rectangle(
            (0, 0, clean_card.width - 1, clean_card.height - 1),
            radius=max(2, int(height * .004)), outline='#d1d4d0', width=1)
        cards.append(clean_card)
    output = Image.new('RGB', (sum(card.width for card in cards) + gap * (len(cards) - 1),
                               max(card.height for card in cards)), 'white')
    cursor = 0
    for card in cards:
        output.paste(card, (cursor, 0))
        cursor += card.width + gap
    return output

def _cover_centering(art: Image.Image, size: tuple[int, int]) -> tuple[float, float]:
    """Shift a wide crop toward a dark, low-saturation foreground subject."""
    width, height = art.size
    crop_width = round(height * size[0] / size[1])
    if crop_width >= width:
        return .5, .5
    preview = np.asarray(art.convert('HSV').resize((256, max(1, round(256 * height / width)))), dtype=np.uint8)
    saturation = preview[:, :, 1]
    brightness = preview[:, :, 2]
    foreground = (saturation < 108) & (brightness < 192)
    foreground[:round(preview.shape[0] * .2)] = False
    foreground[round(preview.shape[0] * .8):] = False
    window = max(1, round(crop_width * preview.shape[1] / width))
    travel = preview.shape[1] - window
    candidates = [round(travel * step / 16) for step in range(17)]
    scores = [int(foreground[:, x:x + window].sum()) for x in candidates]
    middle = scores[8]
    best = max(range(len(scores)), key=lambda index: scores[index])
    if scores[best] < middle * 1.15:
        return .5, .5
    return candidates[best] / travel, .5


def write_cover(folder: Path, manifest: dict) -> Path:
    pages = manifest['pages']
    if not pages:
        raise ValueError('Cannot make a cover without pages')
    selected = pages[0]
    focus = None
    with Image.open(folder / selected['image']) as source:
        art = ImageOps.exif_transpose(source).convert('RGB')
        if focus:
            width, height = art.size
            art = art.crop((round(focus[0] * width), round(focus[1] * height),
                            round(focus[2] * width), round(focus[3] * height)))
        sample = art.resize((24, 24))
        mean = ImageStat.Stat(sample).mean[:3]
        tint = tuple(round(channel * .16 + 255 * .84) for channel in mean)
        cover = Image.new('RGB', (720, 960), tint)
        draw = ImageDraw.Draw(cover)
        draw.rounded_rectangle((28, 28, 692, 932), radius=34, fill=(255, 253, 247))
        # Fill the cover's artwork area. Containing a landscape illustration
        # leaves large baked-in bands above and below it on the bookshelf.
        picture = ImageOps.fit(art, (636, 850), Image.Resampling.LANCZOS,
                               centering=_cover_centering(art, (636, 850)))
        cover.paste(picture, ((720 - picture.width) // 2, (960 - picture.height) // 2))
    target = folder / 'cover.jpg'
    cover.save(target, quality=92, optimize=True)
    manifest['cover'] = target.name
    manifest['cover_page'] = selected['number']
    return target


# Movie assembly

def ffmpeg_executable() -> str:
    configured = os.environ.get('FFMPEG_BINARY')
    if configured and Path(configured).is_file():
        return configured
    found = shutil.which('ffmpeg')
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        vendors = [Path(__file__).resolve().parent / '.vendor']
        if os.environ.get('TARGET_DIR'):
            vendors.append(Path(os.environ['TARGET_DIR']) / '.vendor')
        if os.environ.get('BOOK_SETTINGS_DIR'):
            vendors.append(Path(os.environ['BOOK_SETTINGS_DIR']) / '.vendor')
        for vendor in vendors:
            if vendor.is_dir() and str(vendor) not in sys.path:
                sys.path.insert(0, str(vendor))
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError('缺少视频合成工具：请安装 imageio-ffmpeg 或设置 FFMPEG_BINARY') from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(command: list[str], timeout: int = 600) -> None:
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError('视频合成失败：' + result.stderr[-1200:])


def _duration(ffmpeg: str, path: Path) -> float:
    result = subprocess.run([ffmpeg, '-hide_banner', '-i', str(path)],
                            capture_output=True, text=True, timeout=30)
    match = re.search(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)', result.stderr)
    if not match:
        raise RuntimeError(f'无法读取旁白时长：{path.name}')
    return int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])


def _timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    whole, milliseconds = divmod(milliseconds, 1000)
    return f'{hours:02}:{minutes:02}:{whole:02}.{milliseconds:03}'


def _subtitle_cues(text: str, start: float, duration: float) -> list[tuple[float, float, str]]:
    sentences = [line.strip() for line in re.findall(r'[^。！？!?；;]+[。！？!?；;]?', text) if line.strip()]
    lines = []
    for sentence in sentences:
        parts = [part.strip() for part in re.findall(r'[^，,、]+[，,、]?', sentence) if part.strip()]
        current = ''
        for part in parts:
            if current and len(current) + len(part) > 20:
                lines.append(current)
                current = ''
            while len(part) > 20:
                if current:
                    lines.append(current)
                    current = ''
                lines.append(part[:20])
                part = part[20:]
            current += part
        if current:
            lines.append(current)
    if not lines:
        return []
    total = sum(len(line) for line in lines)
    cues = []
    position = 0
    for line in lines:
        next_position = position + len(line)
        begin = start + duration * position / total
        end = start + duration * next_position / total
        cues.append((begin, end, line.replace('\n', ' ')))
        position = next_position
    return cues


def _append_page_cues(cues: list[tuple[float, float, str]], text: str,
                      start: float, duration: float) -> None:
    cues[:] = [(begin, min(end, start), line) for begin, end, line in cues if begin < start]
    cues.extend(_subtitle_cues(text, start, duration))


def _write_subtitles(folder: Path, cues: list[tuple[float, float, str]]) -> None:
    output = ['WEBVTT', '']
    for index, (begin, end, line) in enumerate(cues):
        if index + 1 < len(cues):
            end = min(end, cues[index + 1][0])
        if end <= begin:
            continue
        output.append(f'{_timestamp(begin)} --> {_timestamp(end)} '
                      'line:84% position:50% align:center size:88%')
        output.append(line)
        output.append('')
    (folder / 'movie.vtt').write_text('\n'.join(output), encoding='utf-8')


def refresh_subtitles(folder: Path, manifest: dict) -> None:
    cues = []
    for page, timing in zip(manifest['pages'], manifest['movie']['page_timings']):
        _append_page_cues(cues, page['text'], timing['start'], timing['duration'])
    _write_subtitles(folder, cues)


def assemble(folder: Path, manifest: dict, check_cancel=None) -> dict:
    ffmpeg = ffmpeg_executable()
    segments_dir = folder / '_movie_segments'
    segments_dir.mkdir(exist_ok=True)
    segments = []
    cues = []
    elapsed = 0.0
    page_timings = []
    shot_timings = []
    transition = 0.25
    english = str(manifest.get('language', '')).lower() in {'英语', '英文', 'english', 'en'}
    source_durations = [_duration(ffmpeg, folder / page['audio']) for page in manifest['pages']]
    if any(value <= 0 for value in source_durations):
        raise RuntimeError('旁白时长无效')
    raw_total = sum(source_durations) - transition * max(0, len(source_durations) - 1)
    speed = max(1.0, raw_total / 179.0) if english else 1.0
    if speed > 1.35:
        raise RuntimeError(f'英语旁白约需 {raw_total:.0f} 秒，无法在 3 分钟内保持自然语速；请缩短故事稿后重试')
    try:
        for page, source_duration in zip(manifest['pages'], source_durations):
            if check_cancel:
                check_cancel()
            source_audio = folder / page['audio']
            duration = source_duration / speed
            if duration <= 0:
                raise RuntimeError(f'旁白时长无效：{source_audio.name}')
            start = max(0.0, elapsed - transition) if segments else 0.0
            page_timings.append({'page': page['number'], 'start': round(start, 3),
                                 'duration': round(duration, 3)})
            segment = segments_dir / f"segment_{page['number']:02d}.mp4"
            shots = page.get('shots') or [{'number': 1, 'video': page['video'],
                                          'beat': page['text'], 'weight': 1}]
            total_weight = sum(float(shot.get('weight', 1)) for shot in shots)
            if total_weight <= 0:
                raise ValueError(f'第 {page["number"]} 页镜头权重无效')
            allocations = [duration * float(shot.get('weight', 1)) / total_weight
                           for shot in shots]
            command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y']
            filters = []
            shot_elapsed = 0.0
            for shot_index, (shot, allocated) in enumerate(zip(shots, allocations)):
                video = folder / shot['video']
                if not video.is_file():
                    raise FileNotFoundError(f'镜头视频缺失：{video.name}')
                command.extend(['-i', str(video)])
                clip_duration = _duration(ffmpeg, video)
                if clip_duration <= 0:
                    raise RuntimeError(f'镜头时长无效：{video.name}')
                playback_scale = allocated / clip_duration
                filters.append(
                    f'[{shot_index}:v]setpts=(PTS-STARTPTS)*{playback_scale:.6f},'
                    f'fps=24,tpad=stop_mode=clone:stop_duration=0.15,'
                    f'trim=duration={allocated:.3f},'
                    'scale=960:720:force_original_aspect_ratio=increase,'
                    f'crop=960:720,setsar=1,fps=24[v{shot_index}]')
                shot_timings.append({'page': page['number'],
                                     'shot': int(shot.get('number', shot_index + 1)),
                                     'start': round(start + shot_elapsed, 3),
                                     'duration': round(allocated, 3),
                                     'beat': str(shot.get('beat', ''))[:160]})
                shot_elapsed += allocated
            command.extend(['-i', str(source_audio)])
            video_filter = (filters[0].removesuffix('[v0]') + '[outv]' if len(shots) == 1
                            else ';'.join(filters + [
                                ''.join(f'[v{i}]' for i in range(len(shots))) +
                                f'concat=n={len(shots)}:v=1:a=0[outv]']))
            command.extend(['-t', f'{duration:.3f}', '-filter_complex', video_filter,
                            '-map', '[outv]', '-map', f'{len(shots)}:a:0',
                            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                            '-pix_fmt', 'yuv420p', '-af',
                            f'atempo={speed:.6f},loudnorm=I=-18:TP=-1.5:LRA=7',
                            '-c:a', 'aac', '-ar', '48000', '-ac', '2',
                            '-movflags', '+faststart', str(segment)])
            _run(command)
            segments.append(segment)
            _append_page_cues(cues, page['text'], start, duration)
            elapsed = start + duration
        target = folder / 'movie.mp4'
        if len(segments) == 1:
            shutil.copyfile(segments[0], target)
        else:
            filters = []
            for index in range(len(segments)):
                filters.append(f'[{index}:v]settb=AVTB,setpts=PTS-STARTPTS[v{index}]')
                filters.append(f'[{index}:a]aresample=async=1:first_pts=0[a{index}]')
            video, audio = 'v0', 'a0'
            for index in range(1, len(segments)):
                next_video, next_audio = f'vx{index}', f'ax{index}'
                filters.append(
                    f'[{video}][v{index}]xfade=transition=fade:duration={transition}:'
                    f'offset={page_timings[index]["start"]:.3f}[{next_video}]')
                filters.append(f'[{audio}][a{index}]acrossfade=d={transition}:'
                               f'c1=tri:c2=tri[{next_audio}]')
                video, audio = next_video, next_audio
            command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y']
            for part in segments:
                command.extend(['-i', str(part)])
            command.extend(['-filter_complex', ';'.join(filters), '-map', f'[{video}]',
                            '-map', f'[{audio}]', '-c:v', 'libx264', '-preset', 'veryfast',
                            '-crf', '23', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                            '-movflags', '+faststart', str(target)])
            _run(command)
        _write_subtitles(folder, cues)
        return {'file': target.name, 'subtitles': 'movie.vtt',
                'duration': round(elapsed, 3), 'page_timings': page_timings,
                'shot_timings': shot_timings}
    finally:
        shutil.rmtree(segments_dir, ignore_errors=True)


# Interactive reader

def _page_tint(image_path: Path) -> str:
    with Image.open(image_path) as image:
        sample = image.convert('RGB').resize((24, 24))
        red, green, blue = ImageStat.Stat(sample).mean[:3]
    # Blend each illustration's average color with white for readable page chrome.
    channels = [round(value * .35 + 255 * .65) for value in (red, green, blue)]
    return '#{:02x}{:02x}{:02x}'.format(*channels)


def build_static_pages(manifest: dict) -> list[dict]:
    """Expand story pages into the visual beats generated for their shots."""
    static_pages = []
    for page in manifest['pages']:
        for shot in page.get('shots') or [{'image': page['image'], 'beat': page['text']}]:
            static_pages.append({
                'number': len(static_pages) + 1,
                'story_page': page['number'],
                'source_pages': page.get('source_pages', []),
                'image': shot['image'],
                'text': shot.get('beat') or page['text'],
                'audio': page['audio'],
                'source_red_terms': page.get('source_red_terms', []),
            })
    return static_pages


def write_viewer(folder: Path, manifest: dict) -> None:
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'web' / 'assets' / 'child-hand-cursor.svg',
                    folder / 'child-hand-cursor.svg')
    title = escape(manifest.get('display_title') or manifest['story']['title'])
    pages = manifest.get('static_pages') or manifest['pages']
    speaker = escape(manifest.get('speaker') or 'zh_female_shaoergushi_uranus_bigtts', quote=True)
    slides = []
    movie_hanzi = {}
    movie_red_terms = {}
    for page in pages:
        number = int(page['number'])
        image = escape(page['image'], quote=True)
        audio = escape(page['audio'], quote=True)
        story_page = int(page.get('story_page', number))
        hanzi_html = ''
        source_numbers = page.get('source_pages') or []
        source_folder = Path(__file__).resolve().parents[1] / 'dateset' / 'imports' / folder.parent.name
        if source_numbers and (source_folder / 'manifest.json').is_file():
            try:
                source_manifest = json.loads((source_folder / 'manifest.json').read_text(encoding='utf-8'))
                source_number = int(source_numbers[0])
                source_record = source_manifest['pages'][source_number - 1]
                if '汉字源流' in source_record.get('original', ''):
                    original_image = source_folder / source_record['image']
                    with Image.open(original_image) as original:
                        width, height = original.size
                        strip = _hanzi_column_crop(original)
                        strip_file = f'hanzi_{number:02d}.png'
                        strip.save(folder / strip_file)
                    hanzi_html = ("<div class='hanzi-panel'><span class='hanzi-label'>汉字源流</span>"
                                  f"<img class='hanzi-strip' src='{strip_file}' "
                                  "alt='原书汉字字形演变卡片'></div>")
            except (ValueError, KeyError, IndexError, OSError, json.JSONDecodeError):
                pass
        raw_text = page['text']
        red_terms = [term for term in page.get('source_red_terms', [])
                     if isinstance(term, str) and term and term in raw_text]
        if red_terms:
            pattern = re.compile('|'.join(re.escape(term) for term in
                                          sorted(set(red_terms), key=len, reverse=True)))
            text = ''
            cursor = 0
            for match in pattern.finditer(raw_text):
                text += escape(raw_text[cursor:match.start()])
                text += f"<span class='source-red'>{escape(match.group())}</span>"
                cursor = match.end()
            text += escape(raw_text[cursor:])
        else:
            text = escape(raw_text)
        if hanzi_html:
            movie_hanzi[story_page] = strip_file
        movie_red_terms[story_page] = red_terms
        url = f'/api/read-book/{folder.parent.name}/{folder.name}/pages/{number}/recognize'
        tint = _page_tint(folder / page['image'])
        slides.append(
            f"<article class='slide' data-story-page='{story_page}' data-recognize-url='{escape(url, quote=True)}' data-tint='{tint}' hidden>"
            f"<div class='slide-heading'>✦ 第 {number} / {len(pages)} 页 ✦</div>"
            "<div class='image-stage'><button class='page-arrow prev-page' type='button' aria-label='上一页'>‹</button>"
            f"<button class='image-button' type='button' aria-label='点击插画识别物体'><img src='{image}' alt='第 {number} 页插画'></button>"
            "<button class='page-arrow next-page' type='button' aria-label='下一页'>›</button>"
            "<div class='recognition' role='status' hidden><span class='recognition-answer'></span><button class='recognition-close' type='button' aria-label='关闭识别信息'>×</button></div></div>"
            f"{hanzi_html}<p class='page-text'>{text}</p>"
            f"<audio src='{audio}' data-original-audio='{audio}' preload='none'></audio>"
            "<div class='slide-actions'><button class='narrate' type='button'>朗读本页</button>"
            "<span class='explore-hint'>点击插画中的物体，可以听到讲解</span></div>"
            "</article>"
        )
    movie = manifest.get('movie') or {}
    movie_page_timings = movie.get('page_timings') or []
    movie_file = escape(movie.get('file', 'movie.mp4'), quote=True)
    subtitles = escape(movie.get('subtitles', 'movie.vtt'), quote=True)
    poster = escape(pages[0]['image'], quote=True)
    ask_url = escape(f'/api/read-book/{folder.parent.name}/{folder.name}/ask', quote=True)
    movie_voice_url = escape(f'/api/read-book/{folder.parent.name}/{folder.name}/movie', quote=True)
    decorations = """<div class="decor" aria-hidden="true">
<svg class="decor-cloud cloud-one" viewBox="0 0 140 82"><path d="M25 67h88a20 20 0 0 0 1-40 32 32 0 0 0-60-7A25 25 0 0 0 25 67Z" fill="#fff" stroke="#8dc7d7" stroke-width="4"/><circle cx="58" cy="45" r="3" fill="#6e9cac"/><circle cx="82" cy="45" r="3" fill="#6e9cac"/><path d="M64 54q7 7 14 0" fill="none" stroke="#6e9cac" stroke-width="3" stroke-linecap="round"/></svg>
<svg class="decor-rainbow" viewBox="0 0 180 115"><path d="M15 105a75 75 0 0 1 150 0" fill="none" stroke="#f6a4a3" stroke-width="16"/><path d="M31 105a59 59 0 0 1 118 0" fill="none" stroke="#f6d485" stroke-width="16"/><path d="M47 105a43 43 0 0 1 86 0" fill="none" stroke="#a6d8bb" stroke-width="16"/><path d="M63 105a27 27 0 0 1 54 0" fill="none" stroke="#a9c9eb" stroke-width="16"/></svg>
<svg class="decor-star star-one" viewBox="0 0 90 90"><path d="m45 5 10 27 29 1-23 18 8 28-24-17-24 17 8-28L6 33l29-1Z" fill="#ffd66e" stroke="#e8a94c" stroke-width="3"/><circle cx="36" cy="44" r="2.5" fill="#a97941"/><circle cx="54" cy="44" r="2.5" fill="#a97941"/><path d="M39 53q6 6 12 0" fill="none" stroke="#a97941" stroke-width="2.5" stroke-linecap="round"/></svg>
<svg class="decor-flower flower-one" viewBox="0 0 100 100"><g fill="#f7a7ba" stroke="#e989a5" stroke-width="2"><ellipse cx="50" cy="22" rx="15" ry="22"/><ellipse cx="50" cy="78" rx="15" ry="22"/><ellipse cx="22" cy="50" rx="22" ry="15"/><ellipse cx="78" cy="50" rx="22" ry="15"/></g><circle cx="50" cy="50" r="18" fill="#ffe08b" stroke="#e7bd5c" stroke-width="3"/></svg>
<svg class="decor-cloud cloud-two" viewBox="0 0 140 82"><path d="M25 67h88a20 20 0 0 0 1-40 32 32 0 0 0-60-7A25 25 0 0 0 25 67Z" fill="#fff" stroke="#8dc7d7" stroke-width="4"/></svg>
<svg class="decor-star star-two" viewBox="0 0 90 90"><path d="m45 5 10 27 29 1-23 18 8 28-24-17-24 17 8-28L6 33l29-1Z" fill="#ffd66e" stroke="#e8a94c" stroke-width="3"/></svg>
</div>"""
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>
*{{box-sizing:border-box}}[hidden]{{display:none!important}}
body{{margin:0;color:#243b36;font:17px/1.6 system-ui,"Microsoft YaHei",sans-serif;transition:background .3s;background:#f6f4e8}}
body[data-mode="movie"]{{background:radial-gradient(circle at 14% 22%,#fff8cf 0 7%,transparent 25%),radial-gradient(circle at 88% 75%,#d4eff0 0 8%,transparent 29%),linear-gradient(145deg,#e7f5ed,#fdf5df 55%,#e8edf8)}}
body[data-mode="book"]{{background:radial-gradient(circle at 12% 16%,#fff8d6 0 5%,transparent 26%),radial-gradient(circle at 90% 78%,#d7eff1 0 7%,transparent 30%),linear-gradient(150deg,#fffdf3,var(--page-tint,#e9f2e8) 65%,#f9f0e2)}}
body::before{{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;background-image:radial-gradient(#ffffffbb 2px,transparent 3px),radial-gradient(#f6cf87aa 2px,transparent 3px);background-size:42px 42px,78px 78px;background-position:0 0,24px 30px}}
.decor{{position:fixed;inset:0;overflow:hidden;pointer-events:none;z-index:0}}
.decor svg{{position:absolute;filter:drop-shadow(0 8px 8px #648b8a29);transition:transform .4s,opacity .4s}}
.cloud-one{{width:125px;top:13%;left:3%}}.cloud-two{{width:95px;right:4%;bottom:19%;transform:rotate(8deg)}}
.decor-rainbow{{width:150px;right:4%;top:21%;transform:rotate(13deg)}}
.star-one{{width:58px;left:5%;bottom:17%;transform:rotate(-13deg)}}.star-two{{width:34px;right:12%;bottom:8%;transform:rotate(18deg)}}
.flower-one{{width:70px;left:11%;bottom:7%;transform:rotate(16deg)}}
body[data-mode="book"] .decor-rainbow{{transform:rotate(-8deg) translate(-12px,16px)}}
body[data-mode="book"] .flower-one{{transform:rotate(-12deg) translate(12px,-10px)}}
.shell{{position:relative;z-index:1;width:min(100% - 32px,1200px);margin:24px auto 60px}}
body[data-mode="movie"] .shell{{width:min(100% - 32px,1200px);min-height:100svh;margin:0 auto;display:flex;flex-direction:column}}
header{{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:20px}}
body[data-mode="movie"] header{{padding:22px 0 0;margin-bottom:0;color:#254e4b}}
body[data-mode="movie"] header .subtitle{{color:#6b8a82}}
.title-block{{min-width:0}}.home-link{{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border:1px solid #c8ded2;border-radius:999px;background:#fffdf5e8;color:#276f60;text-decoration:none;font-size:13px;font-weight:750;box-shadow:0 3px 10px #38664b12}}.home-link:hover,.home-link:focus-visible{{background:#e7f5ec;border-color:#86bfa7}}.title-block h1{{margin-top:9px}}
h1{{font-size:clamp(25px,4vw,36px);line-height:1.25;margin:0}}.subtitle{{color:#6d7c74;font-size:14px;margin:7px 0 0}}
.modes{{display:flex;gap:5px;padding:5px;background:#e4eee7;border-radius:12px}}
body[data-mode="movie"] .modes{{background:#d9eee8}}
button{{font:inherit;cursor:pointer}}.modes button{{border:0;background:transparent;color:#547268;padding:9px 18px;border-radius:9px;font-weight:700}}
body[data-mode="movie"] .modes button{{color:#426f67}}
.modes button[aria-selected="true"]{{background:#fff;color:#176c60;box-shadow:0 2px 8px #1e463222}}
body[data-mode="movie"] .modes button[aria-selected="true"]{{color:#176c60}}
.card{{padding:24px;background:#fffefaed;border:1px solid #fff9ed;border-radius:18px;box-shadow:0 16px 35px #284b3222}}
#bookMode{{position:relative;overflow:hidden;padding:12px;background:radial-gradient(circle at 26px 27px,#f8d98985 0 5px,transparent 6px) 0 0/88px 88px,radial-gradient(circle at 57px 65px,#a8d8d086 0 4px,transparent 5px) 0 0/88px 88px,linear-gradient(145deg,#fffdf8,var(--page-tint,#e9f2e8));border:7px solid #fffdf8;box-shadow:0 17px 42px #6e968044}}
#bookMode::before,#bookMode::after{{content:"✦  ✿  ✦";position:absolute;color:#e4b973;font-size:21px;letter-spacing:12px;pointer-events:none;opacity:.8}}
#bookMode::before{{top:5px;left:20px}}#bookMode::after{{right:5px;bottom:1px;transform:rotate(180deg)}}
.slide{{position:relative;z-index:1}}
body[data-mode="movie"] main{{flex:1;display:flex;min-height:0}}
#movieMode{{flex:1;min-width:0;width:100%;display:flex;align-items:center;justify-content:flex-start;flex-direction:column;gap:14px;padding:12px 0;background:transparent;border:0;box-shadow:none}}
.movie-frame{{position:relative;width:min(100%,calc(64svh * 4 / 3));max-height:64svh;aspect-ratio:4/3;flex:none;overflow:hidden;border:9px solid #fffefa;border-radius:22px;background:#dfece3;box-shadow:0 24px 65px #6b8b8170,0 0 0 3px #b9dfd1}}
video{{position:absolute;inset:0;display:block;width:100%;height:100%;object-fit:contain}}
.movie-subtitles .source-red{{color:#ef333e}}
#movieHanzi:empty{{display:none}}
#movieHanzi{{width:100%;text-align:center}}
.movie-subtitles{{position:absolute;z-index:1;left:6%;right:6%;bottom:14%;pointer-events:none;text-align:center;color:#fff;font-family:"Trebuchet MS","Microsoft YaHei",sans-serif;font-size:clamp(19px,2.5vw,30px);font-weight:800;line-height:1.3;text-shadow:0 2px 3px #153029,1px 0 #153029,-1px 0 #153029}}
video::cue{{color:#fff;background:transparent;font-family:"Trebuchet MS","Microsoft YaHei",sans-serif;font-size:1.05em;font-weight:800;text-shadow:0 2px 3px #153029,1px 0 #153029,-1px 0 #153029}}
.slide-heading{{width:max-content;max-width:100%;margin:0 auto 14px;padding:6px 18px;border-radius:999px;background:#fff4cf;text-align:center;font-size:14px;color:#745e36;font-weight:750;box-shadow:0 3px 0 #f0dca9}}
.image-stage{{position:relative;display:flex;align-items:center;justify-content:center;width:100%;padding:0}}
.page-arrow{{position:absolute;top:50%;transform:translateY(-50%);z-index:1;width:48px;height:66px;border:0;border-radius:24px;background:#e4f2e8;color:#226d60;font-size:43px;line-height:1;box-shadow:0 5px 14px #275d3a24}}
.page-arrow:hover:not(:disabled){{background:#c9e8d4}}.page-arrow:disabled{{opacity:.28;cursor:default;box-shadow:none}}
.prev-page{{left:12px}}.next-page{{right:12px}}
.narrate{{border:0;border-radius:9px;padding:9px 16px;background:#237f76;color:white;font-weight:700}}
.voice-picker{{display:flex;align-items:center;gap:8px;margin:4px 0 12px;color:#315447;font-size:14px;font-weight:700}}
.voice-picker select{{min-width:0;max-width:min(100%,260px);padding:7px 10px;border:1px solid #b9d8cb;border-radius:9px;background:#fff;color:#315447;font:inherit}}
.voice-controls{{display:flex;align-items:center;justify-content:center;gap:9px;flex-wrap:wrap;color:#315447;font-size:14px;font-weight:700}}
.voice-controls .voice-picker{{min-width:0;max-width:100%;margin:0}}.voice-controls button{{padding:7px 13px;border:0;border-radius:9px;background:#e2f2e9;color:#176c60;font-weight:700}}
.voice-status{{font-size:13px;color:#667e73;font-weight:400}}.movie-voice{{width:100%}}
.image-button{{position:relative;display:block;width:100%;height:min(60svh,calc((100vw - 80px) * .75));min-height:220px;border:9px solid #fffefa;padding:0;background:var(--page-tint,#eaf1e9);border-radius:22px;overflow:hidden;cursor:url('child-hand-cursor.svg') 10 1,pointer;box-shadow:0 12px 28px #34534225}}
.image-button::before{{content:"";position:absolute;inset:-20px;background-image:var(--page-image);background-position:center;background-size:cover;filter:blur(18px) brightness(1.06);opacity:.55}}
.image-button img{{position:relative;display:block;width:100%;height:100%;object-fit:cover;object-position:center}}
.page-text{{font-size:clamp(18px,2.4vw,23px);line-height:1.85;margin:22px 4px;color:#2e443d;white-space:pre-wrap}}
.page-text .source-red{{color:#b3222a;font-weight:700}}
.hanzi-panel{{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:8px 14px;max-width:100%;width:max-content;margin:16px auto 4px;padding:10px 16px;background:#fffefa;border:1px solid #e4e8df;border-radius:14px;box-shadow:0 3px 12px #35504210}}
.hanzi-label{{flex:none;color:#345e52;font-size:14px;font-weight:750;letter-spacing:.04em}}
.hanzi-strip{{display:block;max-width:min(100%,370px);height:auto;object-fit:contain}}
.slide-actions{{display:flex;align-items:center;gap:12px;flex-wrap:wrap}}.explore-hint{{font-size:13px;color:#71837a}}
.recognition{{position:absolute;z-index:3;max-width:min(320px,75%);margin:0;padding:12px 36px 12px 16px;background:#eaf6ec;color:#275e50;border-radius:10px;box-shadow:0 8px 22px #25483d36;pointer-events:auto}}
.recognition[hidden]{{display:none}}.recognition-close{{position:absolute;right:5px;top:4px;width:28px;height:28px;border:0;border-radius:50%;background:#fff;color:#275e50;font-size:22px;line-height:1}}
.page-picker{{display:flex;align-items:center;gap:12px;margin:14px 0}}.page-picker button{{border:0;border-radius:9px;padding:8px 13px;background:#e5f2e9;color:#246b5f;font-weight:700}}.page-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(105px,1fr));gap:10px;margin:10px 0 20px}}.page-grid button{{border:2px solid transparent;border-radius:10px;padding:5px;background:#fff;cursor:pointer;color:#315447}}.page-grid button[aria-current="page"]{{border-color:#237f76}}.page-grid img{{display:block;width:100%;height:80px;object-fit:contain}}.page-grid span{{font-size:13px}}
.movie-ask{{width:100%;padding:17px 19px;border:2px solid #c9e2d8;border-radius:18px;background:#fffef9;box-shadow:0 10px 26px #4c80751c}}
.movie-ask h2{{margin:0 0 3px;font-size:19px;color:#245d52}}.movie-ask p{{margin:0 0 12px;color:#6a7e76;font-size:13px}}
.ask-controls{{display:flex;gap:9px;align-items:center}}.ask-controls input{{flex:1;min-width:0;padding:11px 13px;border:1px solid #bfd8ce;border-radius:10px;font:inherit}}
.ask-controls button{{border:0;border-radius:10px;padding:11px 16px;background:#268878;color:white;font-weight:700;white-space:nowrap}}
.ask-controls button:disabled{{opacity:.55;cursor:default}}.ask-controls #askMic{{background:#e6f2ed;color:#236b5d}}
.ask-status{{margin-top:10px!important}}.ask-answer:not(:empty){{margin-top:12px;padding:12px 15px;border-radius:11px;background:#eff8ed;color:#294c3c}}
.ask-matches{{display:grid;gap:7px;margin-top:10px}}.ask-match{{display:block;width:100%;padding:10px 12px;border:1px solid #d7e7de;border-radius:10px;background:#fff;text-align:left;color:#315447}}
.ask-match:hover{{background:#f2faf5}}.ask-match strong{{display:block;color:#1f7065;font-size:13px}}.ask-match span{{display:block;margin-top:3px;font-size:13px;line-height:1.45}}
@media(max-width:600px){{.shell{{margin-top:16px}}body[data-mode="movie"] .shell{{width:min(100% - 16px,1600px)}}.card{{padding:13px}}.modes{{width:100%;min-width:0}}.modes button{{flex:1;min-width:0;padding:9px 7px}}.voice-controls .voice-picker{{flex-wrap:wrap;justify-content:center}}.page-arrow{{width:34px;height:54px;font-size:34px}}.prev-page{{left:6px}}.next-page{{right:6px}}.movie-frame{{width:100%}}.decor svg{{opacity:.5}}.cloud-one{{width:70px}}.decor-rainbow{{width:85px}}.ask-controls{{flex-wrap:wrap}}.ask-controls input{{flex-basis:100%}}}}
</style></head><body data-mode="movie" style="--page-image:url('{poster}')">{decorations}<div class="shell"><header><div class="title-block"><a class="home-link" href="/" aria-label="返回主页">← 返回主页</a><h1>{title}</h1><p class="subtitle">完整动画与静态绘本</p></div>
<div class="modes" role="tablist" aria-label="阅读方式"><button id="movieTab" type="button" role="tab" aria-selected="true">完整动画</button><button id="bookTab" type="button" role="tab" aria-selected="false">静态绘本</button></div></header>
<main><section id="movieMode" class="card"><div class="voice-controls movie-voice" data-voice-url="{movie_voice_url}"><label class="voice-picker">影片旁白音色 <select id="movieVoice" aria-label="影片旁白音色"><option value="{speaker}">原音色</option></select></label><button id="moviePreview" type="button">试听音色</button><span id="movieVoiceStatus" class="voice-status" role="status"></span></div><div class="movie-frame"><video id="movie" controls playsinline preload="metadata" poster="{poster}" src="{movie_file}"><track kind="subtitles" src="{subtitles}" srclang="zh" label="字幕"></video><div id="movieSubtitles" class="movie-subtitles" aria-live="off"></div></div><div id="movieHanzi" aria-live="off"></div><div class="movie-ask" data-ask-url="{ask_url}"><h2>🎤 问问这部影片</h2><p>可以问故事情节；问画面细节时，请先暂停在对应镜头。</p><form id="askForm" class="ask-controls"><input id="askQuestion" type="search" maxlength="300" placeholder="例如：小老鼠什么时候找到家？" aria-label="关于影片的问题"><button id="askMic" type="button">🎤 语音提问</button><button id="askSubmit" type="submit">查找并回答</button></form><p id="askStatus" class="ask-status" role="status"></p><div id="askAnswer" class="ask-answer" aria-live="polite"></div><div id="askMatches" class="ask-matches"></div></div></section>
<section id="bookMode" class="card" data-speaker="{speaker}" hidden><div class="page-picker"><button id="pagePickerToggle" type="button" aria-expanded="false" aria-controls="pageGrid">查看所有书页</button><span id="pageIndicator"></span></div><div class="voice-controls"><label class="voice-picker">本页朗读音色 <select id="bookVoice" aria-label="本页朗读音色"><option value="{speaker}">原音色</option></select></label><button id="bookPreview" type="button">试听音色</button><span id="bookVoiceStatus" class="voice-status" role="status"></span></div><div id="pageGrid" class="page-grid" hidden></div>
{''.join(slides)}</section></main></div>
<script>
const movie=document.getElementById('movie'),movieMode=document.getElementById('movieMode'),bookMode=document.getElementById('bookMode');
const subtitleBox=document.getElementById('movieSubtitles'),subtitleTrack=movie.textTracks[0];
const movieHanzi=document.getElementById('movieHanzi');
const movieTimings={json.dumps(movie_page_timings, ensure_ascii=False)};
const hanziByPage={json.dumps(movie_hanzi, ensure_ascii=False)};
const redByPage={json.dumps(movie_red_terms, ensure_ascii=False)};
function currentMoviePage(){{
  const time=movie.currentTime;
  for(let i=movieTimings.length-1;i>=0;i--)if(time>=movieTimings[i].start)return movieTimings[i].page;
  return movieTimings.length?movieTimings[0].page:null;
}}
function updateMovieHanzi(){{
  const file=hanziByPage[currentMoviePage()];
  if(file){{movieHanzi.innerHTML='<div class="hanzi-panel"><span class="hanzi-label">汉字源流</span><img class="hanzi-strip" alt="本页原书汉字字形演变卡片"></div>';movieHanzi.querySelector('img').src=file;}}
  else movieHanzi.textContent='';
}}
for(const name of ['timeupdate','seeked','loadedmetadata'])movie.addEventListener(name,updateMovieHanzi);
function showRedSubtitle(line){{
  subtitleBox.replaceChildren();
  const terms=(redByPage[currentMoviePage()]||[]).filter(term=>term&&line.includes(term)).sort((a,b)=>b.length-a.length);
  if(!terms.length){{subtitleBox.textContent=line;return;}}
  let offset=0;
  while(offset<line.length){{
    let position=line.length,matched='';
    for(const term of terms){{const found=line.indexOf(term,offset);if(found>=0&&found<position){{position=found;matched=term;}}}}
    subtitleBox.append(document.createTextNode(line.slice(offset,position)));
    if(!matched)break;
    const red=document.createElement('span');red.className='source-red';red.textContent=matched;subtitleBox.append(red);
    offset=position+matched.length;
  }}
}}
if(subtitleTrack){{
  subtitleTrack.mode='hidden';
  const showCurrentSubtitle=()=>{{const cues=subtitleTrack.cues,time=movie.currentTime;let line='';
    if(cues)for(const cue of cues){{if(cue.startTime<=time&&time<cue.endTime){{line=cue.text;break}}}}
    showRedSubtitle(line);}};
  subtitleTrack.addEventListener('cuechange',showCurrentSubtitle);
  for(const eventName of ['timeupdate','seeked','loadedmetadata'])movie.addEventListener(eventName,showCurrentSubtitle);
  movie.querySelector('track')?.addEventListener('load',showCurrentSubtitle);
}}
const bookVoice=document.getElementById('bookVoice'),movieVoice=document.getElementById('movieVoice'),originalVoice=bookMode.dataset.speaker;
const bookVoiceStatus=document.getElementById('bookVoiceStatus'),movieVoiceStatus=document.getElementById('movieVoiceStatus');
const originalMovie=movie.getAttribute('src'),movieVoiceUrl=document.querySelector('.movie-voice').dataset.voiceUrl;
let previewAudio=null,selectedMovieVoice=originalVoice,movieSwitch=0;
function previewVoice(select,status){{
  if(previewAudio)previewAudio.pause();previewAudio=new Audio('/api/book-voices/'+encodeURIComponent(select.value)+'/preview');
  status.textContent='正在准备试听…';previewAudio.onplaying=()=>status.textContent='正在试听';
  previewAudio.onended=()=>status.textContent='';previewAudio.onerror=()=>status.textContent='试听失败，请重试';
  previewAudio.play().catch(()=>status.textContent='试听失败，请重试');
}}
function switchMovieVoice(){{
  const voice=movieVoice.value;if(voice===selectedMovieVoice)return;
  const token=++movieSwitch,position=movie.currentTime,wasPlaying=!movie.paused;
  movie.pause();movieVoiceStatus.textContent=voice===originalVoice?'正在切换音色…':'正在生成影片旁白，首次使用需稍候…';
  movie.src=voice===originalVoice?originalMovie:movieVoiceUrl+'?speaker='+encodeURIComponent(voice);movie.load();
  movie.onloadedmetadata=()=>{{if(token!==movieSwitch)return;movie.currentTime=Math.min(position,Math.max(0,movie.duration-.1));selectedMovieVoice=voice;movieVoiceStatus.textContent='';if(wasPlaying){{if(previewAudio)previewAudio.pause();movie.play().catch(()=>{{}})}}}};
  movie.onerror=()=>{{if(token!==movieSwitch)return;movie.onerror=null;movieVoiceStatus.textContent='影片音色切换失败，请重试';movieVoice.value=selectedMovieVoice;bookVoice.value=selectedMovieVoice;movie.src=selectedMovieVoice===originalVoice?originalMovie:movieVoiceUrl+'?speaker='+encodeURIComponent(selectedMovieVoice);movie.load()}};
}}
fetch('/api/book-voices').then(response=>response.json()).then(data=>{{
  const sameLanguage=originalVoice.startsWith('en_')?'en_':'zh_';
  for(const voice of data.voices||[]){{if(!voice.id.startsWith(sameLanguage)&&!voice.name.includes('自定义'))continue;
    const option=document.createElement('option');option.value=voice.id;option.textContent=voice.name;
    if(voice.id===originalVoice){{bookVoice.options[0].textContent=voice.name+' · 原音色';movieVoice.options[0].textContent=voice.name+' · 原音色'}}
    else{{bookVoice.append(option);movieVoice.append(option.cloneNode(true))}}
  }}
}}).catch(()=>{{}});
bookVoice.onchange=()=>{{stopAudio();movieVoice.value=bookVoice.value;previewVoice(bookVoice,bookVoiceStatus)}};
movieVoice.onchange=()=>{{bookVoice.value=movieVoice.value;previewVoice(movieVoice,movieVoiceStatus);switchMovieVoice()}};
document.getElementById('bookPreview').onclick=()=>previewVoice(bookVoice,bookVoiceStatus);
document.getElementById('moviePreview').onclick=()=>previewVoice(movieVoice,movieVoiceStatus);
const movieTab=document.getElementById('movieTab'),bookTab=document.getElementById('bookTab');
const slides=[...bookMode.querySelectorAll('.slide')];let current=0,explanationAudio=null,tapRequest=0;
const pageGrid=document.getElementById('pageGrid'),pagePickerToggle=document.getElementById('pagePickerToggle'),pageIndicator=document.getElementById('pageIndicator');
const progressKey='bookProgress:'+location.pathname;
function saveProgress(){{try{{localStorage.setItem(progressKey,JSON.stringify({{mode:bookMode.hidden?'movie':'book',page:current,time:movie.currentTime,updated:Date.now()}}))}}catch{{}}}}
slides.forEach((slide,index)=>{{const button=document.createElement('button'),img=document.createElement('img'),label=document.createElement('span');button.type='button';img.src=slide.querySelector('img').getAttribute('src');img.alt='';img.loading='lazy';label.textContent=`第 ${{index+1}} 页`;button.append(img,label);button.onclick=()=>{{showPage(index);pageGrid.hidden=true;pagePickerToggle.setAttribute('aria-expanded','false')}};pageGrid.append(button)}});
pagePickerToggle.onclick=()=>{{pageGrid.hidden=!pageGrid.hidden;pagePickerToggle.setAttribute('aria-expanded',String(!pageGrid.hidden))}};
function stopAudio(){{for(const audio of bookMode.querySelectorAll('audio'))audio.pause();if(explanationAudio){{explanationAudio.pause();explanationAudio=null}}tapRequest++}}
function showPage(index){{stopAudio();current=Math.max(0,Math.min(slides.length-1,index));slides.forEach((slide,i)=>{{slide.hidden=i!==current;slide.querySelector('.prev-page').disabled=i===0;slide.querySelector('.next-page').disabled=i===slides.length-1}});pageIndicator.textContent=`第 ${{current+1}} / ${{slides.length}} 页`;[...pageGrid.children].forEach((button,i)=>{{if(i===current)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current')}});const selected=slides[current];document.body.style.setProperty('--page-tint',selected.dataset.tint);if(!bookMode.hidden)document.body.style.setProperty('--page-image','url('+JSON.stringify(selected.querySelector('img').getAttribute('src'))+')');saveProgress()}}
function setMode(staticBook){{if(staticBook)movie.pause();else{{stopAudio();switchMovieVoice()}}movieMode.hidden=staticBook;bookMode.hidden=!staticBook;document.body.dataset.mode=staticBook?'book':'movie';if(staticBook)showPage(current);else document.body.style.setProperty('--page-image','url('+JSON.stringify(movie.getAttribute('poster'))+')');movieTab.setAttribute('aria-selected',String(!staticBook));bookTab.setAttribute('aria-selected',String(staticBook));saveProgress()}}
movieTab.onclick=()=>setMode(false);bookTab.onclick=()=>setMode(true);
const askForm=document.getElementById('askForm'),askQuestion=document.getElementById('askQuestion');
const askMic=document.getElementById('askMic'),askSubmit=document.getElementById('askSubmit');
const askStatus=document.getElementById('askStatus'),askAnswer=document.getElementById('askAnswer');
const askMatches=document.getElementById('askMatches');
function clockTime(seconds){{const value=Math.max(0,Math.floor(seconds));return Math.floor(value/60)+'分'+String(value%60).padStart(2,'0')+'秒'}}
askForm.onsubmit=async event=>{{
  event.preventDefault();const question=askQuestion.value.trim();if(!question){{askStatus.textContent='请先说出或输入问题。';return}}
  askSubmit.disabled=true;askAnswer.textContent='';askMatches.replaceChildren();askStatus.textContent='正在查找影片内容…';
  try{{const response=await fetch(askForm.parentElement.dataset.askUrl,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{question,current_time:movie.currentTime}})}});
    const data=await response.json();if(!response.ok)throw new Error(data.error||'检索失败');
    askStatus.textContent=data.scope==='current_frame'?'已查看当前画面。':(data.matches.length?'找到相关片段，点击可跳转播放。':'没有找到相关片段。');
    askAnswer.textContent=data.answer;
    for(const match of data.matches){{const button=document.createElement('button');button.type='button';button.className='ask-match';
      const heading=document.createElement('strong');heading.textContent=`第 ${{match.page}} 页 · ${{clockTime(match.time??match.start)}}`;
      const excerpt=document.createElement('span');excerpt.textContent=match.narration;button.append(heading,excerpt);
      button.onclick=async()=>{{movie.currentTime=match.time??match.start;if(data.scope!=='current_frame')try{{await movie.play()}}catch{{}}movie.scrollIntoView({{behavior:'smooth',block:'center'}})}};
      askMatches.append(button)}}
  }}catch(error){{askStatus.textContent=error.message||'检索失败，请重试'}}finally{{askSubmit.disabled=false}}
}};
const SpeechRecognition=window.SpeechRecognition||window.webkitSpeechRecognition;
const recognizer=SpeechRecognition?new SpeechRecognition():null;
if(recognizer){{recognizer.lang='zh-CN';recognizer.interimResults=false;recognizer.maxAlternatives=1;
  recognizer.onresult=event=>{{askQuestion.value=event.results[0][0].transcript;askStatus.textContent='已识别问题，正在查找…';askForm.requestSubmit()}};
  recognizer.onerror=event=>{{askStatus.textContent='语音识别失败：'+event.error+'。也可以输入文字提问。'}};
  recognizer.onend=()=>{{askMic.disabled=false}};
}}
let serverAsr=false;
fetch('/api/asr/status').then(response=>response.json()).then(data=>{{serverAsr=!!data.available}}).catch(()=>{{}});
function wav16k(buffer){{const source=buffer.getChannelData(0),ratio=buffer.sampleRate/16000;
  const samples=new Int16Array(Math.floor(source.length/ratio));for(let i=0;i<samples.length;i++){{const value=Math.max(-1,Math.min(1,source[Math.floor(i*ratio)]));samples[i]=value<0?value*32768:value*32767}}
  const bytes=new ArrayBuffer(44+samples.length*2),view=new DataView(bytes);const label=(offset,value)=>{{for(let i=0;i<value.length;i++)view.setUint8(offset+i,value.charCodeAt(i))}};
  label(0,'RIFF');view.setUint32(4,36+samples.length*2,true);label(8,'WAVE');label(12,'fmt ');view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);view.setUint32(24,16000,true);view.setUint32(28,32000,true);view.setUint16(32,2,true);view.setUint16(34,16,true);label(36,'data');view.setUint32(40,samples.length*2,true);for(let i=0;i<samples.length;i++)view.setInt16(44+i*2,samples[i],true);
  return new Blob([bytes],{{type:'audio/wav'}})}}
async function recordForServer(){{const stream=await navigator.mediaDevices.getUserMedia({{audio:true}});
  try{{const recorder=new MediaRecorder(stream),chunks=[];recorder.ondataavailable=event=>{{if(event.data.size)chunks.push(event.data)}};
    const stopped=new Promise(resolve=>recorder.onstop=resolve);recorder.start();askStatus.textContent='正在录音（最多 8 秒），再次点击结束…';
    await Promise.race([new Promise(resolve=>setTimeout(resolve,8000)),new Promise(resolve=>{{askMic.onclick=resolve}})]);
    if(recorder.state!=='inactive')recorder.stop();await stopped;askStatus.textContent='正在识别语音…';
    const context=new AudioContext();let decoded;try{{decoded=await context.decodeAudioData(await new Blob(chunks).arrayBuffer())}}finally{{await context.close()}}
    const form=new FormData();form.append('audio',wav16k(decoded),'question.wav');const response=await fetch('/api/asr',{{method:'POST',body:form}});const data=await response.json();if(!response.ok||!data.success)throw new Error(data.error||'语音识别失败');
    askQuestion.value=data.text;askStatus.textContent='已识别问题，正在查找…';askForm.requestSubmit();
  }}finally{{stream.getTracks().forEach(track=>track.stop())}}}}
askMic.onclick=async()=>{{movie.pause();if(serverAsr&&navigator.mediaDevices?.getUserMedia&&window.MediaRecorder){{try{{await recordForServer()}}catch(error){{if(recognizer){{askStatus.textContent='服务端识别失败，改用浏览器识别…';try{{recognizer.start()}}catch{{askStatus.textContent=error.message+'。也可以输入文字提问。'}}}}else askStatus.textContent=error.message+'。也可以输入文字提问。'}}finally{{askMic.onclick=askMicHandler}}}}
  else if(recognizer){{askMic.disabled=true;askStatus.textContent='正在听，请说出问题…';try{{recognizer.start()}}catch(error){{askStatus.textContent='麦克风启动失败：'+error.message;askMic.disabled=false}}}}
  else askStatus.textContent='当前浏览器和服务端都无法语音识别，请输入文字提问。'}};
const askMicHandler=askMic.onclick;
if(!recognizer&&!navigator.mediaDevices?.getUserMedia){{askMic.disabled=true;askMic.title='此浏览器不支持录音，请输入文字提问'}}
document.addEventListener('keydown',event=>{{if(bookMode.hidden||!['ArrowLeft','ArrowRight'].includes(event.key)||['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(event.key==='ArrowLeft')showPage(current-1);else showPage(current+1)}});
for(const slide of slides){{
  const narration=slide.querySelector('audio'),button=slide.querySelector('.narrate');
  slide.querySelector('.prev-page').onclick=()=>showPage(current-1);
  slide.querySelector('.next-page').onclick=()=>showPage(current+1);
  button.onclick=async()=>{{if(!narration.paused){{narration.pause();button.textContent='朗读本页';return}}stopAudio();
    if(bookVoice.value===originalVoice)narration.src=narration.getAttribute('data-original-audio')||narration.getAttribute('src');
    else narration.src='/api/read-book/'+encodeURIComponent(location.pathname.split('/')[3])+'/'+encodeURIComponent(location.pathname.split('/')[4])+'/pages/'+slide.dataset.storyPage+'/audio?speaker='+encodeURIComponent(bookVoice.value);
    narration.currentTime=0;button.textContent=bookVoice.value===originalVoice?'暂停朗读':'正在准备朗读…';
    try{{await narration.play();button.textContent='暂停朗读'}}catch{{button.textContent='朗读失败，请重试'}}}};
  narration.onended=()=>button.textContent='朗读本页';narration.onpause=()=>button.textContent='朗读本页';
  slide.querySelector('.recognition-close').onclick=()=>{{stopAudio();slide.querySelector('.recognition').hidden=true}};
  slide.querySelector('.image-button').onclick=async event=>{{
    const image=slide.querySelector('img'),rect=image.getBoundingClientRect();
    const scale=Math.max(rect.width/image.naturalWidth,rect.height/image.naturalHeight);
    const cropX=(image.naturalWidth*scale-rect.width)/2,cropY=(image.naturalHeight*scale-rect.height)/2;
    const x=event.detail===0?0.5:(event.clientX-rect.left+cropX)/(image.naturalWidth*scale);
    const y=event.detail===0?0.5:(event.clientY-rect.top+cropY)/(image.naturalHeight*scale);
    if(x<0||x>1||y<0||y>1)return;
    stopAudio();const request=++tapRequest,resultNode=slide.querySelector('.recognition'),resultText=resultNode.querySelector('.recognition-answer'),stage=slide.querySelector('.image-stage'),stageRect=stage.getBoundingClientRect();
    resultNode.style.left=Math.max(8,Math.min(stageRect.width-285,event.clientX-stageRect.left+12))+'px';
    resultNode.style.top=Math.max(8,Math.min(stageRect.height-80,event.clientY-stageRect.top+12))+'px';resultNode.hidden=false;resultText.textContent='正在识别这里…';
    try{{const response=await fetch(slide.dataset.recognizeUrl,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{x,y}})}});
      const result=await response.json();if(!response.ok)throw new Error(result.error||'识别失败');if(request!==tapRequest)return;
      resultText.textContent=result.answer;
      try{{const speech=await fetch('/api/library/vision-speech',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{text:result.answer,speaker:bookMode.dataset.speaker}})}});
        if(!speech.ok)return;const data=await speech.json();if(request!==tapRequest)return;explanationAudio=new Audio(data.audio_url);await explanationAudio.play()}}catch{{}}
    }}catch(error){{if(request===tapRequest)resultText.textContent=error.message}}
  }};
}}
let savedProgress=null;try{{savedProgress=JSON.parse(localStorage.getItem(progressKey)||'null')}}catch{{}}
showPage(savedProgress?.page??0);
if(new URLSearchParams(location.search).has('resume')&&savedProgress){{if(savedProgress.mode==='book')setMode(true);else if(Number.isFinite(savedProgress.time)){{const resumeTime=savedProgress.time;movie.addEventListener('loadedmetadata',()=>{{movie.currentTime=Math.min(resumeTime,movie.duration||resumeTime)}},{{once:true}})}}}}
movie.addEventListener('timeupdate',()=>{{if(!bookMode.hidden)return;const now=Date.now();if(!movie.dataset.savedAt||now-Number(movie.dataset.savedAt)>3000){{movie.dataset.savedAt=String(now);saveProgress()}}}});
</script></body></html>"""
    (folder / 'index.html').write_text(html, encoding='utf-8')
