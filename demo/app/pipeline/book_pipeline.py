"""Generate a complete, inspectable picture book from an imported book."""

from __future__ import annotations

import base64
from datetime import datetime
from html import escape
from io import BytesIO
import json
import math
from pathlib import Path
import os
import shutil
import subprocess
from threading import Lock
import time
from typing import Callable
from uuid import uuid4

import requests
from PIL import Image

from config import (
    TARGET_DIR, doubao_voice_api_key, image2video_api_key,
    image2video_model, image2video_url, image_api_key, image_model, text2image_api_key,
    text2image_model, text2image_url,
)
from grounded_story import _ask_model, generate_book_story, source_pages
from director_plan import (plan_story, revise_shot, revise_image_prompt,
                           refine_image_prompt, revise_motion_prompt, _split_text)
from visual_style import build_visual_brief, redraw_hint, describe_source_page, verify_source_weather
from scene_continuity import plan_scene_states, scene_instruction
from book_vision import (review_generated_page, review_generated_video, review_shot_pair,
                         review_source_scale, review_book_style, describe_shot_continuity, precompute_generated,
                         review_object_persistence, review_stacked_structure, review_scene_transition,
                         review_next_page_image, review_scene_conditions)
from book_import import page_image
from voice_preview import VOICES
import custom_voice_db
from media_agents.generator_tts import TTSGenerator
from config import voice_clone_tts_api_url
from book_output import assemble, build_static_pages, ffmpeg_executable, write_cover, write_viewer as _write_viewer, _duration, _run


ROOT = Path(TARGET_DIR) / "output_dir" / "books"
VOICE_URL = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
SPEAKER = "zh_female_vv_uranus_bigtts"
_voice_audio_lock = Lock()
_movie_voice_lock = Lock()
QUALITY_REVIEW_ENABLED = os.environ.get('BOOK_QUALITY_REVIEW', '0') != '0'


class GenerationCancelled(Exception):
    """Raised when the user cancels a complete-book run."""


def _remove_run(folder: Path) -> None:
    root = ROOT.resolve()
    target = folder.resolve()
    if target.parent.parent != root:
        raise RuntimeError("无效的生成目录")
    shutil.rmtree(target)


def _check(response: requests.Response) -> dict:
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(f"HTTP {response.status_code}: 非 JSON 响应") from exc
    if not response.ok or data.get("error"):
        error = data.get("error", data)
        raise RuntimeError(f"HTTP {response.status_code}: {error}")
    return data


def _save_image(session: requests.Session, chapter: dict, index: int,
                folder: Path, previous: Path | None, check_cancel=None,
                source_reference: bytes | None = None, source_hint: str = '',
                revision_hint: str = '', output_name: str | None = None,
                reference_purpose: str = 'source',
                style_reference: bytes | None = None,
                director_prompt: str = '') -> Path:
    if check_cancel:
        check_cancel()
    prompt = (
        "请创作一幅新的儿童绘本插画，不要复制、描摹、裁切放大已有绘本页面。"
        + ("提供两张独立参考图：第一张是本页原书，只提取人物、道具和动作关系；第二张是相邻生成页，只学习其人物设计、柔和水彩笔触与色彩。创作符合本页故事的新画面，不复制原书文字、版式或水印。"
           if source_reference and style_reference and reference_purpose == 'multi' else
           "参考图片左右并排：左侧是本页原书事实参考，只提取人物、道具和关系；右侧是相邻生成页的画风参考，沿用其人物设计、水彩笔触与色彩。创作本页新画面，不复制原书文字、版式或水印。"
           if source_reference and reference_purpose == 'dual' else
           "输入图片是同一本书上一页的画风参考；沿用它的柔和水彩笔触、色彩和人物设计，但根据本页故事创作新的构图与动作。"
           if source_reference and reference_purpose == 'style' else
           "输入参考页只用于辨认角色身份、外貌特征、关键道具和故事事实；不要沿用原画的构图、笔触、底色或背景布局。"
           if source_reference else "严格依据下方情节与画面要点，不要新增未提到的角色或事件。")
        + "全书统一采用细腻的手绘水粉与彩铅混合风格：温暖明亮的色彩、柔和自然光、清晰的角色轮廓、"
        "画面事实优先于装饰：先确定角色数量、相对位置、大小比例、谁与谁接触，再安排背景与细节。"
        "丰富而不杂乱的前中后景、具有情感的表情和富有童趣的动作。输出横向完整画面。"
        "角色数量、关键动作与道具关系必须忠于原书，不能增加原书不存在的角色或改写事件。"
        "只允许出现全书故事和原页画面中有依据的角色，不增加陌生人物或拟人角色。"
        "画面焦点落在本页主要动作上；单幅画，不要拼贴、分格、文字、边框或水印。"
        f"本页情节：{chapter['text'][:350]}。"
        + (f"原书画面要点：{source_hint[:1500]}。" if source_hint else "")
        + (f"导演画面提示：{director_prompt[:500]}。只呈现导演指定的一个时刻，不把本页其他时刻拼入同一幅画。"
           if director_prompt else "")
        + (f"上次生成的问题，必须修正：{revision_hint[:240]}。" if revision_hint else "")
    )
    payload = {"model": text2image_model, "prompt": prompt, "size": "1.5K",
               "response_format": "b64_json", "watermark": False}
    if source_reference and style_reference:
        payload["image"] = [
            "data:image/jpeg;base64," + base64.b64encode(source_reference).decode(),
            "data:image/png;base64," + base64.b64encode(style_reference).decode(),
        ]
    elif source_reference:
        payload["image"] = "data:image/jpeg;base64," + base64.b64encode(source_reference).decode()
    elif previous:
        payload["image"] = "data:image/png;base64," + base64.b64encode(previous.read_bytes()).decode()
    try:
        data = _check(session.post(
            text2image_url, headers={"Authorization": f"Bearer {text2image_api_key}"},
            json=payload, timeout=180,
        ))
    except RuntimeError as exc:
        if 'InputTextSensitiveContentDetected' not in str(exc):
            raise
        rewritten = _ask_model(
            'Rewrite the supplied image instruction as a short, neutral visual description '
            'for a children\'s picture book. Keep the visible characters, setting, action, '
            'and their relationships. Remove dialogue, quoted text, and abstract backstory. '
            'Describe one moment only. Return only the new image instruction.',
            prompt, max_tokens=450, check_cancel=check_cancel,
        ).strip()
        if not rewritten:
            raise
        payload['prompt'] = rewritten[:1000]
        data = _check(session.post(
            text2image_url, headers={"Authorization": f"Bearer {text2image_api_key}"},
            json=payload, timeout=180,
        ))
    if check_cancel:
        check_cancel()
    item = data["data"][0]
    path = folder / (output_name or f"page_{index:02d}.png")
    if item.get("b64_json"):
        path.write_bytes(base64.b64decode(item["b64_json"]))
    elif item.get("url"):
        if check_cancel:
            check_cancel()
        image = session.get(item["url"], timeout=60)
        if check_cancel:
            check_cancel()
        image.raise_for_status()
        path.write_bytes(image.content)
    else:
        raise RuntimeError("图片 API 未返回图像数据")
    return path


def _save_source_image(slug: str, source_index: int, index: int, folder: Path) -> Path:
    transcript_image = Path(TARGET_DIR) / 'dateset' / slug / f'{source_index + 1:02d}.jpg'
    image_bytes = transcript_image.read_bytes() if transcript_image.is_file() else page_image(slug, source_index)
    path = folder / f'page_{index:02d}.png'
    with Image.open(BytesIO(image_bytes)) as image:
        image.convert('RGB').save(path, format='PNG')
    return path


def _save_audio(session: requests.Session, text: str, index: int, folder: Path,
                speaker: str, check_cancel=None, section_id: str = '') -> Path:
    if check_cancel:
        check_cancel()
    profile = custom_voice_db.get(speaker)
    if profile:
        if voice_clone_tts_api_url in {'', 'xxxx'}:
            raise RuntimeError('尚未配置自定义音色语音合成 API')
        path = folder / f"page_{index:02d}.wav"
        result = TTSGenerator(voice_clone_tts_api_url, profile['text_prompt'],
                              profile['audio_prompt'], str(uuid4())).infer_text(
                                  text, output_file=str(path),
                                  lang='en' if speaker.startswith('en_') else 'cn')
        if check_cancel:
            check_cancel()
        if not result or not path.is_file() or not path.stat().st_size:
            raise RuntimeError('自定义音色未返回音频')
        return path
    headers = {"X-Api-Key": doubao_voice_api_key, "X-Api-Resource-Id": "seed-tts-2.0",
               "Content-Type": "application/json"}
    payload = {"req_params": {"text": text, "speaker": speaker,
                              "audio_params": {"format": "mp3", "sample_rate": 24000,
                                               "speech_rate": 0, "loudness_rate": 0},
                              "additions": json.dumps({'section_id': section_id})
                              if section_id else '{}'}}
    path = folder / f"page_{index:02d}.mp3"
    for attempt in range(3):
        if check_cancel:
            check_cancel()
        try:
            headers['X-Api-Request-Id'] = str(uuid4())
            with session.post(VOICE_URL, headers=headers, json=payload,
                              timeout=90, stream=True) as response:
                response.raise_for_status()
                with path.open("wb") as output:
                    for line in response.iter_lines():
                        if check_cancel:
                            check_cancel()
                        if not line:
                            continue
                        content = line.decode("utf-8").removeprefix("data:").strip()
                        try:
                            event = json.loads(content)
                        except ValueError:
                            continue
                        if event.get("code") not in (None, 0, 20000000):
                            raise RuntimeError(f"TTS 错误 {event.get('code')}: {event.get('message')}")
                        if event.get("data"):
                            output.write(base64.b64decode(event["data"]))
            if path.stat().st_size:
                return path
            raise RuntimeError("TTS 未返回音频")
        except requests.RequestException:
            path.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("TTS 未返回音频")


def narration_for_voice(folder: Path, manifest: dict, page_number: int, speaker: str) -> Path:
    """Return cached page narration, creating a selected voice only when played."""
    import hashlib

    pages = manifest.get('pages') or []
    if not 1 <= page_number <= len(pages):
        raise ValueError('绘本页不存在')
    page = pages[page_number - 1]
    if speaker == manifest.get('speaker'):
        return folder / page['audio']
    if speaker not in VOICES and not custom_voice_db.get(speaker):
        raise ValueError('不支持此音色')
    if speaker in VOICES and doubao_voice_api_key in {'', 'xxxx'}:
        raise RuntimeError('语音服务尚未配置')
    digest = hashlib.sha256(speaker.encode('utf-8')).hexdigest()[:16]
    target_dir = folder / 'voice_audio' / digest
    extension = '.wav' if custom_voice_db.get(speaker) else '.mp3'
    target = target_dir / f'page_{page_number:02d}{extension}'
    if target.is_file() and target.stat().st_size > 1000:
        return target
    # A single process lock prevents duplicate API requests for the same page.
    with _voice_audio_lock:
        if target.is_file() and target.stat().st_size > 1000:
            return target
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            with requests.Session() as session:
                generated = _save_audio(session, str(page['text']), page_number,
                                        target_dir, speaker)
            if not generated.is_file() or generated.stat().st_size <= 1000:
                raise RuntimeError('朗读音频生成失败')
        except Exception:
            target.unlink(missing_ok=True)
            raise
    return target


def _tempo_filters(ratio: float) -> list[str]:
    """Keep atempo stages in FFmpeg's supported 0.5–2 range."""
    if ratio <= 0 or not math.isfinite(ratio):
        raise ValueError('朗读时长无效')
    stages = []
    while ratio > 2:
        stages.append('atempo=2')
        ratio /= 2
    while ratio < .5:
        stages.append('atempo=0.5')
        ratio /= .5
    stages.append(f'atempo={ratio:.6f}')
    return stages


def movie_for_voice(folder: Path, manifest: dict, speaker: str) -> Path:
    """Mux a cached alternate narration into the existing video without re-encoding it."""
    import hashlib

    if speaker == manifest.get('speaker'):
        return folder / 'movie.mp4'
    pages = manifest.get('pages') or []
    timings = (manifest.get('movie') or {}).get('page_timings') or []
    if not pages or len(pages) != len(timings):
        raise ValueError('影片缺少完整的逐页时间线')
    digest = hashlib.sha256(speaker.encode('utf-8')).hexdigest()[:16]
    target_dir = folder / 'voice_audio' / digest
    movie = target_dir / 'movie.mp4'
    if movie.is_file() and movie.stat().st_size > 1000:
        return movie
    with _movie_voice_lock:
        if movie.is_file() and movie.stat().st_size > 1000:
            return movie
        ffmpeg = ffmpeg_executable()
        audio_files = [narration_for_voice(folder, manifest, int(page['number']), speaker)
                       for page in pages]
        target_dir.mkdir(parents=True, exist_ok=True)
        audio_tmp = target_dir / 'movie_audio.tmp.m4a'
        movie_tmp = target_dir / 'movie.tmp.mp4'
        try:
            filters = []
            for index, (audio, timing) in enumerate(zip(audio_files, timings)):
                duration = float(timing['duration'])
                source_duration = _duration(ffmpeg, audio)
                stages = _tempo_filters(source_duration / duration)
                filters.append(f'[{index}:a]aresample=48000,' + ','.join(stages) +
                               f',apad,atrim=duration={duration:.3f},asetpts=PTS-STARTPTS[a{index}]')
            output = 'a0'
            for index in range(1, len(audio_files)):
                next_output = f'x{index}'
                filters.append(f'[{output}][a{index}]acrossfade=d=0.25:c1=tri:c2=tri[{next_output}]')
                output = next_output
            command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y']
            for audio in audio_files:
                command.extend(['-i', str(audio)])
            command.extend(['-filter_complex', ';'.join(filters), '-map', f'[{output}]',
                            '-c:a', 'aac', '-b:a', '160k', str(audio_tmp)])
            _run(command, timeout=300)
            _run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                  '-i', str(folder / 'movie.mp4'), '-i', str(audio_tmp),
                  '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'copy',
                  '-movflags', '+faststart', '-shortest', str(movie_tmp)], timeout=300)
            movie_tmp.replace(movie)
        finally:
            audio_tmp.unlink(missing_ok=True)
            movie_tmp.unlink(missing_ok=True)
    return movie


def _save_video(session: requests.Session, image: Path, text: str,
                index: int, folder: Path, check_cancel=None,
                wait_cancel=None, previous_text: str = '',
                source_hint: str = '', revision_hint: str = '',
                duration: int = 5, shot_prompt: str = '',
                model_override: str = '',
                anchor_last_frame: bool = False,
                 output_name: str | None = None,
                 last_frame: Path | None = None) -> tuple[Path, str]:
    if check_cancel:
        check_cancel()
    if not 4 <= duration <= 15:
        raise ValueError('镜头时长必须在 4 到 15 秒之间')
    endpoint = image2video_url.rstrip("/") + "/contents/generations/tasks"
    headers = {"Authorization": f"Bearer {image2video_api_key}"}
    image_data = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    prompt = (
        "以输入图为首帧的二维儿童绘本短动画。全程保留首帧的角色脸型、发型、服装、道具、构图和手绘笔触，"
        "保留纸面颜料纹理，不改成平滑塑料、三维或摄影质感。只让故事动作清楚、缓慢地发生，"
        "人物数量不变，身体和道具不变形，不新增文字或水印。不得新增首帧和全书故事、原页图像中都不存在的人物或拟人角色。镜头固定在三脚架上，主体始终完整可见。可数的硬质部件彼此独立，不融合、不穿透；下落遵守重力。"
        "若首帧已有完成的堆叠结构，保持各部件的位置、形状、数量与清楚边界；不得让新部件覆盖或替代原有顶件。难以可靠表现放置时，改为人物指向、数数或欣赏已完成结构。"
        + f"动作：{text[:95]}。"
         + (f"导演镜头提示：{shot_prompt[:350]}。" if shot_prompt else "")
        + (f"上次问题：{revision_hint[:80]}。" if revision_hint else "")
    )[:700]
    payload = {
        "model": model_override or image2video_model,
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_data}, "role": "first_frame"},
        ],
        "duration": duration, "resolution": "720p", "ratio": "adaptive",
        "generate_audio": False, "watermark": False,
    }
    if last_frame:
        last_data = 'data:image/png;base64,' + base64.b64encode(last_frame.read_bytes()).decode()
        payload['content'].append(
            {"type": "image_url", "image_url": {"url": last_data}, "role": "last_frame"})
    elif anchor_last_frame:
        payload['content'].append(
            {"type": "image_url", "image_url": {"url": image_data}, "role": "last_frame"})
    try:
        created = _check(session.post(endpoint, headers=headers, json=payload, timeout=60))
    except RuntimeError as exc:
        if 'OutputVideoSensitiveContentDetected.PolicyViolation' not in str(exc):
            raise
        return _fallback_video(image, index, folder, str(exc), output_name)
    if check_cancel:
        check_cancel()
    task_id = created["id"]
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if check_cancel:
            check_cancel()
        try:
            task = _check(session.get(endpoint + "/" + task_id, headers=headers, timeout=30))
        except RuntimeError as exc:
            if 'OutputVideoSensitiveContentDetected.PolicyViolation' not in str(exc):
                raise
            return _fallback_video(image, index, folder, str(exc), output_name)
        if check_cancel:
            check_cancel()
        if task.get("status") == "succeeded":
            url = (task.get("content") or {}).get("video_url")
            if not url:
                raise RuntimeError(f"视频任务 {task_id} 成功但没有下载链接")
            response = session.get(url, timeout=120)
            if check_cancel:
                check_cancel()
            response.raise_for_status()
            path = folder / (output_name or f"page_{index:02d}.mp4")
            path.write_bytes(response.content)
            return path, task_id
        if task.get("status") in {"failed", "cancelled", "expired"}:
            if 'OutputVideoSensitiveContentDetected.PolicyViolation' in str(task.get('error', '')):
                return _fallback_video(image, index, folder, str(task.get('error')), output_name)
            raise RuntimeError(f"视频任务 {task_id}: {task.get('error') or task['status']}")
        if wait_cancel:
            wait_cancel(8)
        else:
            time.sleep(8)
    raise TimeoutError(f"视频任务 {task_id} 超过 10 分钟仍未完成")


def _fallback_video(image: Path, index: int, folder: Path, reason: str,
                    output_name: str | None = None) -> tuple[Path, str]:
    try:
        return _save_motion_video(image, index, folder, output_name), 'local-motion'
    except Exception as exc:
        raise RuntimeError(f'视频接口拒绝生成：{reason}；原图镜头补齐失败：{exc}') from exc


def _save_motion_video(image: Path, index: int, folder: Path,
                       output_name: str | None = None) -> Path:
    """Keep the supplied art intact when the video service rejects an animation."""
    path = folder / (output_name or f'page_{index:02d}.mp4')
    command = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-y',
               '-loop', '1', '-i', str(image), '-vf',
               "scale=960:720:force_original_aspect_ratio=decrease,"
               "pad=960:720:(ow-iw)/2:(oh-ih)/2:color=white,"
               "zoompan=z='min(zoom+0.0004,1.04)':x='iw/2-(iw/zoom/2)':"
               "y='ih/2-(ih/zoom/2)':d=96:s=960x720:fps=24",
               '-frames:v', '96', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f'原图镜头生成失败：{result.stderr[-500:]}')
    return path


def generate(slug: str, language: str = "简体中文",
             progress: Callable[[int, int, str], None] | None = None,
             speaker: str = SPEAKER, check_cancel=None,
             wait_cancel=None, story_override: dict | None = None,
             art_mode: str = 'redraw', display_title: str = '') -> dict:
    """Run every chapter; write a manifest after each successful step."""
    if art_mode not in {'redraw', 'original'}:
        raise ValueError('插画模式无效')
    if any(key in {"", "xxxx"} for key in
           (text2image_api_key, image2video_api_key)):
        raise RuntimeError("图片、视频或语音 API Key 未配置")
    if art_mode == 'redraw' and (image_api_key in {'', 'xxxx'} or image_model in {'', 'xxxx'}):
        raise RuntimeError('重新绘制插画需要配置自动画面复核模型')
    if speaker in VOICES and doubao_voice_api_key in {'', 'xxxx'}:
        raise RuntimeError('豆包语音 API Key 未配置')
    if speaker not in VOICES and not custom_voice_db.get(speaker):
        raise ValueError("不支持此音色")
    if speaker not in VOICES and voice_clone_tts_api_url in {'', 'xxxx'}:
        raise RuntimeError('尚未配置自定义音色语音合成 API')
    ffmpeg_executable()
    if check_cancel:
        check_cancel()
    if progress:
        progress(0, 0, "故事改编")
    if story_override is None:
        story = generate_book_story(slug, language, check_cancel=check_cancel, persist=False,
                                    one_chapter_per_page=True)
    else:
        chapters = story_override.get('chapters', [])
        if story_override.get('source_kind') == 'original creation':
            expected = list(range(1, len(chapters) + 1))
        else:
            pages, _ = source_pages(slug)
            expected = [page['index'] + 1 for page in pages]
        references = [chapter.get('source_pages') for chapter in chapters]
        valid_mapping = (references == [[number] for number in expected] if art_mode == 'original'
                         else [number for group in references if isinstance(group, list) for number in group] == expected)
        if story_override.get('language') != language or not valid_mapping:
            raise ValueError('预先核对的故事稿与原书页数或语言不匹配')
        if not all(chapter.get('text', '').strip() for chapter in chapters):
            raise ValueError('预先核对的故事稿有空白页')
        story = story_override
    if check_cancel:
        check_cancel()
    source_by_number = {}
    if story.get('source_kind') != 'original creation':
        source_by_number = {page['index'] + 1: page for page in source_pages(slug)[0]}
    folder = ROOT / slug / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"book": slug, "language": language, "speaker": speaker, "story": story,
                "art_mode": art_mode, "visual_style_version": 3,
                "generation_models": {"image": text2image_model,
                                      "video": image2video_model,
                                      "video_quality_retry": image2video_model,
                                      "visual_review": image_model},
                 "prompt_versions": {"story": 5, "director": 5, "visual_brief": 3,
                                     "illustration": 5, "video": 6},
                "quality_policy": {"image_attempts": 4 if QUALITY_REVIEW_ENABLED else 1,
                                   "video_attempts": 3 if QUALITY_REVIEW_ENABLED else 1,
                                   "review": "enabled" if QUALITY_REVIEW_ENABLED else "disabled"},
                "status": "running", "pages": [], "trace": [], "handoffs": []}
    if display_title:
        manifest['display_title'] = display_title[:60]
    manifest_path = folder / "manifest.json"

    def save() -> None:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def record(stage: str, page_number: int | None, started: float,
               outcome: str = 'success', **details) -> None:
        manifest['trace'].append({'stage': stage, 'page': page_number,
                                  'duration_ms': round((time.monotonic() - started) * 1000),
                                  'outcome': outcome, **details})
        save()

    def handoff(sender: str, receiver: str, task: str, page_number: int | None,
                **details) -> None:
        manifest['handoffs'].append({'from': sender, 'to': receiver,
                                     'task': task, 'page': page_number, **details})
        save()

    save()
    with requests.Session() as session:
        try:
            book_brief = ''
            if art_mode == 'redraw':
                if progress:
                    progress(0, len(story['chapters']), '角色设定')
                started = time.monotonic()
                brief_pages = list(source_by_number.values()) or [
                    {'index': index, 'original': chapter['text'], 'image_url': None}
                    for index, chapter in enumerate(story['chapters'][:3])]
                book_brief, brief_source = build_visual_brief(
                    slug, brief_pages, page_image, session)
                manifest['visual_brief'] = book_brief
                manifest['visual_brief_source'] = brief_source
                record('visual_brief', None, started, decision=brief_source,
                       model=image_model if brief_source == 'vision_model' else None)
            if progress:
                progress(0, len(story['chapters']), '整片分镜')
            started = time.monotonic()
            director_chapters = []
            source_weather_checks = []
            for chapter in story['chapters']:
                observations = []
                weather_checks = []
                for number in chapter.get('source_pages', []):
                    if number not in source_by_number:
                        continue
                    source_page = source_by_number[number]
                    observation = source_page.get('illustration_hint', '')
                    if art_mode == 'redraw' and source_page.get('image_url'):
                        last_error = None
                        for _ in range(2):
                            try:
                                observation = describe_source_page(
                                    page_image(slug, number - 1), chapter['text'], session)
                                break
                            except (RuntimeError, requests.RequestException, KeyError, OSError) as exc:
                                last_error = exc
                        else:
                            manifest.setdefault('source_observation_failures', []).append(
                                {'source_page': number, 'error': str(last_error)[:160]})
                        try:
                            weather = verify_source_weather(page_image(slug, number - 1), session)
                            weather_checks.append(weather)
                            observation = (f"独立原图天气复核：{weather['weather']}，"
                                           f"证据：{weather['evidence']}。 " + observation)
                        except (RuntimeError, requests.RequestException, KeyError, OSError) as exc:
                            manifest.setdefault('source_weather_failures', []).append(
                                {'source_page': number, 'error': str(exc)[:160]})
                    observations.append(observation)
                source_weather_checks.append(weather_checks)
                director_chapters.append({**chapter,
                                          'visual_observation': ' '.join(observations)})
            scene_states = plan_scene_states(director_chapters, check_cancel)
            weather_names = {'sunny': '晴', 'rainy': '雨', 'cloudy': '阴',
                             'not_visible': '不可见', 'uncertain': '不确定'}
            for chapter, scene, checks in zip(director_chapters, scene_states,
                                              source_weather_checks):
                if len(checks) == 1:
                    scene['visible_weather'] = weather_names[checks[0]['weather']]
                    scene['visual_evidence'] = checks[0]['evidence']
                    scene['source_weather_verified'] = True
                chapter['scene_state'] = scene
            manifest['scene_states'] = scene_states
            director_story = {**story, 'chapters': director_chapters}
            manifest['source_visual_observations'] = [
                item['visual_observation'] for item in director_chapters]
            director_plan = plan_story(director_story, book_brief, check_cancel)
            manifest['director_plan'] = director_plan
            handoff('story_editor', 'director', 'plan_whole_book', None,
                    source=director_plan['source'], shots=len(director_plan['shots']))
            record('director_plan', None, started, decision=director_plan['source'],
                   model='story_writer' if director_plan['source'] == 'director_model' else None,
                   shots=len(director_plan['shots']))
            for index, chapter in enumerate(story["chapters"], 1):
                if check_cancel:
                    check_cancel()
                if progress:
                    progress(index, len(story["chapters"]), "插画")
                if check_cancel:
                    check_cancel()
                red_terms = sorted({term
                                    for source_number in chapter['source_pages']
                                    for term in source_by_number.get(source_number, {}).get('source_red_terms', [])
                                    if term in chapter['text']})
                page = {"number": index, "text": chapter["text"],
                        "source_pages": chapter["source_pages"],
                        "source_red_terms": red_terms}
                manifest["pages"].append(page)
                save()
                source_number = chapter['source_pages'][0]
                source_page = source_by_number.get(source_number) if source_number else None
                source_image = (page_image(slug, source_number - 1)
                                if source_page and source_page.get('image_url') else None)
                visual_hint = redraw_hint(slug, source_page, book_brief)
                scene_state = scene_states[index - 1]
                scene_hint = scene_instruction(scene_state)
                page['scene_state'] = scene_state
                page_shots = [shot for shot in director_plan['shots'] if shot['page'] == index]
                page_director_prompt = page_shots[0].get('image_prompt', '') if page_shots else ''
                if page_director_prompt and director_chapters[index - 1]['visual_observation']:
                    page_director_prompt = refine_image_prompt(
                        page_director_prompt, chapter['text'],
                        director_chapters[index - 1]['visual_observation'], check_cancel,
                        visual_brief=book_brief)
                multi_scene = any(marker in director_chapters[index - 1]['visual_observation']
                                  for marker in ('第二幅', '右幅', '右半页', '第二张'))
                multi_panel_source = any(marker in director_chapters[index - 1]['visual_observation']
                                         for marker in ('两幅', '两组', '第二幅', '右幅', '右半页', '第二张', '左右'))
                if len(chapter['source_pages']) > 1:
                    extra_hints = [source_by_number[number].get('illustration_hint', '')
                                   for number in chapter['source_pages'][1:] if number in source_by_number]
                    visual_hint += ' ' + ' '.join(hint for hint in extra_hints if hint)
                started = time.monotonic()
                if art_mode == 'original' and source_page and source_page.get('image_url'):
                    image = _save_source_image(slug, source_number - 1, index, folder)
                    page['art_source'] = 'original_page'
                else:
                    revision_hint = ''
                    for attempt in range(1, 5):
                        style_anchor = (folder / manifest['pages'][index - 2]['image']
                                        if index > 1 and manifest['pages'][index - 2].get('image') else None)
                        use_style_only = style_anchor is not None and attempt == 1
                        first_beat = page_shots[0]['beat'] if page_shots else chapter['text']
                        image = _save_image(session, {'text': first_beat}, index, folder, None, check_cancel,
                                            source_reference=(style_anchor.read_bytes() if use_style_only else
                                                              source_image if attempt > 1 else None),
                                            style_reference=(style_anchor.read_bytes()
                                                             if source_image and style_anchor and not use_style_only else None),
                                            reference_purpose='style' if use_style_only else 'multi',
                                            source_hint=(scene_hint if len(page_shots) > 1 or multi_panel_source else
                                                         scene_hint + ' ' + visual_hint),
                                            revision_hint=revision_hint,
                                            director_prompt=page_director_prompt)
                        if check_cancel:
                            check_cancel()
                        if not QUALITY_REVIEW_ENABLED:
                            page['image_review'] = {'status': 'skipped', 'reason': 'quality_gate_disabled'}
                            record('image_review', index, started, outcome='skipped', attempt=attempt)
                            break
                        review = review_generated_page(
                            image, page_director_prompt if multi_panel_source and page_director_prompt
                            else chapter['text'], visual_hint, source_reference=source_image)
                        if review['passed'] and source_image and not multi_panel_source:
                            scale_review = review_source_scale(source_image, image,
                                                               chapter['text'])
                            record('source_scale_review', index, started,
                                   outcome='success' if scale_review['passed'] else 'retry',
                                   attempt=attempt, issues=scale_review['issues'], model=image_model)
                            if not scale_review['passed']:
                                review = {**review, 'passed': False,
                                          'issues': review['issues'] + scale_review['issues']}
                        if review['passed'] and source_image:
                            weather_review = review_scene_conditions(
                                source_image, image, scene_state)
                            page['scene_review'] = weather_review
                            if not weather_review['passed']:
                                review = {**review, 'passed': False,
                                          'issues': review['issues'] + weather_review['issues']}
                        if review['passed'] and style_anchor and style_anchor.is_file():
                            style_review = review_book_style(style_anchor, image)
                            record('book_style_review', index, started,
                                   outcome='success' if style_review['passed'] else 'retry',
                                   attempt=attempt, issues=style_review['issues'])
                            if not style_review['passed']:
                                review = {**review, 'passed': False,
                                          'issues': review['issues'] + style_review['issues']}
                        record('image_review', index, started,
                               outcome='success' if review['passed'] else 'retry',
                               attempt=attempt, issues=review['issues'],
                               width=review['width'], height=review['height'], model=image_model)
                        if review['passed']:
                            page['image_review'] = {'passed': True, 'attempts': attempt}
                            break
                        revision_hint = '；'.join(review['issues']) or '主角、动作或画面结构不符合要求'
                        if attempt < 4:
                            page_director_prompt = revise_image_prompt(
                                page_director_prompt, chapter['text'], visual_hint,
                                review['issues'], check_cancel)
                        handoff('visual_reviewer', 'illustrator', 'revise_page_image', index,
                                attempt=attempt, feedback=revision_hint[:240])
                    else:
                        page['image_review'] = {
                            'passed': False, 'status': 'accepted_with_warnings',
                            'attempts': 4, 'issues': review['issues'],
                        }
                        record('image_review_override', index, time.monotonic(),
                               outcome='accepted_with_warnings', issues=review['issues'])
                    if 'art_source' not in page:
                        page['art_source'] = 'generated'
                if QUALITY_REVIEW_ENABLED and index > 1 and manifest['pages'][index - 2].get('shots'):
                    from movie_index import frame_at
                    previous_page = manifest['pages'][index - 2]
                    previous_clip = folder / previous_page['shots'][-1]['video']
                    state_review = review_next_page_image(
                        previous_clip, image, previous_page['text'], chapter['text'])
                    if (not state_review['passed'] and
                            not any('无效' in issue or '没有有效结果' in issue
                                    for issue in state_review['issues'])):
                        record('page_state_continuity', index, time.monotonic(),
                               outcome='review_warning_keep_current_scene',
                               issues=state_review['issues'])
                page["image"] = image.name
                record('illustration', index, started, source_pages=chapter['source_pages'],
                       decision='text_and_visual_brief' if page['art_source'] == 'generated' else 'original_page',
                       model=text2image_model if page['art_source'] == 'generated' else None)
                if progress:
                    progress(index, len(story["chapters"]), "旁白")
                if check_cancel:
                    check_cancel()
                started = time.monotonic()
                audio = _save_audio(session, chapter["text"], index, folder, speaker,
                                    check_cancel, section_id=folder.name)
                page["audio"] = audio.name
                record('narration_audio', index, started, speaker=speaker)
                audio_seconds = _duration(ffmpeg_executable(), audio)
                planned = [dict(shot) for shot in director_plan['shots'] if shot['page'] == index]
                if audio_seconds > 14 and len(planned) == 1:
                    opening, closing = _split_text(chapter['text'])
                    planned[0]['beat'] = opening
                    planned.append({**planned[0], 'number': 2, 'beat': closing,
                                    'framing': 'medium',
                                    'motion': '接续上一镜头，平稳呈现故事动作'})
                    record('director_adjustment', index, time.monotonic(),
                           decision='split_long_narration', audio_seconds=round(audio_seconds, 2))
                weights = sum(shot['weight'] for shot in planned)
                page['shots'] = []
                continuity_card = ''
                if art_mode == 'redraw' and len(planned) > 1:
                    started = time.monotonic()
                    try:
                        continuity_card = describe_shot_continuity(image)
                        record('continuity_card', index, started,
                               card=continuity_card, model=image_model)
                        handoff('visual_reviewer', 'illustrator', 'preserve_visible_identity',
                                index, card=continuity_card)
                    except (RuntimeError, requests.RequestException) as exc:
                        record('continuity_card', index, started,
                               outcome='use_book_brief', reason=str(exc)[:160])
                previous_text = story['chapters'][index - 2]['text'] if index > 1 else ''
                for shot in planned:
                    if check_cancel:
                        check_cancel()
                    number = shot['number']
                    if progress:
                        progress(index, len(story['chapters']), f'视频镜头 {number}/{len(planned)}')
                    shot_image = image
                    if number > 1 and page['shots'] and not shot.get('scene_change'):
                        from movie_index import frame_at
                        previous_clip = folder / page['shots'][-1]['video']
                        shot_image = folder / f'shot_{index:02d}_{number:02d}_first.png'
                        frame_bytes = frame_at(
                            previous_clip, max(.2, _duration(ffmpeg_executable(), previous_clip) - .15))
                        with Image.open(BytesIO(frame_bytes)) as last_frame_image:
                            last_frame_image.save(shot_image)
                        record('shot_first_frame', index, time.monotonic(),
                               shot=number, source='previous_video_last_frame')
                    elif number > 1 and art_mode == 'redraw':
                        shot_name = f'shot_{index:02d}_{number:02d}.png'
                        shot_hint = ((scene_hint if shot.get('scene_change') else visual_hint)
                                     + ('' if shot.get('scene_change') else f'。同页首镜头可见的连续性要点：{continuity_card}。')
                                     + f'本镜头采用{shot["framing"]}景别，'
                                     f'重点呈现：{shot["beat"][:140]}。'
                                     + ('这是新地点或新画面状态，应独立构图，不复制上一镜头的背景。'
                                        if shot.get('scene_change') else ''))
                        image_issue = ''
                        passed = False
                        for image_attempt in range(1, 4):
                            started = time.monotonic()
                            try:
                                shot_image = _save_image(
                                    session, {'text': shot['beat']}, index, folder, None,
                                    check_cancel, source_reference=(image.read_bytes() if shot.get('scene_change') else None),
                                    reference_purpose='style' if shot.get('scene_change') else 'source',
                                    source_hint=shot_hint,
                                    revision_hint=image_issue, output_name=shot_name,
                                    director_prompt=shot.get('image_prompt', ''))
                            except (RuntimeError, requests.RequestException) as exc:
                                image_issue = str(exc)[:240]
                                break
                            if check_cancel:
                                check_cancel()
                            if not QUALITY_REVIEW_ENABLED:
                                passed = True
                                record('shot_image_review', index, started,
                                       outcome='skipped', shot=number, attempt=image_attempt)
                                break
                            page_review = review_generated_page(shot_image, shot['beat'], shot_hint)
                            pair_review = (review_shot_pair(image, shot_image, book_brief)
                                           if page_review['passed'] else {'passed': False, 'issues': []})
                            issues = page_review['issues'] + pair_review['issues']
                            passed = page_review['passed'] and pair_review['passed']
                            record('shot_image_review', index, started,
                                   outcome='success' if passed else 'retry',
                                   shot=number, attempt=image_attempt, issues=issues,
                                   model=image_model)
                            if passed:
                                break
                            image_issue = '；'.join(issues) or '角色与本页插画不一致'
                            if image_attempt < 3:
                                shot['image_prompt'] = revise_image_prompt(
                                    shot.get('image_prompt', ''), shot['beat'], shot_hint,
                                    issues, check_cancel)
                            handoff('visual_reviewer', 'illustrator', 'revise_shot_image', index,
                                    shot=number, attempt=image_attempt,
                                    feedback=image_issue[:240])
                        if not passed:
                            record('shot_fallback', index, time.monotonic(),
                                   outcome='use_first_shot', shot=number,
                                   reason=f'补充插画未通过：{image_issue[:180]}')
                            handoff('quality_supervisor', 'editor', 'drop_optional_shot', index,
                                    shot=number, feedback=image_issue[:240])
                            continue
                    duration = max(4, min(15, math.ceil(audio_seconds * shot['weight'] / weights)))
                    video_name = (f'page_{index:02d}.mp4' if number == 1
                                  else f'shot_{index:02d}_{number:02d}.mp4')
                    video_issue = ''
                    video_review = {'passed': False, 'issues': []}
                    for video_attempt in range(1, 4):
                        started = time.monotonic()
                        try:
                            video, task_id = _save_video(
                                session, shot_image, shot['beat'], index, folder,
                                check_cancel, wait_cancel, previous_text,
                                source_page.get('illustration_hint', '') if source_page else '',
                                revision_hint=video_issue, duration=duration,
                                shot_prompt=(shot.get('video_prompt') or
                                             f'{shot["framing"]}景别；{shot["motion"]}'),
                                anchor_last_frame=video_attempt > 1,
                                output_name=video_name)
                        except (RuntimeError, requests.RequestException) as exc:
                            video_issue = str(exc)[:240]
                            record('video_generation', index, started, outcome='failed',
                                   shot=number, attempt=video_attempt,
                                   model=image2video_model,
                                   issue=video_issue)
                            break
                        if check_cancel:
                            check_cancel()
                        if not QUALITY_REVIEW_ENABLED:
                            video_review = {'passed': True, 'issues': [], 'status': 'skipped'}
                            record('video_review', index, started, outcome='skipped',
                                   shot=number, attempt=video_attempt)
                            break
                        video_review = review_generated_video(shot_image, video, duration)
                        if video_review['passed'] and task_id != 'local-motion':
                            objects = review_object_persistence(video, shot['beat'])
                            if not objects['passed']:
                                video_review = {'passed': False, 'issues': objects['issues']}
                        if video_review['passed'] and task_id != 'local-motion':
                            structure = review_stacked_structure(video, shot['beat'])
                            if not structure['passed']:
                                video_review = {'passed': False, 'issues': structure['issues']}
                        prior_shot = (page['shots'][-1] if page['shots'] else
                                      manifest['pages'][index - 2]['shots'][-1]
                                      if index > 1 and manifest['pages'][index - 2].get('shots') else None)
                        if video_review['passed'] and prior_shot and task_id != 'local-motion':
                            transition_review = review_scene_transition(
                                folder / prior_shot['video'], video,
                                str(prior_shot.get('beat', previous_text)), shot['beat'])
                            if not transition_review['passed']:
                                video_review = {'passed': False,
                                                'issues': transition_review['issues']}
                        record('video_review', index, started,
                               outcome='success' if video_review['passed'] else 'retry',
                               shot=number, attempt=video_attempt,
                               issues=video_review['issues'], model=image_model,
                               generator_model=image2video_model,
                               anchor_last_frame=video_attempt > 1)
                        if video_review['passed']:
                            break
                        video_issue = '；'.join(video_review['issues']) or '角色或画面连续性异常'
                        handoff('visual_reviewer', 'video_producer', 'revise_video', index,
                                shot=number, attempt=video_attempt,
                                feedback=video_issue[:240])
                        if task_id == 'local-motion':
                            break
                        if video_attempt < 3:
                            previous_motion = shot['motion']
                            shot['video_prompt'] = revise_motion_prompt(
                                shot.get('video_prompt') or shot['motion'],
                                chapter['text'], continuity_card or visual_hint,
                                video_review['issues'])
                            shot = revise_shot(shot, chapter['text'],
                                               video_review['issues'], check_cancel)
                            if shot['motion'] != previous_motion:
                                handoff('video_producer', 'director', 'revise_motion', index,
                                        shot=number, feedback=video_issue[:240],
                                        revised_motion=shot['motion'])
                    if not video_review['passed']:
                        if number == 1:
                            # A slow camera move preserves the approved illustration when
                            # repeated video generation changes its characters or art style.
                            started = time.monotonic()
                            video = _save_motion_video(shot_image, index, folder, video_name)
                            task_id = 'local-motion-quality-fallback'
                            video_review = review_generated_video(shot_image, video, 4)
                            record('video_quality_fallback', index, started,
                                   outcome='success' if video_review['passed'] else 'failed',
                                   shot=number, original_issue=video_issue[:240],
                                   issues=video_review['issues'])
                            if not video_review['passed']:
                                raise RuntimeError(f'第 {index} 页镜头 {number} 视频复核失败：{video_issue}')
                            handoff('quality_supervisor', 'video_producer',
                                    'preserve_approved_illustration', index,
                                    shot=number, feedback=video_issue[:240])
                        else:
                            record('shot_fallback', index, time.monotonic(),
                                   outcome='use_first_shot', shot=number,
                                   reason=f'补充视频未通过：{video_issue[:180]}')
                            handoff('quality_supervisor', 'editor', 'drop_optional_shot', index,
                                    shot=number, feedback=video_issue[:240])
                            continue
                    page['shots'].append({**shot, 'image': shot_image.name,
                                          'video': video.name, 'requested_duration': duration,
                                          'video_task_id': task_id,
                                          'image_review': {'passed': True},
                                          'video_review': {'passed': True,
                                                           'attempts': video_attempt}})
                    if number == 1:
                        page.update(video=video.name, video_task_id=task_id,
                                    video_review={'passed': True, 'attempts': video_attempt})
                    if task_id == 'local-motion':
                        notice = f'第 {index} 页镜头 {number} 视频接口受限，已用插画镜头补齐。'
                        manifest.setdefault('notices', []).append(notice)
                    record('page_video', index, started,
                           outcome='fallback' if task_id == 'local-motion' else 'success',
                           shot=number, model=image2video_model, task_id=task_id)
            if check_cancel:
                check_cancel()
            if progress:
                progress(len(manifest['pages']), len(manifest['pages']), '合成完整影片')
            started = time.monotonic()
            manifest['movie'] = assemble(folder, manifest, check_cancel=check_cancel)
            try:
                from movie_index import build_movie_index
                started_index = time.monotonic()
                indexed = build_movie_index(folder, manifest)
                record('movie_interaction_index', None, started_index, **indexed)
            except Exception as exc:
                record('movie_interaction_index', None, time.monotonic(),
                       outcome='fallback_on_tap', reason=str(exc)[:160])
            static_pages = build_static_pages(manifest)
            manifest['static_pages'] = static_pages
            for page in static_pages:
                if check_cancel:
                    check_cancel()
                started = time.monotonic()
                try:
                    image = (folder / page['image']).read_bytes()
                    count = precompute_generated(image, page['text'],
                                                 f'{slug}/{folder.name}', page['number'])
                    record('interaction_precompute', page['number'], started,
                           objects=count, model=image_model)
                except Exception as exc:
                    record('interaction_precompute', page['number'], started,
                           outcome='fallback_on_tap', reason=str(exc)[:160])
            write_cover(folder, manifest)
            record('movie_assembly', None, started)
            manifest["status"] = "complete"
            save()
            _write_viewer(folder, manifest)
            if check_cancel:
                check_cancel()
        except GenerationCancelled:
            _remove_run(folder)
            raise
        except Exception as exc:
            if check_cancel:
                try:
                    check_cancel()
                except GenerationCancelled:
                    _remove_run(folder)
                    raise
            manifest.update(status="failed", error=str(exc))
            save()
            raise RuntimeError(f"生成失败，进度保存在 {manifest_path}: {exc}") from exc
    if check_cancel:
        try:
            check_cancel()
        except GenerationCancelled:
            _remove_run(folder)
            raise
    return {"manifest": str(manifest_path), "viewer": str(folder / "index.html"),
            "pages": len(manifest["pages"]),
            "notices": manifest.get('notices', []),
            "status": manifest["status"]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("slug")
    parser.add_argument("--language", default="简体中文")
    args = parser.parse_args()
    print(json.dumps(generate(args.slug, args.language), ensure_ascii=False))
