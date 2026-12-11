"""Build and consult a content-derived video object index for fast taps."""

import hashlib
from io import BytesIO
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess

from PIL import Image, ImageChops, ImageStat

import library_db
from book_output import ffmpeg_executable
from book_vision import precompute_generated
from config import image_model


def frame_at(movie: Path, seconds: float) -> bytes:
    result = subprocess.run([ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
                             '-ss', str(seconds), '-i', str(movie), '-frames:v', '1',
                             '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
                            capture_output=True, timeout=20)
    if result.returncode or not result.stdout:
        raise RuntimeError('无法截取影片画面')
    return result.stdout


def visual_hash(image: bytes) -> int:
    with Image.open(BytesIO(image)) as source:
        small = source.convert('L').resize((16, 16))
        pixels = list(small.getdata())
    average = sum(pixels) / len(pixels)
    return int(''.join('1' if value >= average else '0' for value in pixels), 2)


def local_patch_difference(first: bytes, second: bytes, x: float, y: float) -> float:
    """Check whether an earlier actor still occupies the clicked area."""
    with Image.open(BytesIO(first)) as current, Image.open(BytesIO(second)) as prior:
        a = current.convert('RGB').resize((320, 240))
        b = prior.convert('RGB').resize((320, 240))
    radius = .08
    box = (round(max(0, x-radius)*320), round(max(0, y-radius)*240),
           round(min(1, x+radius)*320), round(min(1, y+radius)*240))
    return sum(ImageStat.Stat(ImageChops.difference(a.crop(box), b.crop(box))).mean) / 3


def sample_times(start: float, duration: float, spacing: float = 1.8) -> list[float]:
    """Keep a nearby indexed frame throughout each shot, including its edges."""
    count = max(1, math.ceil(duration / spacing))
    return [round(start + duration * (index + .5) / count, 3)
            for index in range(count)]


def build_movie_index(folder: Path, manifest: dict,
                      reuse_from: Path | None = None,
                      refresh: bool = False) -> dict:
    shots = (manifest.get('movie') or {}).get('shot_timings') or []
    pages = {int(item['number']): str(item.get('text', '')) for item in manifest.get('pages', [])}
    entries = []
    movie = folder / 'movie.mp4'
    prior_entries = []
    if reuse_from and (reuse_from / 'movie_index.json').is_file():
        prior = json.loads((reuse_from / 'movie_index.json').read_text(encoding='utf-8'))
        if prior.get('model') == image_model:
            prior_entries = prior.get('entries', [])
    reused = 0
    for shot in shots:
        start, duration = float(shot['start']), float(shot['duration'])
        for seconds in sample_times(start, duration):
            image = frame_at(movie, seconds)
            fingerprint = visual_hash(image)
            index = 100000 + len(entries)
            digest = hashlib.sha256(image).hexdigest()
            match = min(
                (item for item in prior_entries
                 if item['page'] == int(shot['page']) and item['shot'] == int(shot['shot'])
                 and abs(float(item['time']) - seconds) < .8),
                key=lambda item: (int(item['visual_hash']) ^ fingerprint).bit_count(),
                default=None)
            if not refresh and match and (int(match['visual_hash']) ^ fingerprint).bit_count() <= 6:
                old_objects = library_db.get_page_objects(
                    f"{reuse_from.parent.name}/{reuse_from.name}",
                    int(match['index']), match['image_hash'], image_model)
                if old_objects is not None:
                    library_db.put_page_objects(
                        f"{folder.parent.name}/{folder.name}", index, digest,
                        image_model, old_objects)
                    entries.append({'page': int(shot['page']), 'shot': int(shot['shot']),
                                    'time': round(seconds, 3), 'index': index,
                                    'image_hash': digest, 'visual_hash': fingerprint,
                                    'objects': len(old_objects)})
                    reused += 1
                    continue
            try:
                count = precompute_generated(image, pages.get(int(shot['page']), ''),
                                             f"{folder.parent.name}/{folder.name}", index,
                                             refresh=refresh)
            except (RuntimeError, ValueError, KeyError, json.JSONDecodeError):
                continue
            entries.append({'page': int(shot['page']), 'shot': int(shot['shot']),
                            'time': round(seconds, 3), 'index': index,
                            'image_hash': digest,
                            'visual_hash': fingerprint, 'objects': count})
    digest = hashlib.sha256()
    with movie.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    data = {'version': 1, 'model': image_model,
            'movie_hash': digest.hexdigest(), 'entries': entries}
    (folder / 'movie_index.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    reinforce_movie_index(folder, manifest)
    completed = json.loads((folder / 'movie_index.json').read_text(encoding='utf-8'))['entries']
    return {'frames': len(completed), 'objects': sum(item['objects'] for item in completed),
            'reused_frames': reused}


def densify_movie_index(folder: Path, manifest: dict) -> dict:
    """Add missing short-interval samples to a completed film without rebuilding it."""
    path = folder / 'movie_index.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('model') != image_model:
        raise ValueError('索引模型与当前配置不一致')
    movie = folder / 'movie.mp4'
    digest = hashlib.sha256()
    with movie.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != data.get('movie_hash'):
        raise ValueError('索引与当前影片不一致')
    pages = {int(item['number']): str(item.get('text', '')) for item in manifest.get('pages', [])}
    entries = data['entries']
    tasks = []
    next_index = max((int(item['index']) for item in entries), default=99999) + 1
    for shot in (manifest.get('movie') or {}).get('shot_timings') or []:
        page, shot_number = int(shot['page']), int(shot['shot'])
        for seconds in sample_times(float(shot['start']), float(shot['duration'])):
            if any(item['page'] == page and item['shot'] == shot_number
                   and abs(float(item['time']) - seconds) <= .7 for item in entries):
                continue
            tasks.append((page, shot_number, seconds, next_index))
            next_index += 1

    book_id = f'{folder.parent.name}/{folder.name}'
    def prepare(task):
        page, shot_number, seconds, index = task
        image = frame_at(movie, seconds)
        fingerprint = visual_hash(image)
        image_hash = hashlib.sha256(image).hexdigest()
        identical = next((item for item in entries if item['page'] == page
                          and item['shot'] == shot_number
                          and item['image_hash'] == image_hash), None)
        objects = (library_db.get_page_objects(book_id, identical['index'],
                                               image_hash, image_model)
                   if identical else None)
        if objects is not None:
            library_db.put_page_objects(book_id, index, image_hash, image_model, objects)
            count = len(objects)
        else:
            count = precompute_generated(image, pages.get(page, ''), book_id, index)
        return {'page': page, 'shot': shot_number, 'time': seconds,
                'index': index, 'image_hash': image_hash,
                'visual_hash': fingerprint, 'objects': count}

    added = 0
    failed = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(prepare, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                entry = future.result()
            except Exception as exc:
                failed.append((futures[future], str(exc)))
                continue
            page, shot_number, seconds = entry['page'], entry['shot'], entry['time']
            entries.append({'page': page, 'shot': shot_number, 'time': seconds,
                            'index': entry['index'], 'image_hash': entry['image_hash'],
                            'visual_hash': entry['visual_hash'], 'objects': entry['objects']})
            path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            added += 1
            print({'page': page, 'shot': shot_number, 'time': seconds,
                   'objects': entry['objects']}, flush=True)
    if failed:
        raise RuntimeError(f'影片索引有 {len(failed)} 帧未完成：{failed[:3]}')
    return {'added_frames': added, 'total_frames': len(entries),
            'total_objects': sum(int(item['objects']) for item in entries)}


def reinforce_movie_index(folder: Path, manifest: dict) -> dict:
    """Pre-identify sparse regions found by a fixed grid across every shot."""
    path = folder / 'movie_index.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('model') != image_model:
        raise ValueError('索引模型与当前配置不一致')
    pages = {int(item['number']): str(item.get('text', '')) for item in manifest.get('pages', [])}
    points = ((.1, .15), (.9, .15), (.1, .85), (.9, .85), (.5, .5))
    book_id = f'{folder.parent.name}/{folder.name}'
    added = 0
    for shot in (manifest.get('movie') or {}).get('shot_timings') or []:
        start, duration = float(shot['start']), float(shot['duration'])
        times = sorted(set(round(start + offset, 3) for offset in
                           (.35, duration / 2, max(.35, duration - .35))))
        for seconds in times:
            image = frame_at(folder / 'movie.mp4', seconds)
            missing = [(x, y) for x, y in points
                       if lookup_movie_tap(folder, manifest, image, seconds, x, y) is None]
            if not missing:
                continue
            page, shot_number = int(shot['page']), int(shot['shot'])
            index = max((int(item['index']) for item in data['entries']), default=99999) + 1
            count = precompute_generated(image, pages.get(page, ''), book_id, index,
                                         focus_points=missing)
            data['entries'].append({'page': page, 'shot': shot_number, 'time': seconds,
                                    'index': index, 'image_hash': hashlib.sha256(image).hexdigest(),
                                    'visual_hash': visual_hash(image), 'objects': count})
            path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            added += 1
            print({'page': page, 'shot': shot_number, 'time': seconds,
                   'missing_points': len(missing), 'objects': count}, flush=True)
    return {'reinforced_frames': added, 'total_frames': len(data['entries'])}


def lookup_movie_tap(folder: Path, manifest: dict, image: bytes, seconds: float,
                     x: float, y: float) -> str | None:
    path = folder / 'movie_index.json'
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('model') != image_model:
        return None
    shots = (manifest.get('movie') or {}).get('shot_timings') or []
    current_shot = next((shot for shot in shots if float(shot['start']) <= seconds
                         < float(shot['start']) + float(shot['duration'])), None)
    if not current_shot:
        return None
    fingerprint = visual_hash(image)
    candidates = [entry for entry in data.get('entries', [])
                  if entry['page'] == int(current_shot['page'])
                  and entry['shot'] == int(current_shot['shot'])
                  and abs(float(entry['time']) - seconds) <= 5.0]
    eligible = [entry for entry in candidates
                if (int(entry['visual_hash']) ^ fingerprint).bit_count() <=
                (36 if abs(float(entry['time']) - seconds) <= 1.25 else 10)]
    eligible.sort(key=lambda entry: (abs(float(entry['time']) - seconds),
                                     (int(entry['visual_hash']) ^ fingerprint).bit_count()))
    def priority(part):
        name = str(part.get('name', ''))
        area = (part['box'][2] - part['box'][0]) * (part['box'][3] - part['box'][1])
        rank = (1 if '窗户' in name or '窗帘' in name else 2) if surface(part) else 0
        return (rank, area)

    def actor(part):
        name = str(part.get('name', '')).casefold()
        return any(word in name for word in
                   ('女孩', '女生', '男孩', '男生', '孩子', '小孩', '人物', '小狗', '小猫',
                    '狗', '猫', '兔', '熊', '狐狸', 'girl', 'boy', 'child',
                    'dog', 'cat', 'rabbit', 'bear'))

    def surface(part):
        name = str(part.get('name', ''))
        return any(word in name for word in
                   ('墙', '地板', '地面', '天空', '草地', '窗外', '背景',
                    '沙发', '地毯', '窗户', '窗帘', '房间'))

    for chosen in eligible:
        objects = library_db.get_page_objects(f"{folder.parent.name}/{folder.name}",
                                              chosen['index'], chosen['image_hash'], image_model) or []
        matches = [item for item in objects if item['box'][0] <= x <= item['box'][2]
                   and item['box'][1] <= y <= item['box'][3]]
        if matches:
            selected = min(matches, key=priority)
            if surface(selected) and not actor(selected):
                for nearby in eligible:
                    if nearby is chosen or abs(float(nearby['time']) - seconds) > 1.25:
                        continue
                    if (int(nearby['visual_hash']) ^ fingerprint).bit_count() > 28:
                        continue
                    other_objects = library_db.get_page_objects(
                        f"{folder.parent.name}/{folder.name}", nearby['index'],
                        nearby['image_hash'], image_model) or []
                    actors = [part for part in other_objects if actor(part)
                              and part['box'][0] <= x <= part['box'][2]
                              and part['box'][1] <= y <= part['box'][3]]
                    if actors and local_patch_difference(
                            image, frame_at(folder / 'movie.mp4', float(nearby['time'])), x, y) <= 18:
                        return min(actors, key=priority)['description']
            return selected['description']
    return None
