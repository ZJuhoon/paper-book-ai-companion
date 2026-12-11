"""Cached Doubao speech for picture book tap explanations."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import threading
from uuid import uuid4

import requests

from config import TARGET_DIR, doubao_voice_api_key
from voice_preview import VOICES


ROOT = Path(TARGET_DIR) / 'output_dir' / 'vision_speech'
_lock = threading.Lock()


def synthesize(text: str, speaker: str) -> tuple[str, Path]:
    text = text.strip()
    if not text or len(text) > 300:
        raise ValueError('讲解内容为空或过长')
    if speaker not in VOICES:
        raise ValueError('不支持此音色')
    if doubao_voice_api_key in {'', 'xxxx'}:
        raise RuntimeError('尚未配置豆包语音 API Key')
    digest = hashlib.sha256(f'{speaker}\n{text}'.encode('utf-8')).hexdigest()
    path = ROOT / f'{digest}.mp3'
    with _lock:
        if path.is_file() and path.stat().st_size > 1000:
            return digest, path
        ROOT.mkdir(parents=True, exist_ok=True)
        response = requests.post(
            'https://openspeech.bytedance.com/api/v3/tts/unidirectional',
            headers={'X-Api-Key': doubao_voice_api_key,
                     'X-Api-Resource-Id': 'seed-tts-2.0',
                     'X-Api-Request-Id': str(uuid4())},
            json={'req_params': {
                'text': text, 'speaker': speaker,
                'audio_params': {'format': 'mp3', 'sample_rate': 24000},
            }}, timeout=60, stream=True,
        )
        response.raise_for_status()
        data = bytearray()
        for line in response.iter_lines():
            if not line:
                continue
            try:
                event = json.loads(line.decode('utf-8').removeprefix('data:').strip())
            except ValueError:
                continue
            if event.get('code') not in (None, 0, 20000000):
                raise RuntimeError(f"语音生成失败：{event.get('message') or event.get('code')}")
            if event.get('data'):
                data.extend(base64.b64decode(event['data']))
        if len(data) < 1000:
            raise RuntimeError('语音接口未返回有效音频')
        path.write_bytes(data)
        return digest, path


def audio_path(digest: str) -> Path:
    if len(digest) != 64 or any(ch not in '0123456789abcdef' for ch in digest):
        raise FileNotFoundError(digest)
    path = ROOT / f'{digest}.mp3'
    if not path.is_file():
        raise FileNotFoundError(digest)
    return path
