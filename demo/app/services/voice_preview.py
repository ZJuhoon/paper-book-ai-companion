"""Curated Doubao 2.0 voices with one cached preview per voice."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import threading
from uuid import uuid4

import requests

from config import TARGET_DIR, doubao_voice_api_key


VOICES = {
    "zh_female_vv_uranus_bigtts": "Vivi · 明亮自然",
    "zh_female_shaoergushi_uranus_bigtts": "少儿故事 · 亲切活泼",
    "zh_female_wenroumama_uranus_bigtts": "温柔妈妈 · 柔和",
    "zh_male_kailangdidi_uranus_bigtts": "开朗弟弟 · 活泼男声",
    "en_female_jenny_uranus_bigtts": "Jenny · English",
    "en_male_alex_uranus_bigtts": "Alex · English",
}
ROOT = Path(TARGET_DIR) / "output_dir" / "voice_previews"
_lock = threading.Lock()


def preview(speaker: str) -> Path:
    if speaker not in VOICES:
        raise ValueError("不支持此音色")
    target = ROOT / f"{speaker}.mp3"
    with _lock:
        if target.is_file() and target.stat().st_size > 1000:
            return target
        if doubao_voice_api_key in {"", "xxxx"}:
            raise RuntimeError("尚未配置豆包语音 API Key")
        ROOT.mkdir(parents=True, exist_ok=True)
        response = requests.post(
            "https://openspeech.bytedance.com/api/v3/tts/unidirectional",
            headers={"X-Api-Key": doubao_voice_api_key,
                     "X-Api-Resource-Id": "seed-tts-2.0",
                     "X-Api-Request-Id": str(uuid4())},
            json={"req_params": {
                "text": "Hello! Let's open a picture book and enjoy a story together."
                if speaker.startswith("en_") else "你好！我们一起打开绘本，听听今天的故事吧。",
                "speaker": speaker,
                "audio_params": {"format": "mp3", "sample_rate": 24000},
            }}, timeout=60, stream=True,
        )
        response.raise_for_status()
        data = bytearray()
        for line in response.iter_lines():
            if not line:
                continue
            try:
                event = json.loads(line.decode("utf-8").removeprefix("data:").strip())
            except ValueError:
                continue
            if event.get("code") not in (None, 0, 20000000):
                raise RuntimeError(f"试听生成失败：{event.get('message') or event.get('code')}")
            if event.get("data"):
                data.extend(base64.b64decode(event["data"]))
        if not data:
            raise RuntimeError("试听音频为空")
        target.write_bytes(data)
        return target
