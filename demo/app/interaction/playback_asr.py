"""Short bilingual playback commands through the configured Seed ASR service."""

import asyncio
import gzip
import json
import struct
import uuid
import wave
from io import BytesIO

import websockets

from config import doubao_voice_api_key


def _packet(kind, payload, *, last=False, serialized=False):
    compressed = gzip.compress(payload)
    header = bytes((0x11, (kind << 4) | (2 if last else 0), (0x10 if serialized else 0) | 1, 0))
    return header + struct.pack('>I', len(compressed)) + compressed


def _read_packet(data):
    if not isinstance(data, bytes) or len(data) < 8:
        raise ValueError('Invalid ASR response')
    header_size = (data[0] & 15) * 4
    kind = data[1] >> 4
    offset = header_size + (4 if data[1] & 1 else 0)
    size = struct.unpack('>I', data[offset:offset + 4])[0]
    payload = data[offset + 4:offset + 4 + size]
    if data[2] & 15 == 1:
        payload = gzip.decompress(payload)
    value = json.loads(payload)
    if kind == 15 or value.get('code', 0) not in (0, 20000000):
        raise ValueError(value.get('message') or 'ASR service error')
    return value


async def _recognize(audio):
    if not doubao_voice_api_key:
        raise ValueError('Voice recognition is not configured')
    with wave.open(BytesIO(audio), 'rb') as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
            raise ValueError('Audio must be 16 kHz mono PCM WAV')
        if wav.getnframes() > 16000 * 10:
            raise ValueError('Audio is too long')
        samples = wav.readframes(wav.getnframes())
    headers = {
        'X-Api-Key': doubao_voice_api_key,
        'X-Api-Resource-Id': 'volc.seedasr.sauc.duration',
        'X-Api-Request-Id': str(uuid.uuid4()),
        'X-Api-Sequence': '-1',
    }
    payload = {
        'user': {'uid': 'book-playback'},
        'audio': {'format': 'pcm', 'codec': 'raw', 'rate': 16000, 'bits': 16, 'channel': 1},
        'request': {'model_name': 'bigmodel', 'enable_lid': True, 'show_utterances': True},
    }
    async with websockets.connect('wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_nostream', additional_headers=headers, open_timeout=10) as socket:
        await socket.send(_packet(1, json.dumps(payload).encode(), serialized=True))
        for start in range(0, len(samples), 6400):
            end = start + 6400
            await socket.send(_packet(2, samples[start:end], last=end >= len(samples)))
        for _ in range(20):
            result = _read_packet(await asyncio.wait_for(socket.recv(), timeout=15))
            text = result.get('result', {}).get('text', '').strip()
            if text:
                return text
    raise ValueError('No speech recognized')


def recognize(audio):
    return asyncio.run(_recognize(audio))
