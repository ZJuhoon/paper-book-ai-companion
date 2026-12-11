import os
from pathlib import Path

# 输出数据根目录（可通过环境变量 TARGET_DIR 覆盖；默认为项目根目录，
# 书架数据为根目录下 bookshelf.json，生成结果写入 output_dir/ 等子目录）
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_DIR = os.environ.get("TARGET_DIR", _BASE_DIR)


def _local_settings():
    """Read ignored local secrets without requiring python-dotenv."""
    settings_dir = os.environ.get("BOOK_SETTINGS_DIR")
    path = Path(settings_dir) / ".env.local" if settings_dir else Path(_BASE_DIR) / ".env.local"
    if not path.is_file():
        path = Path(TARGET_DIR) / ".env.local"
    if not path.is_file():
        return {}
    settings = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            settings[key.strip()] = value.strip().strip('"').strip("'")
    return settings


_LOCAL = _local_settings()


def _env(key, default="xxxx"):
    """从环境变量读取配置，未设置时使用占位符。"""
    return os.environ.get(key, _LOCAL.get(key, default))


# DeepSeek 官方 Chat Completions 接口，用于故事、翻译和文字问答。
deepseek_chat_url = _env("DEEPSEEK_CHAT_URL", "https://api.deepseek.com/chat/completions")
deepseek_api_key = _env("DEEPSEEK_API_KEY")
deepseek_vision_model = _env("DEEPSEEK_VISION_MODEL", "deepseek-flash")
ark_api_key = _env("ARK_API_KEY")


# ---------------- 服务端点配置（请通过环境变量或修改此处默认值填入） ----------------

# 声音注册（enroll）服务地址
ENROLL_SERVER_URL = _env("ENROLL_SERVER_URL")

# 语音克隆 TTS 流式接口
voice_clone_tts_api_url = _env("VOICE_CLONE_TTS_API_URL")

# NLU 问答模型（OpenAI 兼容接口）
nlu_url = _env("NLU_URL", deepseek_chat_url)
nlu_api_key = _env("NLU_API_KEY", deepseek_api_key)
nlu_model = _env("NLU_MODEL", "deepseek-chat")

# 图像理解（VL）模型，复用方舟 API Key；仍需在方舟开通对应模型服务。
image_analysis_url = _env("IMAGE_ANALYSIS_URL", "https://ark.cn-beijing.volces.com/api/v3/chat/completions")
image_api_key = _env("IMAGE_API_KEY", ark_api_key)
image_model = _env("IMAGE_MODEL", "doubao-seed-2-0-mini-260428")

# 图生视频
image2video_api_key = _env("IMAGE2VIDEO_API_KEY", ark_api_key)
image2video_model = _env("IMAGE2VIDEO_MODEL", "doubao-seedance-2-0-mini-260615")
image2video_url = _env("IMAGE2VIDEO_URL", "https://ark.cn-beijing.volces.com/api/v3")

# 音效生成
text2audio_url = _env("TEXT2AUDIO_URL")
text2audio_api_key = _env("TEXT2AUDIO_API_KEY")
text2audio_model = _env("TEXT2AUDIO_MODEL", "audio1.0")

# 背景音乐生成
text2music_url = _env("TEXT2MUSIC_URL")
text2music_api_key = _env("TEXT2MUSIC_API_KEY")
text2music_model = _env("TEXT2MUSIC_MODEL", "imagination-bgm")

# 图像生成
text2image_url = _env("TEXT2IMAGE_URL", "https://ark.cn-beijing.volces.com/api/v3/images/generations")
text2image_api_key = _env("TEXT2IMAGE_API_KEY", ark_api_key)
text2image_model = _env("TEXT2IMAGE_MODEL", "doubao-seedream-5-0-flash-260915")

# 故事写作（OpenAI 兼容接口）
simple_story_writer_url = _env("SIMPLE_STORY_WRITER_URL", deepseek_chat_url)
simple_story_writer_api_key = _env("SIMPLE_STORY_WRITER_API_KEY", deepseek_api_key)
simple_story_writer_model = _env("SIMPLE_STORY_WRITER_MODEL", "deepseek-chat")

# ASR WebSocket 服务地址
ASR_WS_SERVER_URL = _env("ASR_WS_SERVER_URL")

# TTS API 地址
tts_api_url = _env("TTS_API_URL")

# 豆包语音新版控制台 Key；接入官方 ASR/TTS 协议时使用。
doubao_voice_api_key = _env("DOUBAO_VOICE_API_KEY")
