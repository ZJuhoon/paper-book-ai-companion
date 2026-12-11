"""Launch the modular Paper Book Companion demo."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / 'app'
os.environ['TARGET_DIR'] = str(ROOT)
os.environ.pop('BOOK_SETTINGS_DIR', None)
for folder in ('services', 'agents', 'pipeline', 'interaction'):
    sys.path.insert(0, str(APP / folder))
sys.path.insert(0, str(APP))

from story_tts_server import app  # noqa: E402

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False, threaded=True)
