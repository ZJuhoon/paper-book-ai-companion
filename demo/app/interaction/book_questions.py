"""Evidence-backed questions about source books and generated movies."""

import base64
import json
from io import BytesIO
from pathlib import Path
import re
import subprocess
import hashlib

from PIL import Image, ImageDraw
import requests
import library_db

from book_import import book_pages
from book_output import ffmpeg_executable
from config import (
    simple_story_writer_api_key, simple_story_writer_model, simple_story_writer_url,
    image_analysis_url, image_api_key, image_model,
)


# Source page evidence

def _terms(text: str) -> set[str]:
    english = re.findall(r"[a-z0-9]+", text.casefold())
    chinese = re.findall(r"[\u4e00-\u9fff]+", text)
    grams = [part[i:i + 2] for part in chinese for i in range(max(0, len(part) - 1))]
    return set(english + grams)


def find_evidence(slug: str, question: str, limit: int = 3) -> dict:
    if not question.strip() or len(question) > 500:
        raise ValueError("请输入 1～500 字的问题")
    query = _terms(question)
    scored = []
    for page in book_pages(slug):
        text = page.get("original", "")
        terms = _terms(text)
        score = len(query & terms) / max(len(query), 1)
        if score > 0:
            scored.append({"page": page["index"] + 1, "score": round(score, 3),
                           "evidence": text[:600], "image_url": page.get("image_url")})
    scored.sort(key=lambda item: (-item["score"], item["page"]))
    return {"question": question, "matches": scored[:limit], "answer": None,
            "note": "仅返回原书相关页证据；回答生成需接入语言模型并核验依据。"}


# Movie timeline questions

def locate_scene(manifest: dict, description: str) -> dict:
    """Choose a movie page from its generated content, never from test scripts."""
    description = description.strip()
    if not 1 <= len(description) <= 300:
        raise ValueError('请描述要找的画面（最多 300 字）')
    timings = {int(item['page']): item for item in (manifest.get('movie') or {}).get('page_timings', [])}
    pages = [{'page': int(page['number']), 'text': str(page.get('text', '')),
              'visual_actions': '；'.join(str(shot.get('beat', ''))[:260]
                                        for shot in page.get('shots', [])[:3])[:620],
              'start': float(timings[int(page['number'])]['start'])}
             for page in manifest.get('pages', []) if int(page['number']) in timings]
    if not pages:
        raise ValueError('这部影片缺少可检索的时间信息')
    if simple_story_writer_api_key in {'', 'xxxx'}:
        raise RuntimeError('尚未配置画面定位模型 API')
    response = requests.post(simple_story_writer_url,
        headers={'Authorization': f'Bearer {simple_story_writer_api_key}'},
        json={'model': simple_story_writer_model, 'temperature': 0,
              'response_format': {'type': 'json_object'},
              'messages': [{'role': 'system', 'content':
                  '根据影片各页的生成旁白及实际生成镜头动作，选出最符合用户描述的页码。'
                  '用户找的是画面：若某页镜头明确出现目标动作，而下一页只在对话里提到它，选实际出现动作的页。'
                  '有画面与旁白冲突时以镜头动作优先；均无依据则返回 null。仅返回 JSON：'
                  '{"page":页码或null,"reason":"简短理由"}。没有足够依据就返回 null，不能猜测画面细节。'},
                  {'role': 'user', 'content': json.dumps({'description': description, 'pages': pages}, ensure_ascii=False)}]},
        timeout=60)
    response.raise_for_status()
    raw = response.json()['choices'][0]['message']['content'].strip()
    result = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I))
    selected = result.get('page')
    if selected is None:
        return {'match': None, 'message': '现有影片旁白无法确定这个画面，请换一种描述。'}
    if type(selected) is not int or selected not in {item['page'] for item in pages}:
        raise ValueError('画面定位返回的页码无效')
    match = next(item for item in pages if item['page'] == selected)
    return {'match': match, 'message': str(result.get('reason', ''))[:160]}


def search_book_text(manifest: dict, phrase: str) -> dict:
    phrase = phrase.strip().strip('“”"\'')
    if not 1 <= len(phrase) <= 100:
        raise ValueError('请输入 1～100 字的查找内容')
    timings = {int(item['page']): item for item in (manifest.get('movie') or {}).get('page_timings', [])}
    matches = []
    for page in manifest.get('pages', []):
        text = str(page.get('text', ''))
        start = text.casefold().find(phrase.casefold())
        if start >= 0:
            number = int(page['number'])
            matches.append({'source': '影片字幕', 'page': number,
                            'time': float(timings[number]['start']) if number in timings else None,
                            'text': text, 'start': start, 'end': start + len(phrase)})
    return {'query': phrase, 'matches': matches}

def answer_question(manifest: dict, question: str, current_time: float | None = None) -> dict:
    question = question.strip()
    if not question or len(question) > 300:
        raise ValueError('请输入 1～300 字的问题')
    pages = manifest.get('pages') or []
    timings = {int(item['page']): item for item in
               (manifest.get('movie') or {}).get('page_timings', [])}
    if not pages or not timings:
        raise ValueError('这部影片缺少可检索的时间信息')
    evidence = [
        {'page': int(page['number']), 'start': timings[int(page['number'])]['start'],
         'narration': str(page['text'])}
        for page in pages if int(page['number']) in timings
    ]
    if not evidence:
        raise ValueError('这部影片暂无可检索内容')
    if simple_story_writer_api_key in {'', 'xxxx'}:
        raise RuntimeError('尚未配置问答模型 API')
    current_page = None
    if current_time is not None:
        ordered = sorted(evidence, key=lambda item: item['start'])
        for index, item in enumerate(ordered):
            end = ordered[index + 1]['start'] if index + 1 < len(ordered) else float('inf')
            if item['start'] <= current_time < end:
                current_page = item['page']
                break
    answer_language = ('English' if re.search(r'[A-Za-z]', question)
                       and not re.search(r'[\u4e00-\u9fff]', question) else '中文')
    system = (
        ("Answer in English only. Transliterate all Chinese names into pinyin; do not use Chinese characters in the answer. "
         if answer_language == 'English' else '只用中文回答。') +
        '你是儿童绘本影片的问答助手。只能依据提供的逐页旁白和从原书画面整理的视觉设定回答，不能编造画面、人物或情节。'
        '先找出与问题直接相关的页，再用简短、儿童能理解的话回答。'
        '回答语言跟随用户提问：英文问题用简短英文回答，中文问题用中文回答。'
        '用户问“他说了什么”“她为什么生气”等省略场景的问题时，优先依据当前播放页；'
        '只有问题明确指向别的事件或时间，才跳到其它页。当前播放页是位置证据，不是答案。'
        '如果旁白和视觉设定都不足以回答，answer 必须明确说“现有绘本信息没有说明”，pages 返回空数组。'
        '只返回 JSON：{"answer":"...","pages":[页码]}。最多返回 3 页。'
    )
    payload = {'model': simple_story_writer_model, 'temperature': 0,
               'response_format': {'type': 'json_object'},
               'messages': [{'role': 'system', 'content': system},
                            {'role': 'user', 'content': json.dumps({
                                'question': question, 'current_time': current_time,
                                'current_page': current_page,
                                'answer_language': answer_language,
                                'movie_pages': evidence,
                                'source_visual_brief': str(manifest.get('visual_brief') or '')[:1200]}, ensure_ascii=False)}]}
    response = requests.post(
        simple_story_writer_url,
        headers={'Authorization': f'Bearer {simple_story_writer_api_key}'},
        json=payload, timeout=60)
    response.raise_for_status()
    raw = response.json()['choices'][0]['message']['content'].strip()
    result = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I))
    if not isinstance(result, dict) or not isinstance(result.get('answer'), str):
        raise ValueError('问答模型返回格式无效')
    valid = {item['page']: item for item in evidence}
    chosen = result.get('pages') or []
    if not isinstance(chosen, list):
        raise ValueError('问答模型返回页码无效')
    matches = []
    for number in chosen[:3]:
        if type(number) is not int or number not in valid:
            raise ValueError('问答模型返回页码无效')
        if number not in [item['page'] for item in matches]:
            matches.append(valid[number])
    return {'answer': result['answer'].strip(), 'matches': matches}


# Current frame questions

def uses_current_frame(question: str) -> bool:
    """Route visible details to a video frame without an extra model call."""
    if re.search(r'什么时候|第几页|后来|之前|之后|为什么|怎么找到|故事|旁白|结局', question):
        return False
    return bool(re.search(
        r'当前画面|现在画面|眼前|这幅画|这张画|画面里|画面中|镜头里|镜头中|'
        r'什么颜色|哪种颜色|几只|几个人|穿着|戴着|拿着|手里|头上|左边|右边|'
        r'背景里|看到了什么|看见了什么|长什么样|是什么动物|是哪种动物|什么品种', question))


def answer_frame(folder: Path, manifest: dict, question: str, current_time: float) -> dict:
    question = question.strip()
    if not 1 <= len(question) <= 300:
        raise ValueError('请输入 1～300 字的问题')
    if not 0 <= current_time <= 86400:
        raise ValueError('播放时间无效')
    if image_api_key in {'', 'xxxx'}:
        raise RuntimeError('尚未配置画面理解模型')
    timings = (manifest.get('movie') or {}).get('page_timings') or []
    if not timings:
        raise ValueError('影片缺少页码时间轴')
    selected = None
    for index, item in enumerate(timings):
        start = float(item['start'])
        end = float(timings[index + 1]['start']) if index + 1 < len(timings) else float('inf')
        if start <= current_time < end:
            selected = item
            break
    if selected is None:
        raise ValueError('播放时间不在影片范围内')
    movie = folder / 'movie.mp4'
    frame = subprocess.run([ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
                            '-ss', str(current_time), '-i', str(movie), '-frames:v', '1',
                            '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
                           capture_output=True, timeout=20)
    if frame.returncode or not frame.stdout:
        raise RuntimeError('当前时间点无法提取画面')
    image_url = 'data:image/jpeg;base64,' + base64.b64encode(frame.stdout).decode('ascii')
    page = next((item for item in manifest.get('pages', [])
                 if int(item.get('number', -1)) == int(selected['page'])), None)
    page_context = str(page.get('text', ''))[:400] if page else ''
    prompt = ('你是儿童绘本影片的画面问答助手。根据这张当前影片画面回答；本页故事文字只用于对应人物和物体名称。'
              '不能用故事文字补充画面中看不见的外观细节。看不清或画面无法证明时明确说“当前画面看不清”。'
              '回答简短、适合儿童，不要宣称检查了整部影片。本页故事：' + page_context + '。问题：' + question)
    response = requests.post(image_analysis_url,
                             headers={'Authorization': f'Bearer {image_api_key}'},
                             json={'model': image_model, 'max_tokens': 180,
                                   'messages': [{'role': 'user', 'content': [
                                       {'type': 'text', 'text': prompt},
                                       {'type': 'image_url', 'image_url': {'url': image_url}}]}]}, timeout=60)
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    answer = content.strip() if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict)).strip()
    if not answer:
        raise RuntimeError('画面理解模型未返回答案')
    return {'answer': answer, 'scope': 'current_frame',
            'matches': [{'page': int(selected['page']), 'start': float(selected['start']),
                         'narration': f'当前画面证据 · {current_time:.1f} 秒',
                         'time': current_time, 'evidence_type': 'video_frame'}]}


def recognize_movie_tap(folder: Path, manifest: dict, current_time: float, x: float, y: float) -> dict:
    if not 0 <= current_time <= 86400 or not 0 <= x <= 1 or not 0 <= y <= 1:
        raise ValueError('播放时间或点击位置无效')
    if image_api_key in {'', 'xxxx'}:
        raise RuntimeError('尚未配置画面理解模型')
    timings = (manifest.get('movie') or {}).get('page_timings') or []
    selected = None
    for index, item in enumerate(timings):
        end = float(timings[index + 1]['start']) if index + 1 < len(timings) else float('inf')
        if float(item['start']) <= current_time < end:
            selected = item
            break
    frame = subprocess.run([ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
                            '-ss', str(current_time), '-i', str(folder / 'movie.mp4'),
                            '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
                           capture_output=True, timeout=20)
    if frame.returncode or not frame.stdout:
        raise RuntimeError('当前时间点无法提取画面')
    from movie_index import lookup_movie_tap
    try:
        cached = lookup_movie_tap(folder, manifest, frame.stdout, current_time, x, y)
    except (OSError, ValueError, KeyError, TypeError):
        cached = None
    if cached:
        return {'answer': cached, 'page': int(selected['page']) if selected else None,
                'time': current_time, 'position': {'x': x, 'y': y}, 'cached': True}
    book_id = f'{folder.parent.name}/{folder.name}'
    frame_hash = hashlib.sha256(frame.stdout).hexdigest()
    cache_page = -1 - round(current_time * 10)
    cell_x, cell_y = round(x * 40), round(y * 40)
    prior = library_db.get_recognition(book_id, cache_page, frame_hash, cell_x, cell_y)
    if prior:
        return {**prior, 'cached': True}
    with Image.open(BytesIO(frame.stdout)) as source:
        marked = source.convert('RGB')
        width, height = marked.size
        center_x, center_y = round(x * width), round(y * height)
        radius = max(10, round(min(width, height) * .025))
        draw = ImageDraw.Draw(marked)
        draw.ellipse((center_x - radius, center_y - radius,
                      center_x + radius, center_y + radius), outline='#ff3030', width=4)
        output = BytesIO()
        marked.save(output, format='JPEG', quality=86)
    image_url = 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')
    page = next((item for item in manifest.get('pages', [])
                 if selected and int(item.get('number', -1)) == int(selected['page'])), None)
    shots = (manifest.get('movie') or {}).get('shot_timings') or []
    shot = next((item for index, item in enumerate(shots)
                 if float(item['start']) <= current_time <
                 (float(shots[index + 1]['start']) if index + 1 < len(shots) else float('inf'))), None)
    context = {'本段旁白': str(page.get('text', ''))[:500] if page else '',
               '当前镜头目标': str(shot.get('beat', ''))[:160] if shot else ''}
    prompt = (
        '任务：识别红圈中心处实际可见的角色、物体或背景区域（如墙壁、地板），给儿童一句简短介绍。\n'
        '先独立观察图片中的红圈中心，再使用下方故事信息消除名称歧义。故事是线索，不是画面证据；'
        '若故事提到某物但红圈中心看不到，不得说它被点中。不要把相邻物体当成目标。\n'
        '故事上下文（来自本书生成内容，不是用户点击的答案）：'
        + json.dumps(context, ensure_ascii=False) + '\n'
        '只回答当前红圈中心的目标及画面能支持的简短信息。若中心在空白处、目标不清晰或上下文与画面矛盾，回答“这里看不清，请再点一次”。'
    )
    response = requests.post(image_analysis_url,
        headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 180,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': {'url': image_url}}]}]},
        timeout=60)
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    answer = content.strip() if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict)).strip()
    if not answer:
        raise RuntimeError('画面理解模型未返回结果')
    result = {'answer': answer, 'page': int(selected['page']) if selected else None,
              'time': current_time, 'position': {'x': x, 'y': y}, 'cached': False}
    library_db.put_recognition(book_id, cache_page, frame_hash, cell_x, cell_y, result)
    return result
