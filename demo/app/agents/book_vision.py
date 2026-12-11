"""Optional click-to-recognize flow for a configured vision-language model."""

from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
import re
import subprocess
import time
from pathlib import Path

import requests
from PIL import Image

from book_import import page_image, book_pages, _configured
from config import image_analysis_url, image_api_key, image_model
import library_db
import local_book
from book_output import ffmpeg_executable


_status_cache: dict = {}


def review_scene_conditions(source_image: bytes, generated_path: Path,
                            scene: dict) -> dict:
    """Compare only clearly visible weather and time cues with the source page."""
    if (scene.get('visible_weather') not in {'晴', '雨', '阴'}
            and not (scene.get('visible_weather') == '不可见'
                     and scene.get('source_weather_verified'))):
        return {'passed': True, 'issues': [], 'status': 'source_weather_unknown'}
    with Image.open(generated_path) as image:
        preview = image.convert('RGB')
        preview.thumbnail((800, 800))
        buffer = BytesIO()
        preview.save(buffer, format='JPEG', quality=80)
    prompt = (
        '第一张是本页 PDF 原图，第二张是新插画。只核对可见的天气和天空、窗外环境、'
        '日夜光线是否明显矛盾。允许构图和画风改变；室内没有窗户时，不要臆测外面天气。'
        '若原图明确晴朗蓝天，新图出现雨滴、雨帘或乌云，判不通过；反之亦然。'
        '若原图窗外被遮挡、天气不可见，新图却明确画出窗外下雨，也判不通过。'
        '只在图片直接证明矛盾时拒绝，不确定时通过。'
        f"原图文字观察：{scene.get('visual_evidence', '')[:120]}；"
        f"预计天气：{scene['visible_weather']}。"
        '只输出 JSON：{"passed":true或false,"issues":["具体可见矛盾"]}。'
    )
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 220,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  {'type': 'image_url', 'image_url': {'url': _image_data(source_image)}},
                  {'type': 'image_url', 'image_url': {'url':
                      'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')}},
              ]}]}, timeout=90)
    response.raise_for_status()
    answer = response.json()['choices'][0]['message']['content']
    raw = answer if isinstance(answer, str) else ' '.join(
        part.get('text', '') for part in answer if isinstance(part, dict))
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('场景天气复核未返回 JSON')
    verdict = json.loads(match.group())
    if not isinstance(verdict.get('passed'), bool) or not isinstance(verdict.get('issues'), list):
        raise RuntimeError('场景天气复核字段无效')
    return {'passed': verdict['passed'],
            'issues': [str(item)[:120] for item in verdict['issues'][:3]],
            'status': 'checked'}


def review_generated_page(image_path: Path, page_text: str, visual_hint: str,
                          source_reference: bytes | None = None) -> dict:
    """Reject clear visual errors before a generated page enters the finished book."""
    with Image.open(image_path) as image:
        image.load()
        width, height = image.size
        if width < 1024 or height < 512 or not 1.2 <= width / height <= 2.4:
            return {'passed': False, 'issues': ['画面尺寸或比例不适合横向绘本'],
                    'width': width, 'height': height}
        output = BytesIO()
        preview = image.convert('RGB')
        preview.thumbnail((1280, 1280))
        preview.save(output, format='JPEG', quality=82)
    if image_api_key in {'', 'xxxx'} or image_model in {'', 'xxxx'}:
        raise RuntimeError('自动画面复核需要配置图像理解模型')
    prompt = (
        '你是儿童绘本插画的严格复核员。只根据所给图片判断明显错误，不评判主观美感。'
        '检查：本页主角和关键动作是否可见；主角外貌是否符合角色设定；'
        '是否出现明确禁止的服装、无关人物、文字、边框，或明显多余的肢体。'
        '头发丝、发夹数量、衣服细纹、单块道具颜色等微小差别不构成拒绝理由。'
        '只要求本页实际出现的人物和动作；不得根据全书角色设定要求所有角色每页同时出现。'
        '只在图片能明确证明矛盾时判为不通过；不确定时通过。'
        '只输出 JSON：{"passed":true或false,"issues":["具体可见问题"]}。'
        'Only require characters explicitly present in this page story. Do not require characters, props, or actions from later pages. '
        f'本页故事：{page_text[:280]}。角色与画面要求：{visual_hint[:500]}。'
    )
    if source_reference:
        prompt += (' The first image is the new illustration and the second is its source page. '
                   'Characters or props already visible on the source page are allowed even when the text does not name them. '
                   'If the source contains multiple sequential moments, the new illustration may show one representative moment selected by the page director. '
                   'Compare object counts and contact relationships only against that same moment; do not combine requirements from different panels. '
                   'Only reject a clearly wrong or newly invented character or action.')
    data_url = 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')
    content = [{'type': 'text', 'text': prompt},
               {'type': 'image_url', 'image_url': {'url': data_url}}]
    if source_reference:
        content.append({'type': 'image_url', 'image_url': {'url': _image_data(source_reference)}})
    response = requests.post(
        image_analysis_url,
        headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 260,
              'messages': [{'role': 'user', 'content': content}]}, timeout=90,
    )
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    raw = content if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict))
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('自动画面复核未返回 JSON')
    verdict = json.loads(match.group())
    if not isinstance(verdict.get('passed'), bool) or not isinstance(verdict.get('issues'), list):
        raise RuntimeError('自动画面复核返回的字段无效')
    return {'passed': verdict['passed'],
            'issues': [str(issue)[:120] for issue in verdict['issues'][:3]],
            'width': width, 'height': height}


def review_source_scale(source_image: bytes, generated_path: Path,
                        page_text: str) -> dict:
    """Catch clear changes to the relative scale of story-critical objects."""
    with Image.open(generated_path) as generated:
        output = BytesIO()
        preview = generated.convert('RGB')
        preview.thumbnail((640, 640))
        preview.save(output, format='JPEG', quality=78)
    original = _image_data(source_image)
    result = 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')
    prompt = (
        '第一张是原书这一页，第二张是重新创作的插画。允许完全不同的画风、构图、背景和景别。'
        '只检查故事关键角色或道具的类别、主要相对大小和必需的接触关系是否被明显改写。'
        '原页可能含多个连续小画面；只比较与当前生成插画同一时刻、同一动作的小画面，'
        '不要求把其它小画面的角色和道具全部放进一张新画。'
        '只有主角与中心道具的量级颠倒、关键道具变成另一种物体、故事动作所必需的接触被破坏时才判不通过。'
        '新画不必复制原图里装饰物的数量、颜色、精确位置和构图；同类结构可以重新设计。'
        '不要因普通透视变化或轻微比例差异判错。'
        '只输出 JSON：{"passed":true或false,"issues":["具体可见的比例或关系错误"]}。'
        'Only compare a prop when it is central to the current page action. Do not require every incidental character or small prop from the source illustration. '
        'Do not reject exact object counts unless individual pieces can be confidently enumerated in both images. '
        f'本页故事：{page_text[:300]}'
    )
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 260,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  {'type': 'image_url', 'image_url': {'url': original}},
                  {'type': 'image_url', 'image_url': {'url': result}},
              ]}]}, timeout=90)
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    raw = content if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict))
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('原书比例复核未返回 JSON')
    verdict = json.loads(match.group())
    if not isinstance(verdict.get('passed'), bool) or not isinstance(verdict.get('issues'), list):
        raise RuntimeError('原书比例复核字段无效')
    return {'passed': verdict['passed'],
            'issues': [str(issue)[:140] for issue in verdict['issues'][:3]]}


def review_generated_video(image_path: Path, video_path: Path,
                           duration: float = 5) -> dict:
    """Compare a generated video's middle frame with its approved illustration."""
    result = subprocess.run(
        [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-ss', str(duration / 2),
         '-i', str(video_path), '-frames:v', '1', '-vf', 'scale=640:-1',
         '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
        capture_output=True, timeout=30,
    )
    if result.returncode or not result.stdout:
        return {'passed': False, 'issues': ['视频中段无法提取画面']}
    with Image.open(image_path) as image:
        preview = image.convert('RGB')
        preview.thumbnail((640, 640))
        output = BytesIO()
        preview.save(output, format='JPEG', quality=78)
    first = 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')
    middle = 'data:image/jpeg;base64,' + base64.b64encode(result.stdout).decode('ascii')
    prompt = (
        '第一张是获准的绘本插画，第二张是以它生成的视频中段画面。'
        '只检查明确的错误：主角是否换成了别的角色，是否突然出现无关人物或多余肢体，'
        '是否从有明显手绘纹理的插画变成平滑的三维或塑料质感动画、真实摄影、黑屏或严重变形。'
        '蝴蝶、飞鸟等可自然飞入飞出画面，不属于无关人物或需要固定数量的道具；不要因此拒绝。'
        '允许视频压缩造成的细节减少，也允许正常动作和镜头移动。'
        'A 2D animation may soften paper texture during motion. Pass it when the characters remain recognizable and the result still looks drawn; reject clear 3D, photorealism, or identity changes. '
        '只输出 JSON：{"passed":true或false,"issues":["具体可见问题"]}。'
    )
    response = requests.post(
        image_analysis_url,
        headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 220,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  {'type': 'image_url', 'image_url': {'url': first}},
                  {'type': 'image_url', 'image_url': {'url': middle}},
              ]}]}, timeout=90,
    )
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    raw = content if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict))
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('自动视频复核未返回 JSON')
    verdict = json.loads(match.group())
    if not isinstance(verdict.get('passed'), bool) or not isinstance(verdict.get('issues'), list):
        raise RuntimeError('自动视频复核返回的字段无效')
    return {'passed': verdict['passed'],
            'issues': [str(issue)[:120] for issue in verdict['issues'][:3]]}


def review_motion_physics(video_path: Path, story_action: str) -> dict:
    """Review temporal object continuity using sampled frames, not one still."""
    from book_output import _duration
    seconds = _duration(ffmpeg_executable(), video_path)
    frames = []
    for fraction in (0.08, 0.4, 0.72, 0.94):
        result = subprocess.run(
            [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
             '-ss', str(max(0.1, seconds * fraction)), '-i', str(video_path),
             '-frames:v', '1', '-vf', 'scale=640:-1',
             '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
            capture_output=True, timeout=30)
        if result.returncode or not result.stdout:
            return {'passed': False, 'issues': ['无法提取连续视频帧']}
        frames.append('data:image/jpeg;base64,' +
                      base64.b64encode(result.stdout).decode('ascii'))
    prompt = (
        '以下四张图片按时间顺序取自同一个连续动画。只检查明显违反儿童可理解的物体运动：'
        '独立硬物是否无故融合成一块、凭空增减、穿过彼此；'
        '倒塌或散落的物体是否主要向下落到地面，而非整个建筑悬浮或碎块持续向上飞；'
        '重点追踪本段故事里被拿起、放下或掉落的物体，判断接触前后轮廓与数量。'
        '蝴蝶、飞鸟等会自主飞出画面的动物不属于硬物，数量可随其飞入飞出视野而变化。'
        '人物和主要道具是否突变，是否凭空出现未在首帧出现的人物。'
        '镜头必须固定：同一背景边界和主体大小应基本稳定；明显推近、拉远、横移、摇晃、跳帧都判失败。'
        '忽略背景装饰、纹理和微小物件的变化，不要以此作为拒绝原因。'
        '动作允许风格化，但独立物体和因果关系应保持可理解。'
        '只在四帧有明确证据时判失败，不确定则通过。'
        '只输出 JSON：{"passed":true或false,"issues":["具体可见问题"]}。'
        f'本段应有的动作：{story_action[:250]}。'
    )
    response = requests.post(
        image_analysis_url,
        headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 300,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  *[{'type': 'image_url', 'image_url': {'url': frame}}
                    for frame in frames]]}]}, timeout=120)
    response.raise_for_status()
    raw = _answer(response)
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('连续动作复核未返回 JSON')
    verdict = json.loads(match.group())
    if not isinstance(verdict.get('passed'), bool) or not isinstance(verdict.get('issues'), list):
        raise RuntimeError('连续动作复核字段无效')
    return {'passed': verdict['passed'],
            'issues': [str(issue)[:150] for issue in verdict['issues'][:3]]}


def review_object_persistence(video_path: Path, action: str) -> dict:
    """Reject rigid objects that silently morph, merge, or reappear within a shot."""
    from book_output import _duration
    seconds = _duration(ffmpeg_executable(), video_path)
    frames = []
    for fraction in (.08, .35, .62, .9):
        result = subprocess.run(
            [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
             '-ss', str(max(.1, seconds * fraction)), '-i', str(video_path),
             '-frames:v', '1', '-vf', 'scale=640:-1',
             '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
            capture_output=True, timeout=30)
        if result.returncode or not result.stdout:
            return {'passed': False, 'issues': ['无法提取连续视频帧']}
        frames.append('data:image/jpeg;base64,' + base64.b64encode(result.stdout).decode('ascii'))
    prompt = (
        '四张图是同一个视频的连续时间点。请像连续性场记一样逐个追踪正在接触或运动的硬物。'
        '先在第一帧识别这些硬物各自的颜色、几何形状、边界、相邻关系；'
        '再比较后续帧。若某块被压入另一块、红色三角形变为方块、'
        '两块合并、原物突然消失或散落物无因重新搭起，判失败。'
        '此项只追踪故事关键硬物；蝴蝶、飞鸟、其他会自主飞出画面的动物不要求四帧始终可见。'
        '不要因人物表情、光线或小纹理变化判失败。只依据画面，不要假定提示词已实现。'
        '输出 JSON：{"passed":true或false,"issues":["具体物体、前后帧和变化"]}。'
        f'预期动作：{action[:220]}。'
    )
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 350,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  *[{'type': 'image_url', 'image_url': {'url': frame}} for frame in frames],
              ]}]}, timeout=120)
    raw = _answer(response)
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        return {'passed': False, 'issues': ['物体连续性复核没有有效结果']}
    try:
        verdict = json.loads(match.group())
    except json.JSONDecodeError:
        return {'passed': False, 'issues': ['物体连续性复核 JSON 无效']}
    return {'passed': verdict.get('passed') is True,
            'issues': [str(issue)[:160] for issue in verdict.get('issues', [])[:3]]}


def review_stacked_structure(video_path: Path, story_action: str) -> dict:
    """Inspect a close crop of a rigid stack for replaced or swallowed pieces."""
    if not re.search(r'堆叠|搭|垒|结构|支撑|倒塌|坍塌|倾倒|摇晃|摆放|'
                     r'pile|stack|tower|collapse|build|assemble', story_action, re.I):
        return {'passed': True, 'issues': [], 'status': 'no_stack_action'}
    from book_output import _duration
    seconds = _duration(ffmpeg_executable(), video_path)
    frames = []
    for fraction in (.04, .25, .5, .75, .94):
        raw = subprocess.run(
            [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
             '-ss', str(max(.08, seconds * fraction)), '-i', str(video_path),
             '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
            capture_output=True, timeout=30)
        if raw.returncode or not raw.stdout:
            return {'passed': False, 'issues': ['无法提取堆叠结构连续帧']}
        frames.append(Image.open(BytesIO(raw.stdout)).convert('RGB'))
    first = BytesIO()
    frames[0].resize((640, round(frames[0].height * 640 / frames[0].width))).save(first, 'JPEG')
    locate = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 160,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text':
                   '找出画面中由多个可分辨硬质部件组成的堆叠结构。只输出 JSON：'
                   '{"box":[左,上,右,下]}，坐标归一化到 0～1；没有则输出 {"box":null}。'},
                  {'type': 'image_url', 'image_url': {'url':
                      'data:image/jpeg;base64,' + base64.b64encode(first.getvalue()).decode('ascii')}},
              ]}]}, timeout=90)
    match = re.search(r'\{.*\}', _answer(locate), re.S)
    if not match:
        return {'passed': False, 'issues': ['堆叠结构定位无有效结果']}
    box = json.loads(match.group()).get('box')
    if not isinstance(box, list) or len(box) != 4:
        return {'passed': True, 'issues': [], 'status': 'stack_not_visible'}
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return {'passed': False, 'issues': ['堆叠结构位置无效']}
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return {'passed': False, 'issues': ['堆叠结构位置无效']}
    margin = .045
    content = [{'type': 'text', 'text': (
        '五张近景按时间排列，显示同一个刚性堆叠结构。逐件观察颜色、边界、上下支撑。'
        '如果手把一个部件放到顶部，原本顶部的部件必须仍完整可见，新件应清楚地位于其上；'
        '若新部件覆盖、吞进或替代原部件，或在声称继续搭高时原有部件数并未增加，判不通过。'
        '短暂被手遮挡不算消失，但手离开后必须恢复。若没有真实放置动作，结构保持稳定即可通过。'
        '只依据画面，不因提示词声称物理正确就通过。'
        f'本段动作：{story_action[:170]}。'
        '只返回 JSON：{"passed":true或false,"issues":["具体时间与部件变化"]}。')}]
    for frame in frames:
        left = max(0, int((x1 - margin) * frame.width))
        top = max(0, int((y1 - margin) * frame.height))
        right = min(frame.width, int((x2 + margin) * frame.width))
        bottom = min(frame.height, int((y2 + margin) * frame.height))
        crop = frame.crop((left, top, right, bottom))
        crop.thumbnail((640, 640))
        output = BytesIO()
        crop.save(output, 'JPEG', quality=82)
        content.append({'type': 'image_url', 'image_url': {'url':
            'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')}})
    review = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 300,
              'messages': [{'role': 'user', 'content': content}]}, timeout=120)
    match = re.search(r'\{.*\}', _answer(review), re.S)
    if not match:
        return {'passed': False, 'issues': ['堆叠结构近景复核无有效结果']}
    verdict = json.loads(match.group())
    return {'passed': verdict.get('passed') is True,
            'issues': [str(v)[:160] for v in verdict.get('issues', [])[:3]],
            'status': 'checked', 'box': box}


def review_video_story_alignment(video_path: Path, page_text: str) -> dict:
    """Reject a clear emotional or plot reversal within the current page."""
    from book_output import _duration
    seconds = _duration(ffmpeg_executable(), video_path)
    frames = []
    for fraction in (.15, .55, .9):
        result = subprocess.run(
            [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
             '-ss', str(max(.1, seconds * fraction)), '-i', str(video_path),
             '-frames:v', '1', '-vf', 'scale=640:-1', '-f', 'image2pipe',
             '-vcodec', 'mjpeg', '-'], capture_output=True, timeout=30)
        if result.returncode or not result.stdout:
            return {'passed': False, 'issues': ['无法提取剧情复核画面']}
        frames.append('data:image/jpeg;base64,' + base64.b64encode(result.stdout).decode('ascii'))
    prompt = (
        '三张图是同一页视频按时间排列的画面。只检查与本页故事明确矛盾的行为或情绪转折。'
        '如果故事说人物仍难过、想念某人，而画面在问题解决前让她突然开心大笑、离开原本位置去庆祝，应判失败。'
        '若故事明确写出开心或问题解决，则允许转为高兴。'
        '轻微表情变化和正常动作不要拒绝；只据可见画面判断。'
        f'本页完整故事：{page_text[:450]}。'
        '只输出 JSON：{"passed":true或false,"issues":["可见的具体矛盾"]}。'
    )
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 260,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  *[{'type': 'image_url', 'image_url': {'url': frame}} for frame in frames],
              ]}]}, timeout=120)
    raw = _answer(response)
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        return {'passed': False, 'issues': ['剧情复核没有有效结果']}
    verdict = json.loads(match.group())
    return {'passed': verdict.get('passed') is True,
            'issues': [str(issue)[:150] for issue in verdict.get('issues', [])[:3]]}


def review_scene_transition(previous_video: Path, next_video: Path,
                            previous_action: str, next_action: str) -> dict:
    """Check that a persistent scene state is not reset at a shot or page cut."""
    from book_output import _duration
    sources = ((previous_video, max(.1, _duration(ffmpeg_executable(), previous_video) - .35)),
               (next_video, .25))
    frames = []
    for video, second in sources:
        result = subprocess.run(
            [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
             '-ss', str(second), '-i', str(video), '-frames:v', '1',
             '-vf', 'scale=640:-1', '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
            capture_output=True, timeout=30)
        if result.returncode or not result.stdout:
            return {'passed': False, 'issues': ['无法提取镜头接点画面']}
        frames.append('data:image/jpeg;base64,' + base64.b64encode(result.stdout).decode('ascii'))
    prompt = (
        '两张图分别是前镜头结尾与下一镜头开头。判断跨镜头仍应持续的物体状态是否矛盾。'
        '例如已经完全倒塌的刚性结构不能在紧接着的同一场景无因重新搭起；'
        '已经放下的物体不能无因回到手里。允许正常换场、景别变化、光线和表情变化。'
        '蝴蝶和飞鸟可以自然飞出或飞入画面，不必在两个镜头始终可见；只核对持续存在的关键硬物。'
        '只按可见物体及故事的时间先后判断，不要把背景细节变化当作失败。'
        '输出 JSON：{"passed":true或false,"issues":["具体冲突"]}。'
        f'前动作：{previous_action[:160]}。后动作：{next_action[:160]}。'
    )
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 300,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  *[{'type': 'image_url', 'image_url': {'url': frame}} for frame in frames],
              ]}]}, timeout=120)
    raw = _answer(response)
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        return {'passed': False, 'issues': ['场景接续复核没有有效结果']}
    try:
        verdict = json.loads(match.group())
    except json.JSONDecodeError:
        return {'passed': False, 'issues': ['场景接续复核 JSON 无效']}
    return {'passed': verdict.get('passed') is True,
            'issues': [str(issue)[:160] for issue in verdict.get('issues', [])[:3]]}


def review_next_page_image(previous_video: Path, next_image: Path,
                           previous_action: str, next_action: str) -> dict:
    """Catch a state reset before animating the next page's approved still."""
    from book_output import _duration
    second = max(.1, _duration(ffmpeg_executable(), previous_video) - .35)
    result = subprocess.run(
        [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error',
         '-ss', str(second), '-i', str(previous_video), '-frames:v', '1',
         '-vf', 'scale=640:-1', '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
        capture_output=True, timeout=30)
    if result.returncode or not result.stdout:
        return {'passed': False, 'issues': ['无法提取上一页末帧']}
    with Image.open(next_image) as source:
        preview = source.convert('RGB')
        preview.thumbnail((640, 640))
        output = BytesIO()
        preview.save(output, format='JPEG', quality=80)
    images = [result.stdout, output.getvalue()]
    prompt = (
        '第一张是上一页动画的真实末帧，第二张是下一页准备使用的插画首帧。'
        '比较同一场景中仍需持续的硬物状态。已完全倒塌、破碎、打开、拿走或放下的物体，'
        '若没有故事中的重建动作，下一页不能无因恢复原状。允许自然换场和人物表情变化。'
        '只依据可见证据，输出 JSON：{"passed":true或false,"issues":["具体状态冲突"]}。'
        f'上一页：{previous_action[:150]}。下一页：{next_action[:150]}。'
    )
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 300,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  *[{'type': 'image_url', 'image_url': {'url':
                      'data:image/jpeg;base64,' + base64.b64encode(data).decode('ascii')}}
                    for data in images],
              ]}]}, timeout=120)
    raw = _answer(response)
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        return {'passed': False, 'issues': ['跨页插画复核没有有效结果']}
    try:
        verdict = json.loads(match.group())
    except json.JSONDecodeError:
        return {'passed': False, 'issues': ['跨页插画复核 JSON 无效']}
    return {'passed': verdict.get('passed') is True,
            'issues': [str(issue)[:160] for issue in verdict.get('issues', [])[:3]]}


def review_shot_pair(first_path: Path, second_path: Path,
                     character_brief: str) -> dict:
    """Check a second shot's recurring character and art style against its page image."""
    images = []
    for path in (first_path, second_path):
        with Image.open(path) as source:
            preview = source.convert('RGB')
            preview.thumbnail((640, 640))
            output = BytesIO()
            preview.save(output, format='JPEG', quality=78)
        images.append('data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii'))
    prompt = (
        '这是同一绘本同一页的两个不同时间点和不同景别的镜头首帧。'
        '只判断明确的角色身份、固定外貌标记、关键道具或画风冲突。'
        '表情、姿势、朝向、位置、镜头远近和构图可以随故事动作变化，不因此判错。'
        '若某角色只在其中一张出现，也不因此判错。'
        '只输出 JSON：{"passed":true或false,"issues":["具体可见冲突"]}。'
        f'全书角色设定：{character_brief[:300]}。'
    )
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 200,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  *({'type': 'image_url', 'image_url': {'url': url}} for url in images),
              ]}]}, timeout=90)
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    raw = content if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict))
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('镜头一致性复核未返回 JSON')
    verdict = json.loads(match.group())
    if not isinstance(verdict.get('passed'), bool) or not isinstance(verdict.get('issues'), list):
        raise RuntimeError('镜头一致性复核字段无效')
    return {'passed': verdict['passed'],
            'issues': [str(issue)[:120] for issue in verdict['issues'][:3]]}


def review_book_style(anchor_path: Path, candidate_path: Path) -> dict:
    """Compare art direction across two pages without requiring the same scene."""
    images = []
    for path in (anchor_path, candidate_path):
        with Image.open(path) as source:
            preview = source.convert('RGB')
            preview.thumbnail((640, 640))
            output = BytesIO()
            preview.save(output, format='JPEG', quality=78)
        images.append('data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii'))
    prompt = (
        'These are illustrations from adjacent pages of one picture book. '
        'The scenes, actions, props, weather, and backgrounds should differ. '
        'Ignore missing or added scene props entirely. Judge only major changes in '
        'the recurring characters and overall medium, such as 2D watercolor turning into 3D or a photograph. '
        'Differences in line weight, paint blending, lighting, and scene composition are acceptable. '
        'Expression, emotion, pose, viewing angle, and shot distance may change with the story and are not style errors. '
        'Tiny accessory counts or one missing hair clip are not sufficient to reject an otherwise recognizable character. '
        'Only compare a character if that same character is visible in both images. '
        'Do not reject because a character or animal from the first page is absent on the second page. '
        'Return JSON only: {"passed":true or false,"issues":["visible issue"]}.')
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 180,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  *({'type': 'image_url', 'image_url': {'url': url}} for url in images),
              ]}]}, timeout=90)
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    raw = content if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict))
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('Art style review did not return JSON')
    verdict = json.loads(match.group())
    if not isinstance(verdict.get('passed'), bool) or not isinstance(verdict.get('issues'), list):
        raise RuntimeError('Art style review fields are invalid')
    issues = [str(issue)[:120] for issue in verdict['issues'][:3]]
    non_style = ('expression', 'emotion', 'pose', 'smiling', 'facial',
                 'hair clip', 'hairpin', 'tiny accessory',
                 '表情', '情绪', '姿势', '微笑', '视角', '景别', '发夹', '小饰品')
    if not verdict['passed'] and issues and all(
            any(word in issue.casefold() for word in non_style) for issue in issues):
        return {'passed': True, 'issues': [], 'status': 'only_story_expression_changed'}
    return {'passed': verdict['passed'], 'issues': issues}


def describe_shot_continuity(image_path: Path) -> str:
    """Extract concrete visible continuity details before an optional second shot."""
    with Image.open(image_path) as source:
        preview = source.convert('RGB')
        preview.thumbnail((640, 640))
        output = BytesIO()
        preview.save(output, format='JPEG', quality=78)
    image_url = 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')
    response = requests.post(
        image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 220,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text':
                   '请用不超过120字描述这幅儿童绘本插画中主角的颜色、花纹、服饰或特殊标记、'
                   '关键道具、所处场景和画风。只描述明确看见的内容；不推测故事情节。'},
                  {'type': 'image_url', 'image_url': {'url': image_url}},
              ]}]}, timeout=90)
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    description = content.strip() if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict)).strip()
    if not description:
        raise RuntimeError('画面连续性描述为空')
    return description[:180]


def _probe_image() -> str:
    output = BytesIO()
    Image.new("RGB", (224, 224), "white").save(output, format="JPEG", quality=65)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def status() -> dict:
    if not (_configured(image_analysis_url) and image_api_key not in {"", "xxxx"}
            and image_model not in {"", "xxxx"}):
        return {"available": False, "reason": "尚未配置图像理解模型 API"}
    now = time.monotonic()
    if _status_cache and now < _status_cache["expires_at"]:
        return {key: value for key, value in _status_cache.items() if key != "expires_at"}
    try:
        for attempt in range(2):
            response = requests.post(
                image_analysis_url,
                headers={"Authorization": f"Bearer {image_api_key}"},
                json={"model": image_model, "max_tokens": 8,
                      "messages": [{"role": "user", "content": [
                          {"type": "text", "text": "图中有什么？"},
                          {"type": "image_url", "image_url": {"url": _probe_image()}},
                      ]}]},
                timeout=12,
            )
            if response.ok or attempt == 1:
                break
            try:
                if response.json().get("error", {}).get("code") != "ModelNotOpen":
                    break
            except ValueError:
                break
        if response.ok:
            result = {"available": True, "reason": "视觉识别模型已就绪"}
        else:
            try:
                code = response.json().get("error", {}).get("code", "")
            except ValueError:
                code = ""
            if code == "ModelNotOpen":
                reason = f"火山方舟尚未开通视觉模型 {image_model}，请在同一项目的开通管理中启用"
            elif response.status_code in (401, 403):
                reason = "视觉模型鉴权失败，请检查方舟 API Key 与项目权限"
            else:
                reason = f"视觉模型状态检查失败（HTTP {response.status_code}{'，' + code if code else ''}）"
            result = {"available": False, "reason": reason}
    except requests.RequestException:
        result = {"available": False, "reason": "暂时无法连接视觉模型接口，请稍后重试"}
    _status_cache.clear()
    _status_cache.update(result, expires_at=now + (600 if result["available"] else 30))
    return result


def available() -> bool:
    return status()["available"]


def _image_data(image: bytes) -> str:
    picture = Image.open(BytesIO(image)).convert("RGB")
    picture.thumbnail((960, 960), Image.Resampling.LANCZOS)
    output = BytesIO()
    picture.save(output, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def _answer(response: requests.Response) -> str:
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return content.strip() if isinstance(content, str) else " ".join(
        part.get("text", "") for part in content if isinstance(part, dict)
    ).strip()


def precompute_page(slug: str, index: int) -> int:
    """One vision call finds a few obvious illustrated objects for quick later taps."""
    pages = book_pages(slug)
    if not 0 <= index < len(pages):
        raise IndexError(index)
    image = page_image(slug, index)
    digest = hashlib.sha256(image).hexdigest()
    existing = library_db.get_page_objects(slug, index, digest, image_model)
    if existing is not None:
        return len(existing)
    state = status()
    if not state["available"]:
        raise RuntimeError(state["reason"])
    needs_text = not pages[index].get('original', '').strip()
    prompt = (
        "观察这页儿童绘本，找出最多 8 个清晰可见、适合孩子点击探索的主要物体或角色。"
        "只返回 JSON，格式：{\"page_text\":\"原书可见文字\",\"objects\":[{\"name\":\"名称\","
        "\"description\":\"一句能直接朗读、自然通顺、适合儿童的中文讲解\",\"box\":[左,上,右,下]}]}。"
        "description 不要写“名称”“介绍”等标签，不要重复标题，不要编造画面之外的细节。"
        "box 是整张图片宽高归一化到 0~1 后的物体范围；不要包含整页、背景或看不清的东西。"
        + ("page_text 请逐字抄录图片里看得清的印刷文字，保留原语言和阅读顺序；看不清的不要编造。"
           if needs_text else "此页已有原文，page_text 填空字符串。")
        + f"参考书页文字：{pages[index].get('original', '')[:450]}"
    )
    response = requests.post(
        image_analysis_url,
        headers={"Authorization": f"Bearer {image_api_key}"},
        json={"model": image_model, "max_tokens": 850,
              "messages": [{"role": "user", "content": [
                  {"type": "text", "text": prompt},
                  {"type": "image_url", "image_url": {"url": _image_data(image)}},
              ]}]}, timeout=90,
    )
    raw = _answer(response)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise RuntimeError("视觉模型未返回可用的物体位置数据")
    try:
        payload = json.loads(match.group())
        candidates = payload["objects"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("视觉模型返回的物体位置数据无效") from exc
    if not isinstance(candidates, list):
        raise RuntimeError("视觉模型返回的物体列表无效")
    objects = []
    for item in candidates[:8]:
        if not isinstance(item, dict):
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in item["box"])
            name = str(item["name"]).strip()[:40]
            description = str(item["description"]).strip()[:180]
        except (KeyError, TypeError, ValueError):
            continue
        if name and description and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
            objects.append({"name": name, "description": description,
                            "box": [x1, y1, x2, y2]})
    library_db.put_page_objects(slug, index, digest, image_model, objects)
    if needs_text and slug.startswith('upload-'):
        page_text = str(payload.get('page_text') or '').strip()[:12000]
        if page_text:
            local_book.save_page(slug, index, page_text, False)
            book_pages(slug)
    return len(objects)


def _prepared_answer(objects: list[dict], x: float, y: float) -> str | None:
    matches = [item for item in objects if item["box"][0] <= x <= item["box"][2]
               and item["box"][1] <= y <= item["box"][3]]
    if not matches:
        return None
    def priority(entry):
        name = str(entry.get('name', ''))
        background = any(word in name for word in
                         ('墙', '地板', '地面', '天空', '草地', '窗外', '背景',
                          '沙发', '地毯', '窗户', '窗帘', '房间'))
        area = ((entry['box'][2] - entry['box'][0]) *
                (entry['box'][3] - entry['box'][1]))
        rank = (1 if '窗户' in name or '窗帘' in name else 2) if background else 0
        return (rank, area)
    item = min(matches, key=priority)
    return _smooth_answer(item['description'])


def precompute_generated(image: bytes, text: str, book_id: str, index: int,
                         refresh: bool = False,
                         focus_points: list[tuple[float, float]] | None = None) -> int:
    """Prepare visible objects during generation so common taps need no model call."""
    digest = hashlib.sha256(image).hexdigest()
    existing = library_db.get_page_objects(book_id, index, digest, image_model)
    if existing is not None and not refresh:
        return len(existing)
    prompt = (
        '观察这张儿童绘本画面，覆盖前景、中景、背景及角落中可点击的区域，最多 24 个。'
        '除人物道具外，也识别清晰可见的墙壁、地板、天空、草地等背景区域；'
        '背景范围可以较大，但不要把前景人物或道具的主要部分当成背景。'
        '人物和动物的框应覆盖画面中完整可见的头、身体和四肢；只有确实被裁切或遮挡时才框局部，不能只框腿却漏掉可见的头和上身。'
        '请按顺序列出：全部主要角色、可见的墙面/地面/窗户等背景分区、主要道具，最后才是少量细小物件。'
        '同类重复的小物件合成一个区域讲解，不要拆成十几个框挤掉墙面或人物。'
        '只返回 JSON：{"objects":[{"name":"名称","description":"适合儿童朗读的一句画面讲解",'
        '"box":[左,上,右,下]}]}。box 是整张图归一化到 0～1 的位置。'
        '先以画面为证据，再用故事文字消除名称歧义；故事提到但画面没有的东西不能列入。'
        '框尽量贴合目标，不要覆盖整页或把不同背景区域合并。看不清的区域留空，不要编造。'
        + (('特别检查这些相对位置及其清晰可见的背景：' +
            '、'.join(f'横向{x:.0%}纵向{y:.0%}' for x, y in focus_points[:5]) + '。')
           if focus_points else '')
        + '参考故事：' + text[:350]
    )
    candidates = None
    for attempt in range(2):
        response = requests.post(
            image_analysis_url, headers={'Authorization': f'Bearer {image_api_key}'},
            json={'model': image_model, 'max_tokens': 2500,
                  'messages': [{'role': 'user', 'content': [
                      {'type': 'text', 'text': prompt + ('严格闭合 JSON 的所有括号，不加说明。' if attempt else '')},
                      {'type': 'image_url', 'image_url': {'url': _image_data(image)}},
                  ]}]}, timeout=90)
        raw = _answer(response)
        match = re.search(r'\{.*\}', raw, re.S)
        if match:
            try:
                candidates = json.loads(match.group()).get('objects')
                break
            except json.JSONDecodeError:
                pass
    if not isinstance(candidates, list):
        raise RuntimeError('生成页物体预识别没有返回物体列表')
    objects = []
    for item in candidates[:24]:
        if not isinstance(item, dict):
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in item['box'])
            name = str(item['name']).strip()[:40]
            description = str(item['description']).strip()[:180]
        except (KeyError, TypeError, ValueError):
            continue
        if name and description and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
            objects.append({'name': name, 'description': description,
                            'box': [x1, y1, x2, y2]})
    library_db.put_page_objects(book_id, index, digest, image_model, objects)
    if refresh:
        library_db.clear_recognitions_for_image(book_id, index, digest)
    return len(objects)


def _smooth_answer(answer: str) -> str:
    text = re.sub(r"(?m)^\s*(?:名称|介绍|物体|回答)\s*[：:]\s*", "", answer).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1 and len(lines[0]) <= 16 and not re.search(r"[。！？!?]", lines[0]):
        lines = lines[1:]
    text = " ".join(lines).strip(' "“”')
    if text and text[-1] not in '。！？!?':
        text += '。'
    return text


def recognize(slug: str, index: int, x: float, y: float) -> dict:
    if not 0 <= x <= 1 or not 0 <= y <= 1:
        raise ValueError("点击位置超出图片范围")
    pages = book_pages(slug)
    if not 0 <= index < len(pages):
        raise IndexError(index)
    image = page_image(slug, index)
    digest = hashlib.sha256(image).hexdigest()
    cell_x, cell_y = round(x * 20), round(y * 20)
    cached = library_db.get_recognition(slug, index, digest, cell_x, cell_y)
    if cached:
        return {**cached, "answer": _smooth_answer(cached["answer"]), "cached": True}
    objects = library_db.get_page_objects(slug, index, digest, image_model)
    prepared = _prepared_answer(objects, x, y) if objects else None
    if prepared:
        result = {"answer": prepared, "page": index + 1,
                  "position": {"x": x, "y": y}, "precomputed": True}
        library_db.put_recognition(slug, index, digest, cell_x, cell_y, result)
        return {**result, "cached": True}
    state = status()
    if not state["available"]:
        raise RuntimeError(state["reason"])
    data_url = _image_data(image)
    page = pages[index]
    prompt = (
        f"这是儿童读物第 {index + 1} 页。孩子点击了图片中横向 {x:.0%}、纵向 {y:.0%} 的位置。"
        "识别该位置最明显的具体物体或角色，用一到两句自然、通顺、适合直接朗读给幼童听的简体中文回答。"
        "直接说“这是……，它……”，不要分点、不要写“名称/介绍”等标签，也不要重复词语。"
        "只讲图片和书页里能证实的内容；若无法确定，就说“这里有点看不清，我们换个地方看看吧。”"
        f"书页文字：{page.get('original', '')[:500]}。"
    )
    response = requests.post(
        image_analysis_url,
        headers={"Authorization": f"Bearer {image_api_key}"},
        json={"model": image_model, "max_tokens": 180,
              "messages": [{"role": "user", "content": [
                  {"type": "text", "text": prompt},
                  {"type": "image_url", "image_url": {"url": data_url}},
              ]}]}, timeout=60,
    )
    if not response.ok:
        try:
            code = response.json().get("error", {}).get("code")
        except ValueError:
            code = None
        if code == "ModelNotOpen":
            _status_cache.clear()
            raise RuntimeError(f"视觉模型 {image_model} 暂未在当前方舟项目生效，请稍后重试")
    answer = _smooth_answer(_answer(response))
    if not answer:
        raise RuntimeError("视觉模型没有返回识别结果")
    result = {"answer": answer, "page": index + 1, "position": {"x": x, "y": y}}
    library_db.put_recognition(slug, index, digest, cell_x, cell_y, result)
    return {**result, "cached": False}


def recognize_generated(image: bytes, text: str, book_id: str, index: int,
                        x: float, y: float) -> dict:
    """Recognize a tap on a finished book's generated illustration."""
    if not 0 <= x <= 1 or not 0 <= y <= 1:
        raise ValueError("点击位置超出图片范围")
    digest = hashlib.sha256(image).hexdigest()
    cell_x, cell_y = round(x * 20), round(y * 20)
    cached = library_db.get_recognition(book_id, index, digest, cell_x, cell_y)
    if cached:
        return {**cached, "answer": _smooth_answer(cached["answer"]), "cached": True}
    objects = library_db.get_page_objects(book_id, index, digest, image_model)
    prepared = _prepared_answer(objects, x, y) if objects else None
    if prepared:
        result = {'answer': prepared, 'page': index,
                  'position': {'x': x, 'y': y}, 'precomputed': True}
        library_db.put_recognition(book_id, index, digest, cell_x, cell_y, result)
        return {**result, 'cached': True}
    state = status()
    if not state["available"]:
        raise RuntimeError(state["reason"])
    prompt = (
        f"这是儿童互动绘本第 {index} 页的插画。孩子点击了画面中横向 {x:.0%}、纵向 {y:.0%} 的位置。"
        "识别该位置最明显的角色、物体或背景区域（例如墙壁、地板），用一到两句自然、适合儿童听的简体中文回答。"
        "只讲插画中能看见的内容；无法确定时请明确说看不清，不要猜测。"
        f"本页故事文字：{text[:500]}"
    )
    response = requests.post(
        image_analysis_url,
        headers={"Authorization": f"Bearer {image_api_key}"},
        json={"model": image_model, "max_tokens": 180,
              "messages": [{"role": "user", "content": [
                  {"type": "text", "text": prompt},
                  {"type": "image_url", "image_url": {"url": _image_data(image)}},
              ]}]}, timeout=60,
    )
    answer = _smooth_answer(_answer(response))
    if not answer:
        raise RuntimeError("视觉模型没有返回识别结果")
    result = {"answer": answer, "page": index, "position": {"x": x, "y": y}}
    library_db.put_recognition(book_id, index, digest, cell_x, cell_y, result)
    return {**result, "cached": False}
