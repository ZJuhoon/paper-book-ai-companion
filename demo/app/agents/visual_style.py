"""Shared visual briefs for reproducible picture-book redraws."""

import base64
from io import BytesIO
import json
import re

from PIL import Image
import requests

from config import image_analysis_url, image_api_key, image_model

SAMPLE_VISUAL_BIBLES = {
    'a-house-for-mouse': (
        '主角是一只小小的棕灰色老鼠，圆耳朵、细长尾巴；远处的房子是温暖的黄色。'
        '老鼠只有天然皮毛，不穿衣服、背带裤，也不佩戴饰物。只画本页实际出现的角色。'
    ),
    'come-back-cat': (
        '主角是一只橙棕色虎斑猫，圆脸、大眼睛、长条纹尾巴；室内有粉红色沙发。'
        '只画本页实际出现的角色。'
    ),
    'hippo-wants-to-dance': (
        '主角是灰色河马，圆润身体、粉色耳朵内侧和脚趾甲，头上系着醒目的黄色蝴蝶结；'
        '只画本页实际出现的角色。'
    ),
}


def build_visual_brief(slug: str, source_pages: list[dict], page_loader,
                       session: requests.Session) -> tuple[str, str]:
    """Get one book-wide character description before generating any page."""
    if slug in SAMPLE_VISUAL_BIBLES:
        return SAMPLE_VISUAL_BIBLES[slug], 'curated_sample'
    content = [{'type': 'text', 'text': (
        '你是儿童绘本的角色设定编辑。观察下面最多三页原书画面和文字，'
        '总结贯穿全书的主角外貌、颜色、服饰及稳定道具，最多 180 字。'
        '只写有图文依据的稳定特征，不描述单页构图，不虚构角色或服饰。'
        '天气、时段、窗外天空、地点和光线若会逐页变化，不得写入全书设定；留给逐页观察。'
        '明确区分全书稳定的角色外貌与只在个别页面出现的动作；角色数量、大小和接触关系以逐页画面要点为准。'
        '这段文字将用于逐页重新创作插画，不能复制原画。原书文字：'
        + ' '.join(str(page.get('original', ''))[:220] for page in source_pages[:3])[:900]
    )}]
    for page in source_pages:
        if len(content) >= 4:
            break
        if not page.get('image_url'):
            continue
        raw = page_loader(slug, page['index'])
        with Image.open(BytesIO(raw)) as image:
            preview = image.convert('RGB')
            preview.thumbnail((768, 768))
            output = BytesIO()
            preview.save(output, format='JPEG', quality=78)
        content.append({'type': 'image_url', 'image_url': {
            'url': 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')}})
    response = session.post(
        image_analysis_url,
        headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 260,
              'messages': [{'role': 'user', 'content': content}]}, timeout=90,
    )
    response.raise_for_status()
    answer = response.json()['choices'][0]['message']['content']
    brief = answer.strip() if isinstance(answer, str) else ' '.join(
        part.get('text', '') for part in answer if isinstance(part, dict)).strip()
    if not brief:
        raise RuntimeError('画面理解模型未返回全书角色设定')
    return brief[:300], 'vision_model'


def redraw_hint(slug: str, source_page: dict | None,
                book_brief: str | None = None) -> str:
    """Combine a book-wide character brief with this page's visual evidence."""
    parts = [book_brief if book_brief is not None else SAMPLE_VISUAL_BIBLES.get(slug, '')]
    if source_page:
        parts.append(source_page.get('illustration_hint', ''))
    return ' '.join(part.strip() for part in parts if part.strip())


def describe_source_page(image_bytes: bytes, story_text: str,
                         session: requests.Session) -> str:
    """Describe page facts for the text-only director; ignore printed layout."""
    with Image.open(BytesIO(image_bytes)) as image:
        preview = image.convert('RGB')
        preview.thumbnail((1024, 1024))
        output = BytesIO()
        preview.save(output, format='JPEG', quality=80)
    content = [
        {'type': 'text', 'text': (
            '你是绘本原图的事实观察员。只看插画区域，列出本页可见人物和动物的身份、数量、'
            '衣着与颜色、重要道具、谁拿着或叼着什么、位置与动作、场景。'
            '另外明确描述本页看得见的室内外位置、窗外天空、雨或阳光、地面是否湿润和时段光线；'
            '看不到天气时写“天气不可见”，不要沿用前页天气或根据情节猜测。'
            '若同一 PDF 页面有连续两幅画，按先后写清。不要把文字、练习栏、水印当作插画。'
            '不确定的细节写“不确定”，不要推测。结合本页故事文字核对名称：'
            + story_text[:350])},
        {'type': 'image_url', 'image_url': {'url':
            'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')}}]
    response = session.post(
        image_analysis_url,
        headers={'Authorization': f'Bearer {image_api_key}'},
        json={'model': image_model, 'max_tokens': 700,
              'messages': [{'role': 'user', 'content': content}]}, timeout=90)
    response.raise_for_status()
    answer = response.json()['choices'][0]['message']['content']
    description = answer.strip() if isinstance(answer, str) else ' '.join(
        part.get('text', '') for part in answer if isinstance(part, dict)).strip()
    if not description:
        raise RuntimeError('画面观察模型未返回本页事实')
    return description[:2500]


def verify_source_weather(image_bytes: bytes, session: requests.Session) -> dict:
    """Independently check visible weather without story text contamination."""
    with Image.open(BytesIO(image_bytes)) as opened:
        preview = opened.convert('RGB')
        preview.thumbnail((900, 900))
        output = BytesIO()
        preview.save(output, 'JPEG', quality=82)
    content = [
        {'type': 'text', 'text': (
            '只看这张原书插画的像素，不读取或猜测剧情。判断室外天气是否实际可见。'
            '若百叶帘、窗帘或墙面遮住窗外，即使室内光线明亮，也写 not_visible。'
            '仅当清楚看见雨滴/雨帘才写 rainy；仅当清楚看见晴朗天空或阳光才写 sunny。'
            '不要把窗框线条、纸纹或装饰图案当作雨滴。'
            '只返回 JSON：{"weather":"sunny|rainy|cloudy|not_visible|uncertain",'
            '"evidence":"可直接指出的画面位置与可见证据"}。')},
        {'type': 'image_url', 'image_url': {'url':
            'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')}},
    ]
    response = session.post(image_analysis_url,
                            headers={'Authorization': f'Bearer {image_api_key}'},
                            json={'model': image_model, 'max_tokens': 180,
                                  'messages': [{'role': 'user', 'content': content}]},
                            timeout=90)
    response.raise_for_status()
    answer = response.json()['choices'][0]['message']['content']
    raw = answer if isinstance(answer, str) else ' '.join(
        part.get('text', '') for part in answer if isinstance(part, dict))
    match = re.search(r'\{.*\}', raw, re.S)
    if not match:
        raise RuntimeError('原页天气复核未返回 JSON')
    verdict = json.loads(match.group())
    if verdict.get('weather') not in {'sunny', 'rainy', 'cloudy', 'not_visible', 'uncertain'}:
        raise RuntimeError('原页天气复核结果无效')
    return {'weather': verdict['weather'], 'evidence': str(verdict.get('evidence', ''))[:150]}
