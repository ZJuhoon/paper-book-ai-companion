"""Create a reviewable story script grounded in an imported picture book."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import requests

from book_import import LIBRARY, _book_path, _configured, _markdown_pages, book_pages, page_image
from config import (simple_story_writer_url, simple_story_writer_api_key, simple_story_writer_model,
                    image_analysis_url, image_api_key, image_model,
                    deepseek_chat_url, deepseek_api_key, deepseek_vision_model)
import base64
import library_db
import os
from io import BytesIO
from PIL import Image, ImageStat
from concurrent.futures import ThreadPoolExecutor


STORY_DIR = LIBRARY / "stories"
STORY_AUDIT_ENABLED = os.environ.get('BOOK_STORY_AUDIT', '0') != '0'


def _usable_visual_hint(hint: str) -> bool:
    value = hint.strip().strip('。.!！')
    return bool(value and value not in {'空白页', '看不清', '无法判断', '无法确定', '不知道'}
                and not value.startswith(('无法判断画面', '无法确定画面', '看不清画面')))


def _describe_visual_page(image: bytes, *, second_opinion: bool = False) -> str:
    if second_opinion:
        url, key, model = deepseek_chat_url, deepseek_api_key, deepseek_vision_model
        instruction = ('请独立观察这张没有可提取文字的绘本原页。描述实际可见的角色、动作、场景与文字；'
                       '不参考其他模型的答案，不推测前后剧情。无法辨认就明确回答“无法判断”。')
    else:
        url, key, model = image_analysis_url, image_api_key, image_model
        instruction = ('这是一页没有识别出文字的儿童绘本原页。只描述画面实际可见的角色、动作、场景和重要物品；'
                       '不要推测前后剧情。无法辨认就明确回答“无法判断”。')
    response = requests.post(url,
        headers={'Authorization': f'Bearer {key}'},
        json={'model': model, 'max_tokens': 220,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': instruction},
                  {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'
                   + base64.b64encode(image).decode('ascii'),
                   'detail': 'high'}}]}]}, timeout=90)
    response.raise_for_status()
    content = response.json()['choices'][0]['message']['content']
    return content.strip() if isinstance(content, str) else ' '.join(
        part.get('text', '') for part in content if isinstance(part, dict)).strip()


def _merge_visual_descriptions(primary: str, secondary: str) -> tuple[str, list[str]]:
    """Keep supported common facts; surface disagreements without voting them away."""
    response = requests.post(simple_story_writer_url,
        headers={'Authorization': f'Bearer {simple_story_writer_api_key}'},
        json={'model': simple_story_writer_model, 'temperature': 0, 'max_tokens': 360,
              'response_format': {'type': 'json_object'},
              'messages': [{'role': 'system', 'content':
                  '你是绘本画面证据整合员。两份描述来自独立看同一图片的模型，可能都看错。'
                  '只保留两份描述一致或互不矛盾、且明确声称看得见的事实；冲突部分放进 disagreements，'
                  '不得自行裁定或添加新事实。只返回 JSON：'
                  '{"description":"保守的画面描述","disagreements":["冲突点"]}。'},
                  {'role': 'user', 'content': json.dumps({'观察A': primary[:500],
                                                      '观察B': secondary[:500]}, ensure_ascii=False)}]},
        timeout=60)
    response.raise_for_status()
    raw = response.json()['choices'][0]['message']['content'].strip()
    data = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I))
    description = data.get('description', '')
    disagreements = data.get('disagreements', [])
    if not isinstance(description, str) or not isinstance(disagreements, list):
        raise ValueError('画面整合结果格式无效')
    return description.strip(), [str(item)[:160] for item in disagreements[:5]]


def _story_body(page: dict) -> str:
    """Keep the story before publisher exercises and character-study notes."""
    original = page.get('original', '').strip()
    marker = re.search(r'(?m)^\s*(?:阅读指导|汉字源流|读后活动|阅读拓展)\s*[:：]?', original)
    body = original[:marker.start()] if marker else original
    lines = [line for line in body.splitlines()
             if not re.search(r'仅供.*(?:比赛|大赛|参赛|使用)|请勿外传|禁止外传', line)]
    return '\n'.join(lines).strip()


def _is_front_matter(page: dict) -> bool:
    if page['index'] != 0:
        return False
    text = (page.get('original', '') + ' ' + page.get('illustration_hint', '')).strip()
    if not text:
        return False
    has_publishing = any(word in text for word in ('出版社', '出版发行', '内容中心', '书名', '封面'))
    if page['index'] == 0 and has_publishing and re.search(r'出版|系列|分级读物', text):
        return True
    has_narration = bool(re.search(r'[。！？]|[.!?](?:\s|$)', _story_body(page)))
    return has_publishing and not has_narration


def source_pages(slug: str) -> tuple[list[dict], str]:
    path = _book_path(slug)
    # The Hippo PDF has additional front/back matter. The publisher's
    # matching page-by-page transcript is a cleaner source for this text step.
    transcript = LIBRARY / slug / "index.md"
    if transcript.is_file():
        pages, source_kind = _markdown_pages(transcript.parent), "publisher transcript"
    else:
        pages, source_kind = book_pages(slug), "extracted document text"
    if not pages:
        raise ValueError("此书尚无可用文字；请先在导入页完成扫描识别和校对")
    resolved = []
    for page in pages:
        if _is_front_matter(page):
            continue
        if page['original'].strip() or page.get('illustration_hint', '').strip():
            resolved.append(page)
            continue
        if not page.get('image_url'):
            raise ValueError(f"原书第 {page['index'] + 1} 页没有可用文字或画面，请先校对")
        image = page_image(slug, page['index'])
        with Image.open(BytesIO(image)) as picture:
            stats = ImageStat.Stat(picture.convert('RGB'))
        if max(stats.stddev) < 4:
            continue  # Confirmed visually empty, regardless of paper color.
        if image_api_key in {'', 'xxxx'} and deepseek_api_key in {'', 'xxxx'}:
            raise RuntimeError(f"原书第 {page['index'] + 1} 页需要至少一个画面分析模型")
        dual = image_api_key not in {'', 'xxxx'} and deepseek_api_key not in {'', 'xxxx'}
        cache_model = (f'ensemble:{image_model}+{deepseek_vision_model}:v1'
                       if dual else image_model if image_api_key not in {'', 'xxxx'} else deepseek_vision_model)
        cached_hint = library_db.get_source_visual_hint(image, cache_model)
        if cached_hint:
            page['illustration_hint'] = cached_hint
            resolved.append(page)
            continue
        observations = {}
        if dual:
            for name, model in [('火山', image_model), ('DeepSeek', deepseek_vision_model)]:
                prior = library_db.get_source_visual_hint(image, model)
                if prior and _usable_visual_hint(prior):
                    observations[name] = prior
            with ThreadPoolExecutor(max_workers=2) as executor:
                calls = {}
                if '火山' not in observations:
                    calls['火山'] = executor.submit(_describe_visual_page, image)
                if 'DeepSeek' not in observations:
                    calls['DeepSeek'] = executor.submit(_describe_visual_page, image, second_opinion=True)
                for name, future in calls.items():
                    try:
                        answer = future.result()
                        if _usable_visual_hint(answer):
                            observations[name] = answer
                    except (requests.RequestException, KeyError, ValueError, TypeError):
                        pass
        else:
            try:
                name = '火山' if image_api_key not in {'', 'xxxx'} else 'DeepSeek'
                answer = _describe_visual_page(image, second_opinion=name == 'DeepSeek')
                if _usable_visual_hint(answer):
                    observations[name] = answer
            except (requests.RequestException, KeyError, ValueError, TypeError):
                pass
        hint = next(iter(observations.values()), '')
        disagreements = []
        if len(observations) == 2:
            try:
                hint, disagreements = _merge_visual_descriptions(
                    observations['火山'], observations['DeepSeek'])
            except (requests.RequestException, KeyError, ValueError, TypeError):
                hint = ''  # Do not silently select a winner after failed reconciliation.
        if not _usable_visual_hint(hint):
            raise ValueError(f"原书第 {page['index'] + 1} 页无法自动判断内容，请先人工校对")
        page['illustration_hint'] = hint[:500]
        if _is_front_matter(page):
            continue
        page['visual_evidence_models'] = list(observations)
        if disagreements:
            page['visual_disagreements'] = disagreements
        stored_model = (cache_model if len(observations) == 2 else
                        image_model if '火山' in observations else deepseek_vision_model)
        library_db.put_source_visual_hint(image, stored_model, page['illustration_hint'])
        resolved.append(page)
    if not resolved:
        raise ValueError('整本书没有可用内容，请检查 PDF')
    return resolved, source_kind


def _ask_model(system: str, user: str, max_tokens: int = 3500,
               check_cancel=None) -> str:
    if check_cancel:
        check_cancel()
    response = requests.post(
        simple_story_writer_url,
        headers={"Authorization": f"Bearer {simple_story_writer_api_key}", "Content-Type": "application/json"},
        json={"model": simple_story_writer_model, "temperature": 0.2, "max_tokens": max_tokens,
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        timeout=180,
    )
    response.raise_for_status()
    if check_cancel:
        check_cancel()
    return response.json()["choices"][0]["message"]["content"].strip()


def _chunks(pages: list[dict], limit: int = 12000) -> list[list[dict]]:
    groups, group, size = [], [], 0
    for page in pages:
        page_size = len(page["original"]) + len(page.get("illustration_hint", ""))
        if group and size + page_size > limit:
            groups.append(group)
            group, size = [], 0
        group.append(page)
        size += page_size
    if group:
        groups.append(group)
    return groups


def _source_text(pages: list[dict]) -> str:
    return "\n\n".join(
        f"[素材第 {page['index'] + 1} 页]\n文字：{_story_body(page) or '（无文字）'}"
        + (f"\n插画描述：{page['illustration_hint']}" if page.get("illustration_hint") else "")
        for page in pages
    )


def _parse_story(raw: str, valid_pages: set[int], *, one_chapter_per_page: bool = False) -> dict:
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    data = json.loads(clean)
    if not isinstance(data, dict) or not isinstance(data.get("chapters"), list) or not data["chapters"]:
        raise ValueError("模型没有返回章节列表")
    for chapter in data["chapters"]:
        if not isinstance(chapter, dict) or not isinstance(chapter.get("text"), str) or not chapter["text"].strip():
            raise ValueError("模型返回了空章节")
        source_refs = chapter.get("source_pages")
        if not isinstance(source_refs, list) or not source_refs or any(not isinstance(ref, int) or ref not in valid_pages for ref in source_refs):
            raise ValueError("模型返回了无效的原书页码")
    references = [chapter['source_pages'] for chapter in data['chapters']]
    if [number for group in references for number in group] != sorted(valid_pages):
        raise ValueError('故事稿必须按原书顺序覆盖所有页面，不能遗漏或重复')
    if one_chapter_per_page and references != [[number] for number in sorted(valid_pages)]:
        raise ValueError('原页插画模式要求每个原书页单独成章')
    return data


def _audit_story(pages: list[dict], chapters: list[dict], check_cancel=None) -> list[dict]:
    raw = _ask_model(
        'You are a strict source-fidelity editor. Compare each source page with its narration. '
        'Report every omitted concrete action, dialogue, character reaction, cause, or ending, '
        'and every invented fact. Do not flag natural translation differences. '
        'Printed words on a card or background are not character dialogue. '
        'A repeated card inscription may be narrated once in adjacent scenes; do not require it on every page. '
        'Ignore ownership notices, watermarks, and publisher material. '
        'Return only JSON: {"issues":[{"page":integer,"problem":string}]}. '
        'Return an empty issues list only if every page is complete and faithful.',
        _source_text(pages) + '\n\nNARRATION:\n' + json.dumps(chapters, ensure_ascii=False),
        max_tokens=2400, check_cancel=check_cancel,
    )
    clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip(), flags=re.I)
    issues = json.loads(clean).get('issues')
    valid = {page['index'] + 1 for page in pages}
    if not isinstance(issues, list) or any(
        not isinstance(item, dict) or item.get('page') not in valid
        or not isinstance(item.get('problem'), str) for item in issues
    ):
        raise ValueError('故事完整性核对结果无效')
    return issues


def generate_book_story(slug: str, language: str = "简体中文",
                        check_cancel=None, persist: bool = True,
                        one_chapter_per_page: bool = False) -> dict:
    if not language.strip() or len(language) > 50:
        raise ValueError("请提供目标语言")
    if not _configured(simple_story_writer_url):
        raise RuntimeError("尚未配置 SIMPLE_STORY_WRITER_URL，无法生成故事稿")
    pages, source_kind = source_pages(slug)
    source = _source_text(pages)
    system = (
        "You translate and adapt a children's picture book into a complete narration. "
        "Read all supplied source pages in order. "
        "Within each page, identify the ordered visible beats and every change of location before writing the narration. "
        "Name both sides of a location change when the source shows them; do not compress an indoor action and a later outdoor action into one setting. "
        "Make each character's motive and response understandable from the supplied text and images, without adding new facts. "
        "Preserve every concrete action, dialogue, speaker, reaction, cause and the ending. "
        "For visual pages, preserve visible counts, positions, scale and contact between characters or props. "
        "Separate what is visible from what is inferred; do not turn an uncertain image detail into a fact. "
        "Narrate only the story. Do not read publisher credits, reading guidance, character-study notes, "
        "or exercise questions. Never invent dialogue or an action absent from the source. "
        "Include useful illustration descriptions when the page has no printed words or when they clarify the action. "
        "Do not omit any page, summarize away important actions, or invent events. "
        "Return only JSON: {\"title\": string, \"chapters\": "
        "[{\"source_pages\": [integer], \"text\": string}]}. "
        "Across chapters, source_pages must list every supplied page exactly once in ascending order."
    )
    if one_chapter_per_page:
        system += (' Create exactly one chapter for each supplied nonblank story page. '
                   'This preserves the visual beats and locations shown on distinct source pages; '
                   'a chapter may still contain several moments from its own source page. '
                   'Derive the number of chapters from the supplied pages, never from a preset count.')
    if language.lower() in {'英语', '英文', 'english', 'en'}:
        system += (' The finished movie must fit within 180 seconds. '
                   'Use brief, natural English narration, about 380 words across the whole book at most. '
                   'Keep each source page represented and preserve its essential action, dialogue and ending. '
                   'Remove repetitive description before shortening important story events.')
    else:
        system += ' Adjacent source pages may share a chapter only when they form one continuous action and location.'
    user = f"Target language: {language}. Render every page completely in child-friendly language.\n\n{source}"
    valid_pages = {page['index'] + 1 for page in pages}
    result = _parse_story(_ask_model(system, user, max_tokens=max(5000, len(pages) * 350),
                                     check_cancel=check_cancel), valid_pages,
                          one_chapter_per_page=one_chapter_per_page)
    for _ in range(4 if STORY_AUDIT_ENABLED else 0):
        issues = _audit_story(pages, result['chapters'], check_cancel=check_cancel)
        if not issues:
            break
        by_number = {page['index'] + 1: page for page in pages}
        for number in sorted({item['page'] for item in issues}):
            chapter = next(chapter for chapter in result['chapters']
                           if number in chapter['source_pages'])
            problems = [item['problem'] for item in issues if item['page'] == number]
            revised = _ask_model(
                'Rewrite this single picture-book page as a complete, faithful narration. '
                'Include all source actions and dialogue, fix the listed issues, and add no new facts. '
                'Return only the narration text.',
                f'Target language: {language}\nSource:\n{_source_text([by_number[number]])}'
                f'\nCurrent narration: {chapter["text"]}\nIssues: {json.dumps(problems, ensure_ascii=False)}',
                max_tokens=800, check_cancel=check_cancel,
            ).strip()
            if not revised:
                raise ValueError(f'第 {number} 页故事校正为空')
            chapter['text'] = revised
    else:
        if not STORY_AUDIT_ENABLED:
            result['story_audit'] = 'skipped'
        else:
            remaining = _audit_story(pages, result['chapters'], check_cancel=check_cancel)
            if remaining:
                details = '；'.join(f"第 {item['page']} 页：{item['problem'][:100]}"
                                   for item in remaining[:5])
                raise ValueError('故事完整性核对未通过：' + details)
    result.update({
        "book": slug,
        "language": language,
        "source_kind": source_kind,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "source_page_count": len(book_pages(slug)) if source_kind == 'extracted document text' else len(pages),
        "excluded_blank_pages": sorted(set(range(1, len(book_pages(slug)) + 1))
                                       - {page['index'] + 1 for page in pages})
                                if source_kind == 'extracted document text' else [],
        "source_visual_review": [
            {'page': page['index'] + 1, 'models': page.get('visual_evidence_models', []),
             'disagreements': page.get('visual_disagreements', [])}
            for page in pages if page.get('visual_evidence_models')],
        "model": simple_story_writer_model,
        "reviewed": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })
    if check_cancel:
        check_cancel()
    if persist:
        output_dir = STORY_DIR / slug
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"
        (output_dir / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
