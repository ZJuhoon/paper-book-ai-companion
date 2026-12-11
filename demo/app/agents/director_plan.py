"""Plan a complete picture-book movie before generating individual shots."""

from __future__ import annotations

import json
import math
import re

from grounded_story import _ask_model


FRAMINGS = {'wide', 'medium', 'close'}


def _split_text(text: str) -> tuple[str, str]:
    text = text.strip()
    middle = len(text) // 2
    choices = [i + 1 for i, char in enumerate(text)
               if char in '，,。！？!?；;' and len(text) // 4 <= i <= len(text) * 3 // 4]
    cut = min(choices, key=lambda value: abs(value - middle)) if choices else middle
    return text[:cut].strip() or text, text[cut:].strip() or text


def _fallback(chapters: list[dict]) -> list[dict]:
    extra = len(chapters) // 3
    expanded = {index for index, _ in sorted(
        enumerate(chapters, 1), key=lambda item: len(item[1]['text']),
        reverse=True)[:extra]}
    shots = []
    for page, chapter in enumerate(chapters, 1):
        text = chapter['text'].strip()
        if page in expanded:
            parts = _split_text(text)
        else:
            parts = [text]
        for number, beat in enumerate(parts, 1):
            shots.append({'page': page, 'number': number, 'beat': beat.strip() or text,
                          'framing': 'wide' if number == 1 else 'medium',
                          'motion': '缓慢平稳地跟随角色动作', 'weight': 1})
    return shots


def _validate(raw: object, chapters: list[dict]) -> list[dict]:
    if not isinstance(raw, dict) or not isinstance(raw.get('shots'), list):
        raise ValueError('镜头计划缺少 shots 列表')
    shots = raw['shots']
    count = len(chapters)
    if len(shots) < count or len(shots) > count * 5:
        raise ValueError('镜头数量超出预算')
    result, per_page = [], {page: 0 for page in range(1, count + 1)}
    for item in shots:
        if not isinstance(item, dict):
            raise ValueError('镜头格式无效')
        page = item.get('page')
        if type(page) is not int or page not in per_page:
            raise ValueError('镜头页码无效')
        if result and page < result[-1]['page']:
            raise ValueError('镜头顺序与原书不一致')
        per_page[page] += 1
        if per_page[page] > 5:
            raise ValueError('单页超过五个镜头')
        beat = item.get('beat')
        framing = item.get('framing')
        motion = item.get('motion')
        weight = item.get('weight', 1)
        if (not isinstance(beat, str) or not beat.strip() or len(beat) > 160
                or framing not in FRAMINGS or not isinstance(motion, str)
                or not motion.strip() or len(motion) > 100
                or type(weight) not in (int, float) or not math.isfinite(weight)
                or not 0.5 <= weight <= 3):
            raise ValueError('镜头描述或时长权重无效')
        result.append({'page': page, 'number': per_page[page], 'beat': beat.strip(),
                       'framing': framing, 'motion': motion.strip(),
                       'weight': round(float(weight), 2),
                       'scene_change': item.get('scene_change') is True,
                       'image_prompt': _optional_prompt(item, 'image_prompt', 500),
                       'video_prompt': _optional_prompt(item, 'video_prompt', 300)})
    if any(value == 0 for value in per_page.values()):
        raise ValueError('镜头计划遗漏原书页')
    return result


def _optional_prompt(item: dict, key: str, limit: int) -> str:
    value = item.get(key, '')
    if value is None:
        return ''
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f'{key} 格式无效')
    return value.strip()


def _normalize(shots: list[dict], chapters: list[dict]) -> tuple[list[dict], str | None]:
    """Keep the director's valid scene beats instead of imposing a fixed shot count."""
    return shots, None
    target_extras = len(chapters) // 3
    first = {shot['page']: shot for shot in shots if shot['number'] == 1}
    second = {shot['page']: shot for shot in shots if shot['number'] == 2}
    if len(second) == target_extras:
        return shots, None
    ranked = sorted(range(1, len(chapters) + 1),
                    key=lambda page: len(chapters[page - 1]['text']), reverse=True)
    selected = set(sorted(second, key=lambda page: len(chapters[page - 1]['text']),
                          reverse=True)[:target_extras])
    for page in ranked:
        if len(selected) >= target_extras:
            break
        if page not in selected:
            selected.add(page)
            if page not in second:
                text = chapters[page - 1]['text'].strip()
                opening, closing = _split_text(text)
                first[page] = {**first[page], 'beat': opening}
                second[page] = {'page': page, 'number': 2, 'beat': closing,
                                'framing': 'medium', 'motion': '平稳跟随故事动作',
                                'weight': 1.0,
                                'image_prompt': (first[page].get('image_prompt', '') +
                                                 f'；本镜头重点：{closing}')[:500],
                                'video_prompt': (first[page].get('video_prompt', '') +
                                                 f'；围绕这个动作缓慢展开：{closing}')[:300]}
    normalized = []
    for page in range(1, len(chapters) + 1):
        normalized.append(first[page])
        if page in selected:
            normalized.append(second[page])
    return normalized, f'镜头数从 {len(shots)} 调整为 {len(normalized)}'


def _scene_requirements(chapters: list[dict], check_cancel=None) -> dict[int, list[dict]]:
    """Ask the story model which distinct visual moments each source page needs."""
    system = (
        '你是绘本场景整理员。阅读每页旁白和原页画面观察，列出必须分别呈现的视觉节拍。'
        '地点变化必须拆成不同节拍；同地点内一个画面无法同时表达的先后关键动作也拆开。'
        '不要把不同地点合成左右拼图。每页 1 到 3 个节拍；只依据输入，不补写情节。'
        '只返回 JSON：{"pages":[{"page":1,"beats":[{"location":"地点","action":"可见动作"}]}]}。'
    )
    user = json.dumps([{'page': i, 'text': c['text'],
                        'visual_observation': c.get('visual_observation', '')[:1800]}
                       for i, c in enumerate(chapters, 1)], ensure_ascii=False)
    answer = _ask_model(system, user, max_tokens=min(7000, 400 * len(chapters)),
                        check_cancel=check_cancel)
    clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
    raw = json.loads(clean)
    pages = raw.get('pages') if isinstance(raw, dict) else None
    if not isinstance(pages, list) or len(pages) != len(chapters):
        raise ValueError('场景节拍清单不完整')
    result = {}
    for entry in pages:
        page, beats = entry.get('page'), entry.get('beats')
        if type(page) is not int or page in result or not 1 <= page <= len(chapters):
            raise ValueError('场景节拍页码无效')
        if not isinstance(beats, list) or not 1 <= len(beats) <= 5:
            raise ValueError('场景节拍数量无效')
        if any(not isinstance(beat, dict) or not isinstance(beat.get('location'), str)
               or not isinstance(beat.get('action'), str) for beat in beats):
            raise ValueError('场景节拍内容无效')
        result[page] = beats
    return result


def plan_story(story: dict, visual_brief: str, check_cancel=None) -> dict:
    """Return a validated global shot list; retain an explicit fallback decision."""
    chapters = story['chapters']
    if not chapters:
        raise ValueError('故事稿没有章节')
    if len(chapters) < 3:
        return {'source': 'deterministic', 'shots': _fallback(chapters)}
    system = (
        '先把每页当作剧本场景：核对时间推进、地点、窗外天气、光线和道具状态。'
        '逐页 scene_state 是原图证据约束；若前后页换日或换地点，要让画面过渡自然。'
        '全书角色设定只管稳定外貌，不能把某页天气复制到没有证据的后续场景。'
        'image_prompt 和 video_prompt 都必须遵守本页 scene_state；天气不确定时不添加雨、阳光等细节。'
        '你是儿童绘本整片导演。先通读完整故事，再按原书页序规划镜头。'
        '每页至少一个、最多五个镜头；镜头数量由本页可见的关键动作和地点决定，不凑固定数量。'
        '同一原页如果先后发生在不同地点，必须用不同镜头分别呈现，不得把后一个地点的动作留在前一地点。'
        '第二镜头若地点、时间或主要画面状态不同，scene_change 必须为 true，此时需要独立首帧；否则为 false，延续前一镜头末帧。'
        '每个镜头先理解上一镜头已发生的事，再写本镜头可见动作和结束时状态；下一镜头不得回退到更早状态。'
        '重点页可用远景建立环境，再用中景或近景呈现动作；平静页保持一个镜头。'
        '不能新增原书没有的人物、动作或道具。只输出 JSON：'
        '先从全文故事和原页视觉观察确定全书出现过的角色名单。每个镜头只使用这份名单中的角色；某角色虽未出现在当前原页，但在全书确有依据且本镜头情节需要时可以出现。严禁凭空增加新的人物或拟人角色。'
        '每个 beat 只写本镜头可见的一个主要动作，motion 只写该动作如何从单幅首帧自然展开，避免同时要求多个角色做不同动作。'
        '你还要为每个镜头写 image_prompt 和 video_prompt。image_prompt 给插画模型，具体写清角色数量与身份、服饰、关键道具、位置关系、可见动作、场景和景别；只采用故事与视觉观察已有事实。'
        '逐页 visual_observation 是视觉模型从 PDF 原图提取的证据，比对故事补足人物和道具细节；不要把“不确定”改写为确定事实。'
        '特别核对谁持有或叼着关键道具、人物数量和身份，以及连续两幅画的先后；需要合成单幅时选择最能表达本页情节的时刻。'
        'video_prompt 给首帧视频模型，先写主体动作的起点、过程和终点，再写必要的轻微运镜及保持角色画风和物体关系的要求。不能只写镜头推近而没有主体动作。两个提示词都不能添加故事外的人物、文字或道具。'
        '{"shots":[{"page":1,"beat":"本镜头要呈现的具体情节",'
        '"framing":"wide|medium|close","motion":"平缓运镜与角色动作",'
        '"scene_change":false,"image_prompt":"本镜头具体画面","video_prompt":"从首帧展开的具体动作",'
        '"weight":1}]}。weight 在 0.5 到 3 之间，代表同页旁白时间份额。'
    )
    user = json.dumps({'visual_brief': visual_brief[:300],
                       'chapters': [{'page': index, 'text': item['text'],
                                     'visual_observation': item.get('visual_observation', '')[:2500],
                                     'scene_state': item.get('scene_state', {})}
                                    for index, item in enumerate(chapters, 1)]},
                      ensure_ascii=False)
    requirements = _scene_requirements(chapters, check_cancel)
    user += '\n必须覆盖的逐页视觉节拍：' + json.dumps(requirements, ensure_ascii=False)
    issue = ''
    for _ in range(3):
        try:
            answer = _ask_model(system, user + (f'\nPrevious format error: {issue}' if issue else ''),
                                max_tokens=min(12000, 800 + 750 * len(chapters)),
                                check_cancel=check_cancel)
            clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
            shots = _validate(json.loads(clean), chapters)
            for page, beats in requirements.items():
                if sum(shot['page'] == page for shot in shots) < len(beats):
                    raise ValueError(f'第 {page} 页需要 {len(beats)} 个独立视觉节拍')
            return {'source': 'director_model', 'shots': shots,
                    'scene_requirements': requirements}
        except Exception as exc:
            if check_cancel:
                check_cancel()
            issue = str(exc)[:200]
    return {'source': 'deterministic_fallback', 'reason': issue,
            'shots': _fallback(chapters)}


def revise_shot(shot: dict, page_text: str, issues: list[str],
                check_cancel=None) -> dict:
    """Let the director repair only a rejected video shot's motion instruction."""
    if not issues:
        return shot


    system = (
        '你是儿童绘本分镜导演。根据视频审查指出的可见问题，只修改镜头动作和运镜，'
        '不修改原书情节、角色、景别或镜头时长。动作应缓慢、具体、可由单幅首帧生成。'
        '只返回 JSON：{"motion":"修改后的动作和运镜","video_prompt":"修正后的完整视频提示词"}。'
    )
    user = json.dumps({'page_text': page_text[:350], 'beat': shot['beat'],
                       'framing': shot['framing'], 'motion': shot['motion'],
                       'video_prompt': shot.get('video_prompt', ''),
                       'issues': issues[:3]}, ensure_ascii=False)
    try:
        answer = _ask_model(system, user, max_tokens=180, check_cancel=check_cancel)
        clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
        motion = json.loads(clean).get('motion')
        if not isinstance(motion, str) or not 2 <= len(motion.strip()) <= 100:
            return shot
        prompt = _optional_prompt(json.loads(clean), 'video_prompt', 300)
        return {**shot, 'motion': motion.strip(),
                'video_prompt': prompt or shot.get('video_prompt', '')}
    except Exception:
        if check_cancel:
            check_cancel()
        return shot


def revise_image_prompt(prompt: str, page_text: str, visual_observation: str,
                        issues: list[str], check_cancel=None) -> str:
    """Rewrite one rejected image instruction without changing source facts."""
    if not issues:
        return prompt


    system = (
        '你是儿童绘本的画面导演。根据画面复核问题，重写给插画模型的具体提示词。'
        '保留原书人物、道具、动作和位置关系；不要添加原书没有的事实。'
        '说明应修改的可见细节，保持与全书一致的柔和手绘水彩风格。'
        '只返回 JSON：{"image_prompt":"修订后的完整画面提示词"}。'
    )
    user = json.dumps({'page_text': page_text[:350],
                       'visual_observation': visual_observation[:2500],
                       'image_prompt': prompt[:500], 'issues': issues[:3]},
                      ensure_ascii=False)
    try:
        answer = _ask_model(system, user, max_tokens=500, check_cancel=check_cancel)
        clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
        revised = _optional_prompt(json.loads(clean), 'image_prompt', 500)
        return revised or prompt
    except Exception:
        if check_cancel:
            check_cancel()
        return prompt


def refine_image_prompt(prompt: str, page_text: str,
                        visual_observation: str, check_cancel=None,
                        visual_brief: str = '') -> str:
    """Check a director draft against a source page before paying for an image."""
    system = (
        '你是绘本画面导演的独立审稿人。依据故事和 PDF 原图的视觉观察，'
        '把草稿改成一幅可画的、具体且准确的画面提示词。'
        '若原页含多幅画，依据本页故事、分镜目标和视觉观察选择与当前动作相符的画面；'
        '不能把不同时间或地点独有的人物、道具混在同一画面。'
        '人物性别、服饰和动物形态以全书角色设定及原图观察为准。'
        '不要把同一件可移动道具同时画在两处；道具由谁持有、携带或放下必须明确。'
        '只保留证据支持的人物、衣着、道具和场景，不添加猜测。'
        '只返回 JSON：{"image_prompt":"核对后的完整提示词"}。'
    )
    user = json.dumps({'page_text': page_text[:350],
                       'visual_observation': visual_observation[:2500],
                       'visual_brief': visual_brief[:300],
                       'draft': prompt[:500]}, ensure_ascii=False)
    try:
        answer = _ask_model(system, user, max_tokens=450, check_cancel=check_cancel)
        clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
        revised = _optional_prompt(json.loads(clean), 'image_prompt', 500)
        return revised or prompt
    except Exception:
        if check_cancel:
            check_cancel()
        return prompt


def refine_video_prompt(draft: str, image_prompt: str, page_text: str,
                        visual_observation: str, check_cancel=None) -> str:
    """Keep a motion instruction aligned with the final approved still frame."""
    system = (
        '你是儿童绘本的动画导演。静态首帧已经确定，写一条 4 到 5 秒短动画提示词。'
        '只让首帧中可见的人物和道具做一个自然、具体的动作，保留脸型、服装、道具数量和手绘画风。'
        '优先服务本页故事的关键动作；不要让角色改去做另一件事，不要凭空增加文字或物件。'
        '只返回 JSON：{"video_prompt":"从首帧展开的动作与运镜"}。'
    )
    user = json.dumps({'page_text': page_text[:350],
                       'approved_image_prompt': image_prompt[:500],
                       'visual_observation': visual_observation[:1000],
                       'draft_video_prompt': draft[:300]}, ensure_ascii=False)
    try:
        answer = _ask_model(system, user, max_tokens=300, check_cancel=check_cancel)
        clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
        revised = _optional_prompt(json.loads(clean), 'video_prompt', 300)
        return revised or draft
    except Exception:
        if check_cancel:
            check_cancel()
        return draft


def plan_motion_segments(page_text: str, visual_brief: str,
                         durations: list[int], issue: str = '') -> list[str]:
    """Write consecutive short video prompts after narration duration is known."""
    if not durations or any(not 4 <= value <= 15 for value in durations):
        raise ValueError('视频分段时长无效')
    system = (
        '你是儿童绘本动画导演。首帧事实观察是视觉真相，优先级高于故事文字；根据这张已批准的首帧编排连续短动画。'
        '只允许首帧可见的角色、道具和场景，不要按故事文字臆造首帧不存在的人物或房间。'
        '每段只写一个主动作，下一段必须从上一段真实结尾画面继续，空间位置、人物和道具不跳变。'
        '优先写主体、明确动作、场景关系、固定镜头和手绘风格；具体说明物体如何移动。'
        '可数的硬质部件各自保持独立，不融合、不穿透、不凭空增减；堆叠结构倒塌时先失去支撑，再受重力向下落地并停住，不能整体悬空或碎片向上飘。'
        '首帧已有完整搭好的结构时，不安排往占用的顶部继续放置；让角色指着、数着或欣赏结构，结构始终保持原样。'
        '不要求同时完成多个复杂动作，不加入故事外角色和物品，不生成画中文字。'
        '镜头全程固定，不要推拉、横移、摇摄、变焦、抖动或闪切；用角色和故事物体本身的运动表现情节。'
        '只返回 JSON：{"segments":[{"prompt":"具体动作和约束"}]}，数量必须与要求段数相同。'
    )
    user = json.dumps({'story': page_text[:500], 'approved_first_frame': visual_brief[:500],
                       'durations_seconds': durations, 'feedback_to_fix': issue[:350]},
                      ensure_ascii=False)
    try:
        answer = _ask_model(system, user, max_tokens=350 * len(durations) + 300)
        clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
        segments = json.loads(clean)['segments']
        if not isinstance(segments, list) or len(segments) != len(durations):
            raise ValueError('导演视频分段数量无效')
        prompts = [_optional_prompt(item, 'prompt', 350) for item in segments]
        if any(not value for value in prompts):
            raise ValueError('导演视频提示词为空')
        return prompts
    except Exception:
        return [f'从当前首帧自然延续本页故事动作，保持角色、道具数量和位置关系；{page_text[:160]}'
                for _ in durations]


def revise_motion_prompt(prompt: str, page_text: str, first_frame_facts: str,
                         issues: list[str]) -> str:
    """Rewrite a failed motion prompt using visible continuity evidence."""
    system = (
        '你是儿童绘本动画导演。质检指出一段视频里有具体的物体运动或前后状态错误。'
        '保留真实首帧中的角色、道具、颜色、形状和位置，重新设计更简单的单一动作。'
        '硬物不得融合、穿透、凭空变形；已倒塌或已放下的物体不能无故恢复。'
        '如果复杂动作反复失败，缩小动作范围，让人物表情或姿态自然变化，固定镜头。'
        '只返回 JSON：{"prompt":"能直接交给图生视频模型的具体动作提示词"}。'
    )
    user = json.dumps({'original_prompt': prompt[:400], 'story': page_text[:350],
                       'visible_first_frame': first_frame_facts[:650],
                       'visible_failures': [str(x)[:180] for x in issues[:4]]},
                      ensure_ascii=False)
    try:
        answer = _ask_model(system, user, max_tokens=450)
        clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', answer.strip(), flags=re.I)
        return _optional_prompt(json.loads(clean), 'prompt', 350) or prompt
    except Exception:
        return prompt
