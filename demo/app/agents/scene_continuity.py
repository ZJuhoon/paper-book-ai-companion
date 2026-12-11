"""Source-grounded scene states shared by the storyboard and illustration gates."""

import json
import re

from grounded_story import _ask_model


def plan_scene_states(chapters: list[dict], check_cancel=None) -> list[dict]:
    """Describe each page's time, place and visible conditions before directing shots."""
    system = (
        '你是绘本电影的场记和剧本编辑。先通读所有页，再逐页建立场景连续性记录。'
        '原书逐页画面观察是视觉事实，旁白是剧情事实；全书角色设定不是天气或时间事实。'
        '每页记录 story_time（相对上一页：连续、稍后、新的一天、不确定）、'
        'place、visible_weather（晴、雨、阴、不可见、不确定）、lighting、'
        'visual_evidence（必须逐字摘取本页观察中支持天气的短语，没有就留空）、'
        'transition（若时间地点天气改变，写给导演的自然过渡；无证据时不得编造天数或天气）。'
        '故事进入新的时间或地点时，根据本页原图重新判断天气，不能自动沿用前页天气。'
        '同一连续场景的角色、道具、地面状态应承接；明确换日或换地点时允许变化。'
        '只返回 JSON：{"scenes":[{"page":1,"story_time":"连续",'
        '"place":"...","visible_weather":"不可见","lighting":"...",'
        '"visual_evidence":"","transition":"..."}]}。页数和顺序必须与输入完全一致。'
    )
    payload = [{'page': i, 'text': c['text'][:500],
                'visual_observation': c.get('visual_observation', '')[:1700]}
               for i, c in enumerate(chapters, 1)]
    try:
        raw = _ask_model(system, json.dumps(payload, ensure_ascii=False),
                         max_tokens=min(5000, 300 + 350 * len(chapters)),
                         check_cancel=check_cancel)
        data = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip(), flags=re.I))
        scenes = data['scenes']
        if len(scenes) != len(chapters):
            raise ValueError('场景记录页数不符')
        result = []
        for i, (scene, chapter) in enumerate(zip(scenes, chapters), 1):
            if scene.get('page') != i:
                raise ValueError('场景记录页序不符')
            observation = chapter.get('visual_observation', '')
            evidence = str(scene.get('visual_evidence', '')).strip()
            weather = str(scene.get('visible_weather', '不确定')).strip()
            if weather in {'晴朗', '晴天', '晴朗无雨', '阳光明媚'}:
                weather = '晴'
            elif weather in {'下雨', '雨天', '阴雨'}:
                weather = '雨'
            elif weather in {'阴天', '多云'}:
                weather = '阴'
            if weather not in {'晴', '雨', '阴', '不可见', '不确定'}:
                weather = '不确定'
            source_tail = observation
            clear_sky = bool(re.search(r'天空[^。；\n]{0,35}(蓝色|蓝天|晴朗)', source_tail))
            no_rain = ('雨：无' in source_tail or '无雨' in source_tail
                       or '雨/阳光：无雨' in source_tail
                       or '雨/阳光：晴朗' in source_tail
                       or '雨/阳光：阳光' in source_tail
                       or '阳光：可见' in source_tail
                       or bool(re.search(r'天气[^。；\n]{0,20}(晴|阳光可见)', source_tail)))
            visible_rain = ('雨：有' in source_tail or '正在下雨' in source_tail
                            or '可见雨滴' in source_tail)
            if clear_sky and no_rain:
                weather = '晴'
                if not evidence or evidence not in observation:
                    evidence = '原页观察：蓝色天空、无雨'
            elif visible_rain:
                weather = '雨'
                if not evidence or evidence not in observation:
                    evidence = '原页观察：可见下雨'
            elif weather in {'晴', '雨', '阴'} and (not evidence or evidence not in observation):
                weather, evidence = '不确定', ''
            result.append({
                'page': i, 'story_time': str(scene.get('story_time', '不确定'))[:30],
                'place': str(scene.get('place', '不确定'))[:90],
                'visible_weather': weather,
                'lighting': str(scene.get('lighting', '不确定'))[:90],
                'visual_evidence': evidence[:120],
                'transition': str(scene.get('transition', ''))[:150],
            })
        return result
    except Exception as exc:
        if check_cancel:
            check_cancel()
        return [{'page': i, 'story_time': '不确定', 'place': '不确定',
                 'visible_weather': '不确定', 'lighting': '不确定',
                 'visual_evidence': '', 'transition': '',
                 'planning_error': str(exc)[:120]}
                for i in range(1, len(chapters) + 1)]


def scene_instruction(scene: dict) -> str:
    parts = [f"场景位置：{scene['place']}", f"相对上一页的时间：{scene['story_time']}"]
    if scene['visible_weather'] in {'晴', '雨', '阴'}:
        parts.append(f"本页原图可见天气：{scene['visible_weather']}")
    if scene['lighting'] not in {'', '不确定'}:
        parts.append(f"光线：{scene['lighting']}")
    if scene['transition']:
        parts.append(f"过渡：{scene['transition']}")
    parts.append('只按本页原图描绘天气；前页天气不可直接沿用。')
    return '；'.join(parts)
