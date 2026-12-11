"""Creative content agents used by the interactive demo."""

import json
import random
import re
import time
from typing import Callable, Dict, List, Optional

import requests
from tqdm import trange, tqdm

from config import simple_story_writer_api_key, simple_story_writer_model, simple_story_writer_url

from prompt_zh import (
    instruction, question_asker_system, expert_system, dlg_based_writer_system,
    dlg_based_writer_prompt, chapter_writer_system, role_extract_system,
    role_review_system, knowledge_system, baike_prompt, paper_system, paper_prompt,
)


# Agent base

class Gemini3ProAgent:
    def __init__(self,
                 base_url: str,
                 api_key: str,
                 model: str,
                 system_prompt: str = None,
                 track_history: bool = False):
        self.url = base_url
        self.headers = {
            "Authorization": f"Bearer {api_key}",  
            "Content-Type": "application/json"
        }
        self.model = model
        self.system_prompt = system_prompt
        track_history = False
        if self.system_prompt is None:
            self.history = []
        else:
            self.history = [
                {"role": "system", "content": self.system_prompt}
            ]
        self.track_history = track_history
    
    def basic_success_check(self, response):
        if not response or 'choices' not in response:
            print(f"输出不正确：{response}")
            return False
        else:
            return True

    def call(self,
             prompt: str,
             top_p: float = 0.95,
             max_new_token: int = 512,
             temperature: float = 1.0,
             max_try: int = 10,
             success_check_fn: Callable = None
             ):
        
        self.history[0]['content'] = self.history[0]['content']
        self.history.append({
            "role": "user",
            "content": prompt
        })
        success = False
        try_times = 0

        while try_times < max_try:
            payload = json.dumps({
            "model": self.model,
            "temperature": temperature,
            "max_new_tokens": max_new_token,
            "top_p": top_p,
            "stop": ["<|endoftext|>","<|im_end|>"],
            "messages": self.history
            })
            try:

                response = requests.request("POST", self.url, headers=self.headers, data=payload, timeout=90)
                response = response.json()
                
                if success_check_fn is None:
                    success_check_fn = lambda x: True
                if self.basic_success_check(response):
                    response = response['choices'][0]['message']
                    response = json.loads(json.dumps(response,
                                        ensure_ascii=False))
                    # print(f"response: {response}")
                    response = response['content']
                    if success_check_fn(response):
                        self.history.append({
                            "role": "assistant",
                            "content": response
                        })
                        success = True
                        break
                else:
                    try_times += 1
            except Exception as e:
                print(f"发生异常:{e}")
                print(f"response：{response}")
                try_times+=1
        
        if not self.track_history:
            if self.system_prompt is not None:
                self.history = self.history[:1]
            else:
                self.history = []
        
        return response, success


# Story writer

def split_sfx_text(text):
    # 正则表达式匹配 <SFX>...</SFX> 标签对
    pattern = r'(<SFX>)(.*?)(</SFX>)'
    parts = []
    last_end = 0
    
    # 遍历所有匹配的标签
    for match in re.finditer(pattern, text, re.DOTALL):
        start, end = match.span()
        # 提取标签前的普通文本
        if start > last_end:
            normal_text = text[last_end:start].strip()
            if normal_text:
                parts.append((normal_text, 0))
        # 提取标签内的音效文本
        sfx_text = match.group(2).strip()
        if sfx_text:
            parts.append((sfx_text, 1))
        last_end = end
    
    # 提取最后一个标签后的普通文本
    if last_end < len(text):
        normal_text = text[last_end:].strip()
        if normal_text:
            parts.append((normal_text, 0))
    
    return parts

def parse_output(chapter_list):
    response = {}
    for idx, content in enumerate(chapter_list):
        response[str(idx+1)] = split_sfx_text(content)
    return response

def json_parse_outline(outline):
    outline = outline.strip("```json").strip("```")
    try:
        outline = json.loads(outline)
        if not isinstance(outline, dict):
            return False
        if outline.keys() != {"story_title", "story_outline"}:
            return False
        for chapter in outline["story_outline"]:
            if chapter.keys() != {"chapter_title", "chapter_summary"}:
                return False
    except json.decoder.JSONDecodeError:
        return False
    return True

def parse_list(output):
    try:
        pages = eval(output)
        return isinstance(pages, list)
    except Exception:
        return False

class GeminiAIStroyWriter:
    def __init__(self,base_url, api_key,model,temperature=1.0,
                 max_conv_turns=3, num_outline=3, max_new_token=300):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_conv_turns = max_conv_turns
        self.num_outline = num_outline
        self.max_new_token = max_new_token
    
    def generate_outline(self, params):
        # `params`: story setting like 
        # {
        #     "story_title": "xxx",
        #     "main_role": "xxx",
        #     ......
        # }message: 
        asker = Gemini3ProAgent(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                system_prompt=question_asker_system,
                track_history=False)
        
        expert = Gemini3ProAgent(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                system_prompt=expert_system,
                track_history=False)

        dialogue = []
        for turn in trange(self.max_conv_turns):
            dialogue_history = "\n".join(dialogue)
            
            question, success = asker.call(
                f"Story setting: {params}\nDialogue history: \n{dialogue_history}\n",
                temperature=self.temperature
            )
            question = question.strip()
            if question == "Thank you for your help!":
                break
            dialogue.append(f"You: {question}")
            answer, success = expert.call(
                f"Story setting: {params}\nQuestion: \n{question}\nAnswer: ",
                temperature=self.temperature
            )
            answer = answer.strip()
            dialogue.append(f"Expert: {answer}")

        # print("\n".join(dialogue))
        writer = Gemini3ProAgent(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                system_prompt=dlg_based_writer_system,
                track_history=False)
        
        writer_prompt = dlg_based_writer_prompt.format(
            story_setting=params,
            dialogue_history="\n".join(dialogue),
            num_outline=self.num_outline,
            max_new_token = self.max_new_token,
            language=params['language']
        )

        outline, success = writer.call(writer_prompt, success_check_fn=json_parse_outline)
        print(outline)
        outline = json.loads(outline.strip("```json").strip("```"))
        # print(outline).strip("```json").strip("```")
        return outline

    def generate_story_from_outline(self, outline, params):
        chapter_writer = Gemini3ProAgent(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                system_prompt=chapter_writer_system.replace(
                    "{language}", params['language']
                ),
                track_history=False)
        all_pages = []
        for idx, chapter in enumerate(tqdm(outline["story_outline"])):

            chapter_detail, success = chapter_writer.call(
                json.dumps(
                    {
                        "language": params["language"],
                        "knowledge_points": params["knowledge_points"],
                        "completed_story": all_pages,
                        "current_chapter": chapter
                    },
                    ensure_ascii=False
                ),
                success_check_fn=parse_list,
                temperature=self.temperature
            )
            while success is False:
                chapter_detail, success = chapter_writer.call(
                    json.dumps(
                        {
                            "completed_story": all_pages,
                            "current_chapter": chapter
                        },
                        ensure_ascii=False
                    ),
                    seed=random.randint(0, 100000),
                    temperature=self.temperature,
                    success_check_fn=parse_list
                )
            pages = [page.strip() for page in eval(chapter_detail)]
            print(pages)
            all_pages.extend(["".join(pages)])
        # print(all_pages)
        return all_pages

    def call(self, params):
        outline = self.generate_outline(params)
        pages = self.generate_story_from_outline(outline, params)
        return pages


# Knowledge agent

class GeminiAIBaikeGene:
    def __init__(self,base_url, api_key, model="gemini-3-pro", temperature=1.0, max_conv_turns=3, num_outline=4, max_new_token=512):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_conv_turns = max_conv_turns
        self.num_outline = num_outline
        self.max_new_token = max_new_token
    
    def check_language(self,text):
        # 去除空格和换行
        text = text.strip()
        if not text:
            return "中文"

        # 匹配中文字符的正则
        chinese_chars = re.findall(r'[\u4e00-\u9fa5]', text)
        # 匹配英文字母的正则
        english_chars = re.findall(r'[a-zA-Z]', text)

        chinese_count = len(chinese_chars)
        english_count = len(english_chars)

        # 逻辑判断
        if chinese_count > english_count:
            return "中文"  # 中文
        elif english_count > 0:
            return "英文"  # 英文
        else:
            return "中文" # 可能是纯数字或标点
    
    def call(self, params, chapter):
        # `params`: story setting like 
        # {
        #     "story_title": "xxx",
        #     "main_role": "xxx",
        #     ......
        # }message: 

        params['language'] = self.check_language(chapter)
       
        baike_kw_generator = Gemini3ProAgent(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                system_prompt=knowledge_system,
                track_history=False)
        
        baikeKW_prompt = baike_prompt.format(
            story_title=params["story_title"],
            main_role=params["main_role"],
            scene=params["scene"],
            language=params["language"],
            chapter=chapter
        )
       
        # 调用API生成百科知识问答

        outline, success = baike_kw_generator.call(baikeKW_prompt)
        response = outline.strip("```json").strip("```")
        print(f"************* 百科问答 *************: {response}")
        
        return response


# Exercise agent

class GeminiAIPaperGene:
    def __init__(self, base_url: str,
                 api_key: str,
                 model: str,
                 temperature: float = 1.0,
                 max_new_token: int = 512):
        
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_new_token = max_new_token
    def check_language(self, text):
        # 去除空格和换行
        text = text.strip()
        if not text:
            return "中文"

        # 匹配中文字符的正则
        chinese_chars = re.findall(r'[\u4e00-\u9fa5]', text)
        # 匹配英文字母的正则
        english_chars = re.findall(r'[a-zA-Z]', text)

        if len(chinese_chars) > len(english_chars):
            return "中文"  # 中文
        elif len(english_chars) > len(chinese_chars):
            return "英文"  # 英文
        else:
            return "中文" # 可能是纯数字或标点
    
    def call(self, params):
        # `params`: story setting like 
        # {
        #     "story_title": "xxx",
        #     "main_role": "xxx",
        #     ......
        # }message: 
       
        baike_paper_generator = Gemini3ProAgent(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                system_prompt=paper_system,
                track_history=False)
        
        # print(f"paper_prompt: {paper_prompt}")

        # 确保baike_qas和user_querys是字符串格式（用于格式化prompt）
        baike_qas_str = json.dumps(params["baike_qas"], ensure_ascii=False) if isinstance(params["baike_qas"], (list, dict)) else str(params["baike_qas"])
        user_querys_str = json.dumps(params["user_querys"], ensure_ascii=False) if isinstance(params["user_querys"], (list, dict)) else str(params["user_querys"])
        
        final_prompt = paper_prompt.format(
            language=self.check_language(params["story"]),
            sotry=params["story"],
            baike_qas=baike_qas_str,
            user_querys=user_querys_str
        )
       
        # 调用API生成百科知识问答

        outline, success = baike_paper_generator.call(final_prompt)
        
        # 确保outline是字符串类型
        if not isinstance(outline, str):
            # 如果outline不是字符串，尝试转换为字符串
            if isinstance(outline, dict):
                # 如果是字典，直接返回JSON字符串
                response = json.dumps(outline, ensure_ascii=False)
            else:
                # 其他类型，转换为字符串
                response = str(outline)
        else:
            # 如果是字符串，去除可能的markdown代码块标记
            response = outline.strip("```json").strip("```").strip()
        
        return response


# Simple story writer

def simple_split_sfx_text(text):
    # 正则表达式匹配 <SFX>...</SFX> 标签对
    pattern = r'(<SFX>)(.*?)(</SFX>)'
    parts = []
    last_end = 0
    
    # 遍历所有匹配的标签
    for match in re.finditer(pattern, text, re.DOTALL):
        start, end = match.span()
        # 提取标签前的普通文本
        if start > last_end:
            normal_text = text[last_end:start].strip()
            if normal_text:
                parts.append((normal_text, 0))
        # 提取标签内的音效文本
        sfx_text = match.group(2).strip()
        if sfx_text:
            parts.append((sfx_text, 1))
        last_end = end
    
    # 提取最后一个标签后的普通文本
    if last_end < len(text):
        normal_text = text[last_end:].strip()
        if normal_text:
            parts.append((normal_text, 0))
    
    return parts

def parse_simple_output(chapter_list):
    response = {}
    for idx,content in enumerate(chapter_list):
        response[str(idx+1)] = simple_split_sfx_text(content)
    return response

class OpenAIStoryWriter:
    """故事生成器"""
    def __init__(self, base_url, api_key, model):
        self.url = base_url 
        self.headers = {
            "Authorization": f"Bearer {api_key}",  
            "Content-Type": "application/json"
        }
        self.model = model
        
    def call(self, params):
        story_topic = params.get("story_topic", "默认主题")
        main_role = params.get("main_role", "某人")
        scene = params.get("scene", "某个地方")
        knowledge_points = params.get("knowledge_points", "")
        language = params.get("language", "中文")
        
        system_prompt = """角色设定：你是一位专业的儿童故事书作家，专注创作 3-11 岁睡前故事。作品需逻辑严谨、情感温暖，且嵌入沉浸式音效描述，适配儿童睡前阅读的舒缓氛围。
                        ## 任务准则：
                            ### 叙述风格：采用纯叙述体，聚焦情节推进与环境描写。禁止出现任何角色对话（如 “XX 说：……” 句式），禁止任何形式的读者互动（如 “你知道吗？”“接下来会发生什么呢？”）。
                            ### 篇章逻辑：故事需具备完整的起承转合，章节间环环相扣、逻辑自洽，所有情节均服务于一个核心主题（如诚实、勇敢、分享、友善等）。
                            ### 篇章与字数限制：篇章数量严格控制在3章以内；单篇章字数限定 50-70 字；篇章之间用 两个换行符（\n\n） 分隔，无需添加篇章标题。
                        ## 核心音效（SFX）强制规则
                            ### 触发条件：文中出现动作、自然现象、动物叫声的描述后，必须紧跟 <SFX></SFX> 标签对，无例外。
                            ### 标签内容要求：标签内必须是前置描述内容的专属音效，格式为 具体音效描述：拟声词，确保音效与前文强关联，不脱离情节。
                            ### 嵌入规范：音效标签需无缝嵌入正文，不可独立成段；示例：小松鼠拖着松果钻进树洞<SFX>爪子扒拉树皮的声音：窸窸窣窣</SFX>。
                        ## 情感与价值导向
                            调性要求：故事基调必须温暖、愉快、充满关怀，避免紧张、惊悚、悲伤情节，符合睡前阅读的放松需求。
                            教育意义：潜移默化传递积极价值观或行为准则，价值观需自然融入情节，不生硬说教。
                            输出要求：文字简洁明快，符合儿童语言理解能力；情节连贯紧凑，无冗余修饰；音效标签精准匹配前文内容，助力沉浸式阅读体验。"""
        if knowledge_points:
            prompt = f"请生成一个以{story_topic}为主题，主要角色是{main_role}，场景设定在{scene}的充满教育意义的故事，需要包含具体的知识点：{knowledge_points}，语言类型是{language}"
        else:
            prompt = f"请生成一个以{story_topic}为主题，主要角色是{main_role}，场景设定在{scene}的充满教育意义的故事。语言类型是{language}"
        
        payload = json.dumps({
            "model": self.model,
            "temperature": 0.8,
            "stop": ["<|endoftext|>","<|im_end|>", "<|im_start|>"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                ]}
            ]
        })
        
        try:
            response = requests.request("POST", self.url, headers=self.headers, data=payload, timeout=300)
            print(f"故事生成 API 状态码: {response.status_code}")
            
            response_json = response.json()
            
            # 检查响应中是否有错误
            if 'error' in response_json:
                error_msg = response_json['error']
                raise Exception(f"API 错误: {error_msg}")
            
            # 检查是否有 choices 字段
            if 'choices' not in response_json:
                raise Exception(f"API 响应格式错误，缺少 'choices' 字段")
            
            # 提取故事内容
            message = response_json['choices'][0]['message']
            story = message['content']
            pages = story.split("\n\n")
            
            print(f"\n📖 故事生成成功:")
            print(f"   总长度: {len(story)} 字符")
            print(f"   分段数: {len(pages)} 段")
            for i, page in enumerate(pages, 1):
                page_preview = page.strip()[:30] if page.strip() else "(空)"
                print(f"   第{i}段: {page_preview}... ({len(page.strip())}字)")
            print()
            
            return {
                'success': True,
                'content': story,
                'pages': pages
            }
        except Exception as e:
            print(f"故事生成错误: {str(e)}")
            raise

# Text question answering

class QAAssistant:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.url = base_url 
        self.headers = {
            "Authorization": f"Bearer {api_key}",  
            "Content-Type": "application/json"
        }
        self.model = model

    
    def check_language(self, text):
        # 去除空格和换行
        text = text.strip()
        if not text:
            return "中文"

        # 匹配中文字符的正则
        chinese_chars = re.findall(r'[\u4e00-\u9fa5]', text)
        # 匹配英文字母的正则
        english_chars = re.findall(r'[a-zA-Z]', text)

        chinese_count = len(chinese_chars)
        english_count = len(english_chars)

        # 逻辑判断
        if chinese_count > english_count:
            return "中文"  # 中文
        elif english_count > 0:
            return "英文"  # 英文
        else:
            return "中文" # 可能是纯数字或标点
    
    def call(self, question, max_length=30):
        system_prompt = """你是一个友好的故事小助手，专门为小朋友服务。你需要：
                    1. 用简单易懂、活泼有趣的语言回答问题
                    2. 回答要简短，适合语音播放
                    3. 如果小朋友想继续听故事，告诉他们说"继续播放"
                    4. 保持温暖、鼓励的语气
                    5. 回答问题时，要注意用户问题的语言类型，中文问题用中文回答，英文问题用英文回答"""
        
        prompt = f"{question}\n\n请用简洁、温暖的{self.check_language(question)}语言回答，控制在{max_length}字以内。"
        
        payload = json.dumps({
            "model": self.model,
            "temperature": 0.8,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        })
        
        response = requests.post(self.url, headers=self.headers, data=payload, timeout=30)
        result = response.json()
        content = result['choices'][0]['message']['content']
        return content

# Original story creation

def create_story(topic: str, role: str, scene: str, knowledge: str = '',
                 language: str = '简体中文', check_cancel=None) -> dict:
    for label, value, limit in [('故事主题', topic, 100), ('主要角色', role, 100),
                                ('场景设定', scene, 100), ('知识点', knowledge, 300)]:
        if not isinstance(value, str) or len(value) > limit or (label != '知识点' and not value.strip()):
            raise ValueError(f'请正确填写{label}')
    if language not in {'简体中文', '繁體中文', '英语', '日语', '西班牙语'}:
        raise ValueError('不支持此语言')
    if simple_story_writer_api_key in {'', 'xxxx'}:
        raise RuntimeError('尚未配置故事生成 API')
    if check_cancel:
        check_cancel()
    system = (
        '你是儿童绘本作家。根据用户设定原创一个完整、有起因发展和结局的儿童故事，适合 4–8 岁。'
        '写 6 个连续页面，每页 1–3 句，角色、场景和行动前后连贯，语言温暖、具体。'
        '知识点自然融入情节，不要说教。每页文字要足够描述可绘制的场景。'
        '只返回 JSON：{"title":"书名","chapters":['
        '{"source_pages":[1],"text":"第一页内容"},…至第六页]}。'
        'source_pages 必须依次为 [1] 到 [6]。'
    )
    user = json.dumps({'topic': topic, 'main_role': role, 'scene': scene,
                       'knowledge_points': knowledge, 'language': language}, ensure_ascii=False)
    response = requests.post(simple_story_writer_url,
        headers={'Authorization': f'Bearer {simple_story_writer_api_key}'},
        json={'model': simple_story_writer_model, 'temperature': 0.7,
              'response_format': {'type': 'json_object'},
              'messages': [{'role': 'system', 'content': system},
                           {'role': 'user', 'content': user}]}, timeout=120)
    response.raise_for_status()
    if check_cancel:
        check_cancel()
    raw = response.json()['choices'][0]['message']['content'].strip()
    data = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I))
    chapters = data.get('chapters') if isinstance(data, dict) else None
    if not isinstance(data, dict) or not isinstance(data.get('title'), str) or not data['title'].strip() or not isinstance(chapters, list) or len(chapters) != 6:
        raise ValueError('故事模型未返回完整的六页故事')
    for index, chapter in enumerate(chapters, 1):
        if not isinstance(chapter, dict) or chapter.get('source_pages') != [index] or not isinstance(chapter.get('text'), str) or not chapter['text'].strip():
            raise ValueError('故事模型返回的页码或内容不完整')
    return {'title': data['title'].strip()[:100], 'chapters': chapters,
            'language': language, 'source_kind': 'original creation'}
