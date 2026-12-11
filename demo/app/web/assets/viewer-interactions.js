/* Generic interactions for generated books. No competition script data belongs here. */
(() => {
  const movie = document.getElementById('movie');
  const askForm = document.getElementById('askForm');
  if (!movie || !askForm) return;
  const parts = location.pathname.split('/');
  if (parts.length < 5) return;
  const base = `/api/read-book/${encodeURIComponent(parts[3])}/${encodeURIComponent(parts[4])}`;
  const movieTime = seconds => { const value = Math.max(0, Math.floor(Number(seconds) || 0)); return `${Math.floor(value / 60)}分${String(value % 60).padStart(2, '0')}秒`; };
  const form = document.createElement('form');
  form.className = 'scene-finder';
  form.innerHTML = '<label for="sceneDescription">找画面</label><input id="sceneDescription" type="search" maxlength="300" placeholder="描述想看的画面" required><button type="submit">定位并暂停</button><p role="status" class="scene-status"></p>';
  const style = document.createElement('style');
  style.textContent = '.scene-finder{width:100%;display:flex;flex-wrap:wrap;align-items:center;gap:9px;padding:12px 16px;border:2px solid #c9e2d8;border-radius:16px;background:#fffef9}.scene-finder label{font-weight:700;color:#245d52}.scene-finder input{flex:1;min-width:180px;padding:9px;border:1px solid #bfd8ce;border-radius:9px;font:inherit}.scene-finder button{border:0;border-radius:9px;padding:9px 13px;background:#268878;color:white;font-weight:700}.scene-status{width:100%;margin:0;color:#315447;font-size:14px}';
  document.head.append(style);
  askForm.closest('.movie-ask').before(form);
  const frame = movie.closest('.movie-frame');
  // Older finished books keep their original HTML. Enhance the served view in memory.
  const movieHanzi = document.getElementById('movieHanzi') || document.createElement('div');
  movieHanzi.id = 'movieHanzi';
  frame.after(movieHanzi);
  const readingPages = [...document.querySelectorAll('.slide')];
  const hanziByPage = new Map();
  const bookRedTerms = new Set();
  for (const [index, slide] of readingPages.entries()) {
    const page = Number(slide.dataset.storyPage || index + 1);
    const image = slide.querySelector('.hanzi-panel img');
    if (image && !hanziByPage.has(page)) hanziByPage.set(page, image.getAttribute('src'));
    const terms = [...slide.querySelectorAll('.page-text .source-red')].map(node => node.textContent).filter(Boolean);
    terms.forEach(term => bookRedTerms.add(term));
  }
  let pageTimings = [];
  fetch(`${location.pathname.replace(/\/index\.html$/, '')}/manifest.json`)
    .then(response => response.ok ? response.json() : null)
    .then(data => {
      pageTimings = data?.movie?.page_timings || [];
      for (const page of data?.pages || []) {
        const terms = (page.source_red_terms || []).filter(term => typeof term === 'string' && term);
        terms.forEach(term => bookRedTerms.add(term));
      }
      updateMoviePresentation();
    })
    .catch(() => {});
  const subtitleBox = document.getElementById('movieSubtitles');
  const currentPage = () => {
    for (let i = pageTimings.length - 1; i >= 0; i--) if (movie.currentTime >= pageTimings[i].start) return pageTimings[i].page;
    return pageTimings[0]?.page;
  };
  function updateMoviePresentation() {
    const page = currentPage();
    const image = hanziByPage.get(page);
    if (image) {
      if (movieHanzi.dataset.image !== image) {
        movieHanzi.replaceChildren();
        const panel = document.createElement('div'); panel.className = 'hanzi-panel';
        const label = document.createElement('span'); label.className = 'hanzi-label'; label.textContent = '汉字源流';
        const picture = document.createElement('img'); picture.className = 'hanzi-strip'; picture.alt = '本页原书汉字字形演变卡片'; picture.src = image;
        panel.append(label, picture); movieHanzi.append(panel); movieHanzi.dataset.image = image;
      }
    } else { movieHanzi.replaceChildren(); delete movieHanzi.dataset.image; }
    const cues = movie.textTracks[0]?.cues;
    let line = '';
    if (cues) for (const cue of cues) if (cue.startTime <= movie.currentTime && movie.currentTime < cue.endTime) { line = cue.text; break; }
    if (!subtitleBox) return;
    if (!line) { subtitleBox.textContent = ''; return; }
    const terms = [...bookRedTerms].filter(term => line.includes(term)).sort((a, b) => b.length - a.length);
    if (!terms.length) { subtitleBox.textContent = line; return; }
    subtitleBox.replaceChildren();
    let offset = 0;
    while (offset < line.length) {
      let at = line.length, matched = '';
      for (const term of terms) { const found = line.indexOf(term, offset); if (found >= 0 && found < at) { at = found; matched = term; } }
      subtitleBox.append(document.createTextNode(line.slice(offset, at)));
      if (!matched) break;
      const red = document.createElement('span'); red.className = 'source-red'; red.textContent = matched; subtitleBox.append(red);
      offset = at + matched.length;
    }
  }
  for (const name of ['timeupdate', 'seeked', 'loadedmetadata']) movie.addEventListener(name, updateMoviePresentation);
  movie.querySelector('track')?.addEventListener('load', updateMoviePresentation);
  const controls = document.createElement('div');
  controls.className = 'playback-controls';
  controls.innerHTML = '<strong>播放控制</strong><button type="button" data-command="play">播放</button><button type="button" data-command="pause">暂停</button><button type="button" data-command="stop">结束</button><form><input type="search" aria-label="输入播放控制指令" placeholder="播放 / 暂停 / 结束，或 Play / Pause / Stop"><button type="submit">执行</button></form><button type="button" data-voice>🎤 语音控制</button><span role="status" class="playback-status"></span>';
  const controlStatus = controls.querySelector('.playback-status');
  const controlInput = controls.querySelector('input');
  style.textContent += '.playback-controls{width:100%;display:flex;align-items:center;flex-wrap:wrap;gap:8px;padding:9px 12px;border-radius:12px;background:#fffef9;color:#245d52}.playback-controls form{display:flex;gap:6px;flex:1;min-width:210px}.playback-controls input{min-width:120px;flex:1;padding:7px;border:1px solid #bfd8ce;border-radius:8px;font:inherit}.playback-controls button{border:0;border-radius:8px;padding:7px 11px;background:#268878;color:#fff;font-weight:700}.playback-status{width:100%;font-size:13px}';
  const tapLayer = document.createElement('div');
  tapLayer.className = 'movie-tap-layer';
  tapLayer.setAttribute('aria-label', '点击影片画面识别物体');
  const card = document.createElement('div');
  card.className = 'movie-tap-card';
  card.hidden = true;
  card.innerHTML = '<span class="movie-tap-answer" role="status"></span><button type="button" aria-label="关闭识别信息">×</button>';
  const tapDot = document.createElement('div');
  tapDot.className = 'movie-tap-dot';
  tapDot.hidden = true;
  frame.append(tapLayer, tapDot, card);
  movieHanzi.after(controls);
  style.textContent += '#movieHanzi{width:100%;text-align:center}#movieHanzi:empty{display:none}.movie-subtitles .source-red{color:#ef333e}';
  style.textContent += '.movie-frame .movie-tap-layer{position:absolute;inset:0 0 44px;z-index:2;cursor:url("/child-hand-cursor.svg") 10 1,pointer}.movie-tap-dot{position:absolute;z-index:3;width:12px;height:12px;transform:translate(-50%,-50%);border:2px solid #fff;border-radius:50%;background:#e6484f;box-shadow:0 0 0 3px #e6484f77,0 2px 7px #15302988;pointer-events:none}.movie-tap-dot[hidden]{display:none}.movie-tap-card{position:absolute;z-index:3;max-width:min(320px,75%);padding:12px 36px 12px 16px;background:#eaf6ec;border-radius:10px;color:#275e50;box-shadow:0 8px 22px #25483d36}.movie-tap-card[hidden]{display:none}.movie-tap-card button{position:absolute;right:5px;top:4px;width:28px;height:28px;border:0;border-radius:50%;background:#fff;color:#275e50;font-size:22px;line-height:1}';
  function runPlaybackCommand(raw) {
    const command = raw.trim().replace(/[。.!！?？]+$/, '').trim().toLowerCase();
    if (/^(播放|继续|继续播放|play|start|start playing|resume|continue|continue playing)$/.test(command)) {
      if (movie.ended) movie.currentTime = 0;
      movie.play().catch(() => { controlStatus.textContent = '播放失败，请点击播放器重试。'; });
      controlStatus.textContent = '正在播放'; return true;
    }
    if (/^(暂停|pause|pause video)$/.test(command)) {
      movie.pause(); controlStatus.textContent = '已暂停'; return true;
    }
    if (/^(结束|结束播放|停止播放|stop|stop playing)$/.test(command)) {
      movie.pause(); movie.currentTime = 0; card.hidden = true; tapDot.hidden = true;
      controlStatus.textContent = '已结束播放'; return true;
    }
    return false;
  }
  controls.querySelectorAll('[data-command]').forEach(button => button.onclick = () => runPlaybackCommand(button.dataset.command));
  controls.querySelector('form').onsubmit = event => {
    event.preventDefault();
    if (!runPlaybackCommand(controlInput.value)) controlStatus.textContent = '未识别为播放指令。可输入 播放、暂停、结束，或 Play、Pause、Stop。';
  };
  function wav16k(buffer) {
    const samples = buffer.getChannelData(0), ratio = buffer.sampleRate / 16000;
    const pcm = new Int16Array(Math.floor(samples.length / ratio));
    for (let i = 0; i < pcm.length; i++) {
      const value = Math.max(-1, Math.min(1, samples[Math.floor(i * ratio)]));
      pcm[i] = value < 0 ? value * 32768 : value * 32767;
    }
    const bytes = new ArrayBuffer(44 + pcm.byteLength), view = new DataView(bytes);
    const label = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
    label(0, 'RIFF'); view.setUint32(4, 36 + pcm.byteLength, true); label(8, 'WAVE');
    label(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
    view.setUint16(22, 1, true); view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true); label(36, 'data');
    view.setUint32(40, pcm.byteLength, true);
    for (let i = 0; i < pcm.length; i++) view.setInt16(44 + i * 2, pcm[i], true);
    return new Blob([bytes], { type: 'audio/wav' });
  }
  const voiceButton = controls.querySelector('[data-voice]');
  voiceButton.onclick = async () => {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      controlStatus.textContent = '当前浏览器无法录音，请输入文字指令。'; return;
    }
    voiceButton.disabled = true;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream), chunks = [];
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      const stopped = new Promise(resolve => recorder.onstop = resolve);
      recorder.start();
      controlStatus.textContent = '请说中文或英文指令；再次点击结束录音（最多 8 秒）。';
      voiceButton.disabled = false;
      await Promise.race([new Promise(resolve => setTimeout(resolve, 8000)), new Promise(resolve => { voiceButton.onclick = resolve; })]);
      voiceButton.disabled = true;
      if (recorder.state !== 'inactive') recorder.stop();
      await stopped;
      controlStatus.textContent = '正在识别语音…';
      const context = new AudioContext();
      let decoded;
      try { decoded = await context.decodeAudioData(await new Blob(chunks).arrayBuffer()); }
      finally { await context.close(); }
      const form = new FormData(); form.append('audio', wav16k(decoded), 'playback.wav');
      const response = await fetch('/api/playback-asr', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || '语音识别失败');
      controlInput.value = data.text;
      if (!runPlaybackCommand(data.text)) controlStatus.textContent = `听到“${data.text}”，未识别为播放指令。`;
    } catch (error) { controlStatus.textContent = `语音控制失败：${error.message}`; }
    finally { stream?.getTracks().forEach(track => track.stop()); voiceButton.onclick = voiceHandler; voiceButton.disabled = false; }
  };
  const voiceHandler = voiceButton.onclick;
  card.querySelector('button').onclick = () => { card.hidden = true; tapDot.hidden = true; };
  tapLayer.onclick = async event => {
    movie.pause();
    const frameRect = frame.getBoundingClientRect();
    tapDot.style.left = `${event.clientX - frameRect.left}px`;
    tapDot.style.top = `${event.clientY - frameRect.top}px`;
    tapDot.hidden = false;
    card.style.left = `${Math.max(8, Math.min(frameRect.width - 320, event.clientX - frameRect.left + 12))}px`;
    card.style.top = `${Math.max(8, Math.min(frameRect.height - 90, event.clientY - frameRect.top + 12))}px`;
    const rect = movie.getBoundingClientRect();
    const videoRatio = movie.videoWidth / movie.videoHeight;
    const boxRatio = rect.width / rect.height;
    if (!Number.isFinite(videoRatio) || !videoRatio) return;
    const width = boxRatio > videoRatio ? rect.height * videoRatio : rect.width;
    const height = boxRatio > videoRatio ? rect.height : rect.width / videoRatio;
    const x = (event.clientX - rect.left - (rect.width - width) / 2) / width;
    const y = (event.clientY - rect.top - (rect.height - height) / 2) / height;
    if (x < 0 || x > 1 || y < 0 || y > 1) { card.hidden = false; card.querySelector('span').textContent = '请点击画面内的物体。'; return; }
    card.hidden = false;
    const answer = card.querySelector('span');
    answer.textContent = '正在识别点击位置…';
    try {
      const response = await fetch(base + '/movie-tap', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({time:movie.currentTime,x,y})});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || '识别失败');
      answer.textContent = result.answer;
    } catch (error) { answer.textContent = error.message || '识别失败，请重试'; }
  };
  const textForm = document.createElement('form');
  textForm.className = 'scene-finder';
  textForm.innerHTML = '<label for="bookPhrase">找文字</label><input id="bookPhrase" type="search" maxlength="100" placeholder="输入想查找或高亮的词句" required><button type="submit">查找并高亮</button><p role="status" class="scene-status"></p><div class="text-results"></div>';
  form.after(textForm);
  const phraseInput = textForm.querySelector('input');
  const textStatus = textForm.querySelector('.scene-status');
  const textResults = textForm.querySelector('.text-results');
  style.textContent += '.text-results{width:100%;display:grid;gap:7px}.text-results button{background:#fff;color:#315447;text-align:left;border:1px solid #d7e7de}.text-results mark,.page-text mark{background:#ffe16b;color:#293c2e;padding:1px 3px;border-radius:3px}';
  let lastPhrase = '';
  function markText(node, text, start, end) {
    node.replaceChildren(document.createTextNode(text.slice(0, start)));
    const mark = document.createElement('mark');
    mark.textContent = text.slice(start, end);
    node.append(mark, document.createTextNode(text.slice(end)));
  }
  async function findText(phrase, showHighlight = false) {
    phraseInput.value = phrase;
    textStatus.textContent = '正在查找文字…';
    textResults.replaceChildren();
    const response = await fetch(base + '/text-search', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({phrase})});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '文字查找失败');
    lastPhrase = result.matches.length ? result.query : '';
    textStatus.textContent = result.matches.length ? `找到 ${result.matches.length} 处文字。点击结果查看。` : '没有找到这段文字。';
    for (const match of result.matches) {
      const button = document.createElement('button');
      button.type = 'button';
      const label = document.createElement('strong');
      label.textContent = match.time !== null
        ? `影片字幕 · ${movieTime(match.time)} / 绘本 · 第 ${match.page} 页`
        : `绘本 · 第 ${match.page} 页`;
      const snippet = document.createElement('span');
      snippet.style.display = 'block';
      markText(snippet, match.text, match.start, match.end);
      button.append(label, snippet);
      button.onclick = () => {
        if (match.time !== null) {
          movie.pause();
          movie.currentTime = match.time;
          document.getElementById('movieTab')?.click();
          button.scrollIntoView({behavior:'smooth', block:'nearest'});
        } else {
          textStatus.textContent = `原书 PDF 第 ${match.page} 页命中；高亮显示在下方原文摘录中。`;
          button.scrollIntoView({behavior:'smooth', block:'nearest'});
        }
      };
      textResults.append(button);
    }
    if (showHighlight && result.matches.length) {
      textStatus.textContent = `已高亮“${result.query}”，见下方黄色标记。`;
      textResults.querySelector('button')?.scrollIntoView({behavior:'smooth', block:'center'});
    }
  }
  textForm.onsubmit = async event => {
    event.preventDefault();
    try { await findText(phraseInput.value.trim()); }
    catch (error) { textStatus.textContent = error.message || '文字查找失败'; }
  };
  askForm.addEventListener('submit', event => {
    const query = document.getElementById('askQuestion')?.value.trim() || '';
    const clean = query.replace(/[。.!！?？]+$/, '').trim();
    let match;
    if ((match = clean.match(/^(?:找到|定位到|find)(.+?)(?:的画面|画面)?$/i)) && !/[“”]/.test(clean)) {
      event.preventDefault(); event.stopImmediatePropagation();
      input.value = match[1].trim(); form.requestSubmit(); return;
    }
    if ((match = clean.match(/^(?:查找|高亮|找到)(?:文字|这句话)?\s*[“"'](.+?)[”"'](?:几个字|两个字)?$/i))) {
      event.preventDefault(); event.stopImmediatePropagation();
      phraseInput.value = match[1]; textForm.requestSubmit(); return;
    }
    if (/^高亮这句话$/.test(clean)) {
      event.preventDefault(); event.stopImmediatePropagation();
      if (!lastPhrase) {
        textStatus.textContent = '请先查找一句话，再说“高亮这句话”。';
        textForm.scrollIntoView({behavior:'smooth', block:'center'});
        return;
      }
      findText(lastPhrase, true).catch(error => { textStatus.textContent = error.message || '高亮失败'; });
      return;
    }
  }, true);
  const input = form.querySelector('input');
  const status = form.querySelector('.scene-status');
  const button = form.querySelector('button');
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const description = input.value.trim();
    if (!description) return;
    button.disabled = true;
    status.textContent = '正在查找画面…';
    try {
      const response = await fetch(base + '/locate', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({description})});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || '画面定位失败');
      if (!result.match) { status.textContent = result.message || '没有找到画面'; return; }
      movie.pause();
      movie.currentTime = result.match.start;
      status.textContent = `已定位到第 ${result.match.page} 页，影片暂停在 ${movieTime(result.match.start)}。${result.message || ''}`;
      movie.scrollIntoView({behavior:'smooth', block:'center'});
    } catch (error) { status.textContent = error.message || '画面定位失败'; }
    finally { button.disabled = false; }
  });
})();
