(() => {
  const root = document.getElementById('bookshelfRoot');
  if (!root) return;
  const isHome = root.dataset.mode === 'home';
  const list = document.getElementById('bookshelfList');
  const recent = document.getElementById('bookshelfRecent');
  const more = document.getElementById('bookshelfMore');
  const sort = document.getElementById('bookshelfSort');
  const search = document.getElementById('bookshelfSearch');
  const manage = document.getElementById('bookshelfManage');
  const batch = document.getElementById('bookshelfBatch');
  const selectAll = document.getElementById('bookshelfSelectAll');
  const selectedCount = document.getElementById('bookshelfSelectedCount');
  const deleteSelected = document.getElementById('bookshelfDeleteSelected');
  const message = document.getElementById('bookshelfMessage');
  let books = [];
  let managing = false;
  let busy = false;
  const selected = new Set();
  const coverSrc = book => book.cover_url ? '/tts-story-book' + book.cover_url + '?v=5' : '';

  function showMessage(value) {
    message.textContent = value;
    message.hidden = !value;
  }

  function matchingBooks() {
    const query = search.value.trim().toLocaleLowerCase();
    return books.filter(book => book.title.toLocaleLowerCase().includes(query))
      .sort((a, b) => sort.value === 'count'
        ? b.read_count - a.read_count || (b.last_read_at || '').localeCompare(a.last_read_at || '') || b.created_at.localeCompare(a.created_at)
        : (b.last_read_at || '').localeCompare(a.last_read_at || '') || b.created_at.localeCompare(a.created_at));
  }

  function updateBatch() {
    const matches = matchingBooks();
    selectedCount.textContent = `已选 ${selected.size} 本`;
    deleteSelected.disabled = busy || selected.size === 0;
    selectAll.disabled = busy || matches.length === 0;
    selectAll.checked = matches.length > 0 && matches.every(book => selected.has(book.id));
    selectAll.indeterminate = !selectAll.checked && matches.some(book => selected.has(book.id));
  }

  async function removeBooks(ids) {
    if (busy || !ids.length) return;
    const chosen = ids.map(id => books.find(book => book.id === id)).filter(Boolean);
    const bookTitle = ids.length === 1
      ? chosen[0]?.title || '这本绘本'
      : chosen.slice(0, 3).map(book => book.title).join('、') + (ids.length > 3 ? `等 ${ids.length} 本` : '');
    if (!await window.appConfirm({
      title: ids.length === 1 ? '删除这本绘本？' : `删除 ${ids.length} 本绘本？`,
      bookTitle,
      covers: chosen.map(book => ({src: coverSrc(book), title: book.title})),
      message: '绘本和阅读记录都会移除，删除后无法恢复。',
      confirmText: '确认删除', danger: true
    })) return;
    busy = true;
    updateBatch();
    showMessage('正在删除绘本…');
    try {
      const response = await fetch('/tts-story-book/api/bookshelf/catalog/delete', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ids})
      });
      const result = await response.json();
      if (result.deleted?.length) {
        const removed = new Set(result.deleted);
        result.deleted.forEach(id => localStorage.removeItem('bookProgress:/api/generated-books/' + id + '/index.html'));
        books = books.filter(book => !removed.has(book.id));
        result.deleted.forEach(id => selected.delete(id));
      }
      if (!response.ok) throw new Error(result.error || '删除失败，请重试');
      showMessage(`已删除 ${result.deleted.length} 本绘本`);
    } catch (error) {
      showMessage(error.message || '删除失败，请重试');
    } finally {
      busy = false;
      render();
    }
  }

  function card(book, featured = false) {
    const item = document.createElement('div');
    item.className = 'shelf-item' + (selected.has(book.id) ? ' is-selected' : '');
    if (managing) {
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.className = 'shelf-check';
      checkbox.checked = selected.has(book.id);
      checkbox.setAttribute('aria-label', `选择${book.title}`);
      checkbox.addEventListener('change', () => {
        if (checkbox.checked) selected.add(book.id);
        else selected.delete(book.id);
        item.classList.toggle('is-selected', checkbox.checked);
        updateBatch();
      });
      item.append(checkbox);
    }
    const bookCard = document.createElement('div');
    bookCard.className = 'shelf-book' + (featured ? ' shelf-book-featured' : '');
    const href = '/tts-story-book' + book.viewer_url;
    const progressKey = 'bookProgress:/api/generated-books/' + book.id + '/index.html';
    let progress = null;
    try { progress = JSON.parse(localStorage.getItem(progressKey) || 'null'); } catch {}
    const coverLink = document.createElement('a');
    coverLink.href = href;
    coverLink.className = 'shelf-cover-link';
    coverLink.setAttribute('aria-label', `阅读${book.title}`);
    const cover = document.createElement('div');
    cover.className = 'shelf-cover';
    if (book.cover_url) {
      const img = document.createElement('img');
      img.src = coverSrc(book);
      img.alt = '';
      img.loading = 'lazy';
      cover.append(img);
    } else cover.textContent = '📖';
    const details = document.createElement('div');
    details.className = 'shelf-book-details';
    const titleRow = document.createElement('div');
    titleRow.className = 'shelf-title-row';
    const titleLink = document.createElement('a');
    titleLink.href = href;
    const title = document.createElement('strong');
    title.textContent = book.title;
    titleLink.append(title);
    titleRow.append(titleLink);
    const meta = document.createElement('small');
    meta.textContent = `${book.pages} 页 · 阅读 ${book.read_count} 次`;
    if (!managing) {
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'shelf-delete';
      remove.textContent = '删除';
      remove.setAttribute('aria-label', `删除${book.title}`);
      remove.disabled = busy;
      remove.addEventListener('click', () => removeBooks([book.id]));
      titleRow.append(remove);
    }
    details.append(titleRow, meta);
    if (!managing && progress && Number.isFinite(progress.updated)) {
      const continueLink = document.createElement('a');
      continueLink.href = href + '?resume=1';
      continueLink.className = 'shelf-continue';
      continueLink.textContent = progress.mode === 'book' ? `继续阅读 · 第 ${Number(progress.page) + 1} 页` : '继续观看';
      details.append(continueLink);
    }
    coverLink.append(cover);
    bookCard.append(coverLink, details);
    item.append(bookCard);
    return item;
  }

  function emptyState() {
    const state = document.createElement('div');
    state.className = 'shelf-empty';
    state.innerHTML = `
      <svg class="shelf-empty-art" viewBox="0 0 220 170" role="img" aria-label="小熊抱着一本绘本">
        <ellipse cx="110" cy="153" rx="83" ry="10" fill="#d9e9de"/>
        <circle cx="45" cy="45" r="5" fill="#f5d891"/><circle cx="178" cy="38" r="4" fill="#f5d891"/>
        <path d="M34 70l4-10 4 10 10 4-10 4-4 10-4-10-10-4zM182 83l3-7 3 7 7 3-7 3-3 7-3-7-7-3z" fill="#f5d891"/>
        <circle cx="78" cy="53" r="20" fill="#b9865c"/><circle cx="142" cy="53" r="20" fill="#b9865c"/>
        <circle cx="78" cy="53" r="10" fill="#e8b798"/><circle cx="142" cy="53" r="10" fill="#e8b798"/>
        <ellipse cx="110" cy="92" rx="59" ry="61" fill="#c9956b"/>
        <ellipse cx="110" cy="99" rx="36" ry="35" fill="#e9b995"/>
        <circle cx="91" cy="80" r="4" fill="#3c3833"/><circle cx="129" cy="80" r="4" fill="#3c3833"/>
        <ellipse cx="110" cy="94" rx="8" ry="6" fill="#4d4037"/>
        <path d="M101 105q9 9 18 0" fill="none" stroke="#4d4037" stroke-width="3" stroke-linecap="round"/>
        <path d="M39 112q34-15 71 5v39q-37-20-71-5z" fill="#fff9e8" stroke="#4b9e87" stroke-width="4" stroke-linejoin="round"/>
        <path d="M181 112q-34-15-71 5v39q37-20 71-5z" fill="#fff9e8" stroke="#4b9e87" stroke-width="4" stroke-linejoin="round"/>
        <path d="M110 117v39M57 125q17-5 34 3M129 128q17-8 34-3" fill="none" stroke="#b6ceb5" stroke-width="3" stroke-linecap="round"/>
        <ellipse cx="57" cy="122" rx="13" ry="9" fill="#c9956b"/><ellipse cx="163" cy="122" rx="13" ry="9" fill="#c9956b"/>
      </svg>
      <strong>你的书架正等着第一个故事</strong>
      <p>上传一本喜欢的读物，让小熊陪你一起把故事变成绘本。</p>
      <a class="shelf-empty-action" href="/book-import">上传并制作绘本 <span aria-hidden="true">→</span></a>`;
    return state;
  }

  function render() {
    const ordered = matchingBooks();
    const empty = books.length === 0;
    root.classList.toggle('is-empty', empty);
    list.replaceChildren();
    if (isHome) {
      recent.replaceChildren();
      recent.hidden = empty;
      recent.previousElementSibling.hidden = empty;
      const lastRead = (search.value.trim() ? ordered : books).filter(book => book.last_read_at)
        .sort((a, b) => b.last_read_at.localeCompare(a.last_read_at))[0];
      if (lastRead) recent.append(card(lastRead, true));
      else if (!empty) recent.textContent = search.value.trim() ? '匹配的绘本暂无阅读记录。' : '还没有阅读记录，选一本绘本开始阅读吧。';
      const shelfBooks = ordered;
      const columns = window.innerWidth <= 480 ? 1 : 2;
      const count = search.value.trim() || managing ? shelfBooks.length : columns * 2;
      shelfBooks.slice(0, count).forEach(book => list.append(card(book)));
      more.hidden = !!search.value.trim() || managing || !shelfBooks.length;
    } else ordered.forEach(book => list.append(card(book)));
    if (empty) list.append(emptyState());
    else if (!ordered.length) list.textContent = '没有找到匹配的绘本。';
    batch.hidden = !managing;
    manage.textContent = managing ? '完成管理' : '批量管理';
    updateBatch();
  }

  sort.value = localStorage.getItem('bookshelfSort') || 'recent';
  sort.addEventListener('change', () => {
    localStorage.setItem('bookshelfSort', sort.value);
    render();
  });
  search.addEventListener('input', render);
  manage.addEventListener('click', () => {
    managing = !managing;
    selected.clear();
    render();
  });
  selectAll.addEventListener('change', () => {
    matchingBooks().forEach(book => {
      if (selectAll.checked) selected.add(book.id);
      else selected.delete(book.id);
    });
    render();
  });
  deleteSelected.addEventListener('click', () => removeBooks([...selected]));
  window.addEventListener('resize', render);
  if (isHome && window.ResizeObserver) {
    const content = document.querySelector('.main-content');
    if (content) new ResizeObserver(render).observe(content);
  }
  window.addEventListener('pageshow', () => {
    fetch('/tts-story-book/api/bookshelf/catalog').then(response => response.json())
      .then(data => { books = data.books || []; selected.clear(); render(); })
      .catch(() => { list.textContent = '书架加载失败，请刷新页面重试。'; });
  });
})();
