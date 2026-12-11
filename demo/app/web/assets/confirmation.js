(() => {
  let active = false;

  window.appConfirm = ({title = '确认操作', message = '', confirmText = '确定',
                        danger = false, covers = [], bookTitle = ''} = {}) => {
    if (active) return Promise.resolve(false);
    active = true;
    return new Promise(resolve => {
      const overlay = document.createElement('div');
      overlay.className = 'app-confirm-overlay';
      const dialog = document.createElement('div');
      dialog.className = 'app-confirm-dialog';
      dialog.setAttribute('role', 'alertdialog');
      dialog.setAttribute('aria-modal', 'true');
      const heading = document.createElement('h2');
      heading.id = 'appConfirmTitle';
      heading.textContent = title;
      dialog.setAttribute('aria-labelledby', heading.id);
      const icon = document.createElement('div');
      icon.className = 'app-confirm-icon';
      icon.setAttribute('aria-hidden', 'true');
      icon.textContent = danger ? '🗑️' : '📚';
      const coverStrip = document.createElement('div');
      coverStrip.className = 'app-confirm-covers' + (covers.length > 1 ? ' is-multiple' : '');
      for (const cover of covers.slice(0, 3)) {
        const thumb = document.createElement('div');
        thumb.className = 'app-confirm-cover';
        if (cover.src) {
          const image = document.createElement('img');
          image.src = cover.src;
          image.alt = cover.title || '绘本封面';
          thumb.append(image);
        } else thumb.textContent = '📖';
        coverStrip.append(thumb);
      }
      const bookName = document.createElement('div');
      bookName.className = 'app-confirm-book-title';
      bookName.textContent = bookTitle;
      const description = document.createElement('p');
      description.id = 'appConfirmMessage';
      description.textContent = message;
      dialog.setAttribute('aria-describedby', description.id);
      const actions = document.createElement('div');
      actions.className = 'app-confirm-actions';
      const cancel = document.createElement('button');
      cancel.type = 'button';
      cancel.className = 'app-confirm-cancel';
      cancel.textContent = '取消';
      const accept = document.createElement('button');
      accept.type = 'button';
      accept.className = 'app-confirm-accept' + (danger ? ' is-danger' : '');
      accept.textContent = confirmText;
      actions.append(cancel, accept);
      if (covers.length) dialog.append(coverStrip);
      else dialog.append(icon);
      dialog.append(heading);
      if (bookTitle) dialog.append(bookName);
      dialog.append(description, actions);
      overlay.append(dialog);
      const previousFocus = document.activeElement;
      const finish = answer => {
        document.removeEventListener('keydown', onKeyDown);
        overlay.remove();
        active = false;
        if (previousFocus?.isConnected) previousFocus.focus();
        resolve(answer);
      };
      const onKeyDown = event => {
        if (event.key === 'Escape') { event.preventDefault(); finish(false); }
        if (event.key === 'Tab') {
          const target = document.activeElement === cancel && !event.shiftKey ? accept : cancel;
          event.preventDefault();
          target.focus();
        }
      };
      cancel.addEventListener('click', () => finish(false));
      accept.addEventListener('click', () => finish(true));
      overlay.addEventListener('click', event => { if (event.target === overlay) finish(false); });
      document.body.append(overlay);
      document.addEventListener('keydown', onKeyDown);
      cancel.focus();
    });
  };
})();
