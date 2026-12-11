(() => {
  const instances = new Map();
  let openInstance = null;

  function close(instance, restoreFocus = false) {
    if (!instance) return;
    instance.wrapper.classList.remove('is-open');
    instance.menu.hidden = true;
    instance.trigger.setAttribute('aria-expanded', 'false');
    if (openInstance === instance) openInstance = null;
    if (restoreFocus) instance.trigger.focus();
  }

  function enhance(select) {
    if (instances.has(select)) return;
    const wrapper = document.createElement('span');
    wrapper.className = 'pretty-select';
    select.parentNode.insertBefore(wrapper, select);
    wrapper.append(select);
    select.dataset.enhancedSelect = '';
    select.tabIndex = -1;
    select.setAttribute('aria-hidden', 'true');

    const trigger = document.createElement('button');
    trigger.type = 'button';
    trigger.className = 'pretty-select-trigger';
    trigger.setAttribute('aria-haspopup', 'listbox');
    trigger.setAttribute('aria-expanded', 'false');
    const value = document.createElement('span');
    value.className = 'pretty-select-value';
    const chevron = document.createElement('span');
    chevron.className = 'pretty-select-chevron';
    chevron.setAttribute('aria-hidden', 'true');
    trigger.append(value, chevron);
    const menu = document.createElement('div');
    menu.className = 'pretty-select-menu';
    menu.role = 'listbox';
    menu.hidden = true;
    if (select.id) {
      menu.id = `${select.id}-options`;
      trigger.setAttribute('aria-controls', menu.id);
      const label = document.querySelector(`label[for="${CSS.escape(select.id)}"]`);
      if (label) {
        if (!label.id) label.id = `${select.id}-label`;
        trigger.setAttribute('aria-labelledby', label.id);
        label.addEventListener('click', event => {
          if (event.target.closest('button')) return;
          event.preventDefault();
          trigger.click();
        });
      }
    }
    wrapper.append(trigger, menu);
    const instance = {select, wrapper, trigger, value, menu, active: 0};
    instances.set(select, instance);

    function sync() {
      value.textContent = select.selectedOptions[0]?.textContent?.trim() || '请选择';
      trigger.disabled = select.disabled || !select.options.length;
      instance.active = Math.max(0, select.selectedIndex);
      [...menu.children].forEach((item, index) => {
        item.setAttribute('aria-selected', String(index === select.selectedIndex));
        item.classList.toggle('is-active', index === instance.active);
      });
    }
    function rebuild() {
      menu.replaceChildren();
      [...select.options].forEach((option, index) => {
        const item = document.createElement('button');
        item.type = 'button';
        item.className = 'pretty-select-option';
        item.role = 'option';
        item.textContent = option.textContent;
        item.disabled = option.disabled;
        item.addEventListener('click', () => choose(index));
        menu.append(item);
      });
      sync();
    }
    function choose(index) {
      if (select.options[index]?.disabled) return;
      select.selectedIndex = index;
      select.dispatchEvent(new Event('change', {bubbles: true}));
      sync();
      close(instance, true);
    }
    function open() {
      if (trigger.disabled) return;
      close(openInstance);
      openInstance = instance;
      sync();
      menu.hidden = false;
      wrapper.classList.add('is-open');
      wrapper.classList.toggle('is-up', menu.getBoundingClientRect().bottom > window.innerHeight - 12 && wrapper.getBoundingClientRect().top > menu.offsetHeight + 18);
      trigger.setAttribute('aria-expanded', 'true');
      menu.children[instance.active]?.scrollIntoView({block: 'nearest'});
    }
    trigger.addEventListener('click', () => menu.hidden ? open() : close(instance));
    trigger.addEventListener('keydown', event => {
      if (event.key === 'Escape') { close(instance); return; }
      if (!['ArrowDown', 'ArrowUp', 'Home', 'End', 'Enter', ' '].includes(event.key)) return;
      event.preventDefault();
      if (menu.hidden) { open(); return; }
      if (event.key === 'Enter' || event.key === ' ') { choose(instance.active); return; }
      const enabled = [...select.options].map((option, index) => option.disabled ? -1 : index).filter(index => index >= 0);
      if (!enabled.length) return;
      const position = Math.max(0, enabled.indexOf(instance.active));
      instance.active = event.key === 'Home' ? enabled[0]
        : event.key === 'End' ? enabled[enabled.length - 1]
        : enabled[(position + (event.key === 'ArrowDown' ? 1 : -1) + enabled.length) % enabled.length];
      [...menu.children].forEach((item, index) => item.classList.toggle('is-active', index === instance.active));
      menu.children[instance.active]?.scrollIntoView({block: 'nearest'});
    });
    select.addEventListener('change', sync);
    select.addEventListener('input', sync);
    new MutationObserver(rebuild).observe(select, {childList: true, subtree: true, attributes: true, attributeFilter: ['disabled', 'selected']});
    rebuild();
  }

  document.querySelectorAll('select').forEach(enhance);
  document.addEventListener('click', event => {
    if (openInstance && !openInstance.wrapper.contains(event.target)) close(openInstance);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') close(openInstance, true);
  });
})();
