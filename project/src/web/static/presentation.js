'use strict';

// Presentation mode is a display-only layer. It never changes traces or local state.
(() => {
  const tools = document.querySelector('.site-tools');
  if (!tools || document.getElementById('presentation-toggle')) return;
  const button = document.createElement('button');
  button.id = 'presentation-toggle';
  button.type = 'button';
  button.className = 'presentation-toggle';
  button.setAttribute('aria-pressed', 'false');
  button.innerHTML = '<svg class="icon" aria-hidden="true"><use href="icons.svg#screen"></use></svg><span>演示模式</span>';
  tools.append(button);

  function setPresentation(enabled) {
    document.body.classList.toggle('presentation-mode', enabled);
    document.body.dataset.presentation = enabled ? 'on' : 'off';
    button.setAttribute('aria-pressed', String(enabled));
    button.querySelector('span').textContent = enabled ? '退出演示' : '演示模式';
    button.title = enabled ? '退出答辩演示模式' : '进入答辩演示模式';
  }

  button.addEventListener('click', () => {
    setPresentation(!document.body.classList.contains('presentation-mode'));
  });
  document.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.shiftKey && event.key.toLowerCase() === 'p') {
      event.preventDefault();
      button.click();
    }
  });
  setPresentation(false);
})();
