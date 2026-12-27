'use strict';
const $ = id => document.getElementById(id);
let catalog, current, pending = false, previous = '', turn = 0;
function node(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}
function math(el) { Formula.render(el); }
async function api(path, data) {
  const res = await fetch(path, data ? {method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(data)} : {});
  const body = await res.json();
  if (!res.ok) throw Error(body.error || '本地服务不可用');
  return body;
}
function sync() {
  $('send').disabled = pending || !$('question').value.trim();
  $('question').disabled = pending;
  $('suggestion').disabled = pending;
  $('counter').textContent = pending ? '正在核对回答…' : $('question').value.length+' / '+catalog.limit;
}
function clearChat() {
  turn++;
  previous = '';
  pending = false;
  $('messages').replaceChildren();
  $('question').value = '';
  $('suggestion').hidden = false;
  sync();
}
function select(key) {
  const item = catalog.lessons[key];
  if (!item || key === current) return;
  current = key;
  document.querySelector('.teacher').href = '/#'+encodeURIComponent(key);
  clearChat();
  for (const b of $('topics').children) {
    b.setAttribute('aria-current',String(b.dataset.key === key));
    if(b.dataset.key===key && $('topics').scrollWidth>$('topics').clientWidth){
      $('topics').scrollLeft += b.getBoundingClientRect().left-$('topics').getBoundingClientRect().left;
    }
  }
  for (const field of ['topic','title','scene','quiz']) $(field).textContent = item[field];
  math($('scene'));
  math($('quiz'));
  $('formula').textContent = '$$'+item.formula+'$$';
  math($('formula'));
  $('notes').replaceChildren(...item.notes.map(n=>node('li',n)));
  math($('notes'));
  $('lab').hidden = key !== 'dev_pos_05_c376ac7';
  $('why').hidden = true;
  $('options').replaceChildren(...item.options.map((option,i)=>{
    const b = node('button', option);
    b.onclick = ()=>{
      for (const button of $('options').children) button.setAttribute('aria-pressed',String(button===b));
      $('why').textContent = (i === item.correct ? '答对了。' : '再想想。') + item.why;
      math($('why'));
      $('why').className=i===item.correct?'correct':'retry';
      $('why').hidden = false;
    };
    return b;
  }));
  math($('options'));
  $('suggestion').textContent = item.ask;
  math($('suggestion'));
  $('lesson').hidden = $('assistant').hidden = false;
}
$('source').onclick = async ()=>{
  const key = current, focus = catalog.lessons[key].focus;
  $('book').showModal();
  $('revision').textContent = '正在读取本地记录…';
  $('passages').replaceChildren();
  try {
    const {metadata,agent} = await api('/api/trace/'+key);
    if (key !== current || !$('book').open) return;
    $('revision').textContent = metadata.title+' · '+metadata.source_revision+' · 开发快照可能含错，重点对照 '+focus;
    const claim = agent.claims.find(c=>c.pid===focus);
    const ref = agent.context_anchors?.find(p=>p.pid===claim?.context_anchor_pid);
    for (const p of [...(ref?[ref]:[]),...agent.paragraphs]) {
      const part = node('section','');
      part.append(node('small', p===ref?'同版前文 · '+p.pid:p.pid),node('p',p.text));
      if (p.pid === focus) part.className='focus';
      $('passages').append(part);
      math(part);
    }
    $('passages').querySelector('.focus')?.scrollIntoView?.({block:'center'});
  } catch { $('revision').textContent = '未读到本地快照，请检查开发记录。'; }
};
$('close').onclick = ()=>$('book').close();
$('clear').onclick = clearChat;
$('question').oninput = sync;
$('suggestion').onclick = ()=>{
  $('question').value = catalog.lessons[current].ask;
  $('question').focus();
  sync();
};
$('ask').onsubmit = async e=>{
  e.preventDefault();
  const question = $('question').value.trim();
  if (!question || pending) return;
  const id = ++turn;
  pending = true;
  $('suggestion').hidden = true;
  $('messages').append(node('strong',question));
  sync();
  try {
    const res = await api('/api/study/ask',{lesson:current,question,previous});
    if (id !== turn) return;
    const text = node('p',res.explanation);
    $('messages').append(text);
    math(text);
    if (res.status === 'answer') {
      const ref = node('button','查看依据 · 笔记 '+res.reference+(res.cached?' · 缓存':''));
      ref.onclick = ()=>{
        const li = $('notes').children[res.reference-1];
        li.scrollIntoView?.({block:'center'});
        li.animate?.([{background:'#ffe59c'},{background:'transparent'}],1800);
      };
      $('messages').append(ref);
    }
    previous = question;
    $('question').value = '';
  } catch (error) {
    if (id === turn) $('messages').append(node('p',error.message));
  } finally {
    if (id === turn) {
      pending = false;
      sync();
      $('messages').scrollTop = $('messages').scrollHeight;
    }
  }
};
async function boot() {
  catalog = await api('/api/study');
  $('privacy').textContent = '仅发送本节情境、标题、公式、笔记、本次和上次问题给 '+catalog.model+
    '。请求与回答缓存在本地私有目录。清空仅清除页面对话。请勿输入隐私、密钥或教材原文。';
  $('question').maxLength = catalog.limit;
  const keys = Object.keys(catalog.lessons);
  const initial = keys.find(k=>k===location.hash.slice(1)) || keys.find(k=>k==='dev_pos_05_c376ac7') || keys[0];
  const numberOf = key=>catalog.lessons[key].topic.replace(/^第\s*/, '');
  for (const key of keys.sort((a,b)=>numberOf(a).localeCompare(numberOf(b),'zh',{numeric:true}))) {
    const [number,name] = catalog.lessons[key].topic.split('　');
    const b = node('button','');
    b.dataset.key = key;
    b.append(node('small',number),node('span',name));
    b.onclick = ()=>{ location.hash=key; select(key); };
    $('topics').append(b);
  }
  window.onhashchange = ()=>select(location.hash.slice(1)||initial);
  select(initial);
}
boot().catch(()=>{
  $('failure').hidden=false;
  $('failure').textContent='学习目录加载失败，请从运行中的本地工作台打开，更新后需重启服务。';
});
