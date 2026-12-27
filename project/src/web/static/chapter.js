'use strict';

const $ = id => document.getElementById(id);
const statusNames = {ERROR:'发现错误', NEEDS_HUMAN:'待复核', VERIFIED:'已验证'};
const historyKey = 'autoresearch.chapter.decisions.v1';
const imports = new Map();
const experiments = new Map();
const sources = {bme:'手册 · 含错版',fixed:'手册 · 修正版',d2l:'D2L · 历史勘误'};
const sourceOf = meta=>meta.side==='after'?'fixed':meta.source;
const experimentID = id=>/^(bme|d2l)-section_\d{3}$/.test(id);
const recheckLabels = {VERIFIED:'通过',FAILED:'未通过',PENDING:'待复验',NEEDS_MANUAL_PATCH:'需人工修改'};
const drafts = new Map();
const rechecks = new Map();
let task, current, request = 0, toastTimer;
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
function button(text, action, cls) {
  const b = el('button',text,cls);
  b.onclick = action;
  return b;
}
function notice(text) {
  $('notice').textContent = text;
  $('notice').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('notice').hidden = true, 4200);
}
async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw Error('无法读取记录，请检查工作台服务。');
  return response.json();
}
async function fingerprint(value) {
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  const data = new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  return Array.from(data,x=>x.toString(16).padStart(2,'0')).join('');
}

// Offsets in a trace are relative to the original section, not the chapter.
function sectionOffset(trace, lines) {
  const first = trace.paragraphs[0];
  const candidates = [];
  for (let i=0; i<lines.length; i++) {
    if (lines[i].trim() !== first.text.split('\n')[0].trim()) continue;
    const n = i+1-first.line_start;
    if (n>=0 && trace.paragraphs.every(p=>n+p.line_end<=lines.length &&
      lines.slice(n+p.line_start-1,n+p.line_end).join('\n').trim()===p.text.trim())) candidates.push(n);
  }
  if (candidates.length!==1) throw Error('章节与核查原文不唯一匹配，请换用同一版Markdown，或只打开JSON。');
  return candidates[0];
}
function validateTrace(t) {
  const str = x=>typeof x==='string' && x.length>0;
  if (!str(t?.section_id) || !str(t.chapter_title) || !Array.isArray(t.claims) ||
      !Array.isArray(t.paragraphs) || !t.paragraphs.length) throw Error('缺少章节审校记录。');
  for (const arr of [t.context_anchors,t.manual_context_hits]) {
    if (arr!=null && (!Array.isArray(arr) || arr.some(a=>!a || (a.cited_by && !Array.isArray(a.cited_by)))))
      throw Error('前文引用格式无效。');
  }
  const byId = new Map();
  let end=0;
  for (const p of t.paragraphs) {
    if (!str(p.pid) || byId.has(p.pid) || !str(p.text) || !Number.isSafeInteger(p.line_start) ||
        !Number.isSafeInteger(p.line_end) || p.line_start<=end || p.line_end<p.line_start)
      throw Error('原文段落编号或行号无效。');
    byId.set(p.pid,p);
    end=p.line_end;
  }
  const seen = new Set();
  for (const c of t.claims) {
    if (!str(c.claim_id) || seen.has(c.claim_id) || !Object.hasOwn(statusNames,c.final_verdict) ||
        !str(c.highlight_span) || !byId.get(c.pid)?.text.includes(c.highlight_span) ||
        !Array.isArray(c.ledger_rounds) || c.ledger_rounds.some(r=>!r || typeof r!=='object') ||
        [c.plain_summary,c.evidence_summary,c.falsifiable_question,c.short_label].some(v=>v!=null && typeof v!=='string') ||
        (c.patch && (!str(c.patch.old_text) || typeof c.patch.new_text!=='string')))
      throw Error('核查点缺少有效证据结构或无法对应原文。');
    seen.add(c.claim_id);
  }
}
async function buildTask(records, chapter, demo) {
  const lines = chapter?.replace(/^\uFEFF/,'').split(/\r?\n/);
  if (!lines && records.length!==1) throw Error('合并多份结果需要选择同版章节Markdown。');
  const sections = [], points = [];
  for (const record of records) {
    const t = record.trace;
    validateTrace(t);
    const offset = !lines ? 0 : demo ? demo.metadata.source_line_start-1 : sectionOffset(t,lines);
    const copy = demo ? await editionFor(t) : {};
    const id = await fingerprint([demo?.metadata.source_revision,t,record.patch_rechecks]);
    const section = {t,offset, start:offset+t.paragraphs[0].line_start, end:offset+t.paragraphs.at(-1).line_end};
    sections.push(section);
    for (const c of t.claims) {
      const p = t.paragraphs.find(p=>p.pid===c.pid);
      const quoteAt=p.text.indexOf(c.highlight_span);
      const line=offset+p.line_start+p.text.slice(0,quoteAt).split('\n').length-1;
      const review=record.ai_review?.[c.claim_id];
      points.push({c,p,t,line,copy:copy[c.claim_id]||{},review,
        label:copy[c.claim_id]?.label || c.short_label || review?.title || (record.metadata?'核查点 '+c.claim_id:c.highlight_span.slice(0,20)), key:id+':'+c.claim_id,
        recheck:record.patch_rechecks?.[c.claim_id] || c.patch?.reverify_status});
    }
  }
  sections.sort((a,b)=>a.start-b.start);
  if (sections.some((s,i)=>i && s.start<=sections[i-1].end)) throw Error('两份记录的段落重叠，请分开审阅。');
  points.sort((a,b)=>a.line-b.line);
  points.forEach((p,i)=>p.index=i);
  const title = sections[0].t.chapter_title;
  return {sections,points,lines,demo,title};
}

function archiveRows() {
  const entries = JSON.parse(localStorage.getItem(historyKey)||'[]');
  if (!Array.isArray(entries)) throw Error('归档记录格式有误');
  return entries;
}
function refreshDecisions() {
  let records;
  try { records = archiveRows(); }
  catch { notice('无法读取浏览器归档，请检查本地存储设置。'); return; }
  for (const p of task.points) p.saved = records.find(r=>r.key===p.key);
}
function saveDecision() {
  const p=current, draft=drafts.get(p.key);
  if (!draft?.action) return;
  const latest=rechecks.get(p.key);
  const entry = {key:p.key,title:p.t.chapter_title, label:p.label,verdict:p.c.final_verdict,
    time:new Date().toISOString(), action:draft.action,reason:draft.reason.trim(),
    sample:task.experiment?.id||task.demo?.metadata.sample_id, recheck:latest?.status||p.recheck};
  try { localStorage.setItem(historyKey,JSON.stringify([entry,...archiveRows()])); }
  catch { notice('归档失败，裁定仍保留在当前页面。'); return; }
  drafts.delete(p.key);
  refreshDecisions();
  updateQueue();
  renderDecision();
  notice('裁定已归档至本机浏览器，教材原文保持不变。');
}
function showHistory() {
  let rows;
  try { rows=archiveRows(); } catch {notice('无法读取本地归档。');return;}
  const list=$('entries');
  list.replaceChildren(el('p',rows.length?'保存在当前浏览器，按裁定时间排列。':'还没有归档记录。'));
  for (const r of rows) {
    const box=el('section');
    box.append(el('strong',r.action+' · '+r.label),el('p',r.title+'　'+r.verdict),
      el('p',r.reason||'未填写理由'),el('time',new Date(r.time).toLocaleString('zh-CN')));
    if (r.recheck) box.append(el('span',' · 复验 '+r.recheck));
    const source = r.sample || [...imports].find(([,v])=>v.points.some(p=>p.key===r.key))?.[0];
    if (source) box.append(button('查看证据',()=>{
      $('archive').close();
      openTask(source,r.key);
    }));
    else box.append(el('p','重新打开相同的审校文件可查看证据。'));
    list.append(box);
  }
  $('archive').showModal();
}

// Keep math intact through Markdown parsing. Mark a whole formula if only part was cited.
const mathRE=/\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$(?!\$)[^\n$]+?(?<!\\)\$/g;
function markdown(source, points=[]) {
  let text=points.length||!Formula.prepare?String(source??''):Formula.prepare(source);
  const math=[...text.matchAll(mathRE)];
  const ranges=[];
  for (const p of points) {
    const quote=p.c.highlight_span;
    let start=text.indexOf(quote);
    if (start<0) continue;
    if (text.indexOf(quote,start+1)>=0) {
      if (!Number.isInteger(p.c.claim_start)) continue;
      start=[...text].slice(0,p.c.claim_start).join('').length;
      if (!text.startsWith(quote,start)) continue;
    }
    let end=start+quote.length;
    for (const m of math) {
      if (m.index<end && m.index+m[0].length>start) {
        start=Math.min(m.index,start);
        end=Math.max(m.index+m[0].length,end);
      }
    }
    const shared = ranges.find(r=>r.start<end && r.end>start);
    if (shared) {
      p.sharedWith=shared.p;
      continue;
    }
    start+=text.slice(start,end).match(/^(?:[-*>] |\d+\. )/)?.[0].length||0;
    ranges.push({start,end,p});
  }
  const token='AR'+crypto.randomUUID().replaceAll('-','');
  for (const {start,end,p} of ranges.sort((a,b)=>b.start-a.start)) {
    text=text.slice(0,start)+token+'A'+p.index+'Z'+text.slice(start,end)+token+'B'+p.index+'Z'+text.slice(end);
  }
  const formulas=[];
  text=text.replace(mathRE,m=>token+'M'+(formulas.push(m)-1)+'Z');
  const node=el('div',null,'prose');
  const html=marked.parse(text).replace(new RegExp(token+'([ABM])(\\d+)Z','g'),(_,kind,i)=>{
    if (kind==='M') return el('span',formulas[i]).innerHTML;
    return kind==='A'?'<mark data-index="'+i+'">':'</mark>';
  });
  node.innerHTML=DOMPurify.sanitize(html,{ALLOWED_TAGS:['h1','h2','h3','h4','h5','h6','b','i','p','ol','ul','li',
    'table','thead','tbody','th','tr','td','blockquote','mark','strong','em','code','pre','br','hr','sub','sup','del','s'],
    ALLOWED_ATTR:['start','data-index'],ALLOW_DATA_ATTR:false});
  Formula.render(node,!points.length);
  return node;
}
function jump(node) {
  if (!node) return;
  const book=$('book');
  book.scrollTop+=node.getBoundingClientRect().top-book.getBoundingClientRect().top-book.clientHeight*.32;
}
function renderBook() {
  const book=$('book');
  book.replaceChildren();
  const content=el('div',null,'content');
  const lines=task.lines;
  let cursor=0;
  for (const s of task.sections) {
    if (lines) content.append(markdown(lines.slice(cursor,s.start-1).join('\n')));
    for (const p of s.t.paragraphs) {
      const hits=task.points.filter(q=>q.p===p);
      const block=el('div',null,'paragraph');
      const prose=markdown(p.text,hits);
      block.append(prose);
      if (hits.length) {
        const pins=el('div',null,'pins');
        for (const hit of hits) {
          const pin=button(hit.index+1,()=>select(hit),hit.c.final_verdict);
          pin.setAttribute('aria-label','审阅 '+hit.label);
          pins.append(pin);
          hit.pin=pin;
          hit.block=block;
          const mark=prose.querySelector('mark[data-index="'+(hit.sharedWith||hit).index+'"]');
          hit.mark=mark;
          if (mark && !hit.sharedWith) {
            mark.className=hit.c.final_verdict;
            mark.title=hit.label;
            mark.onclick=()=>select(hit);
          }
        }
        block.append(pins);
      }
      content.append(block);
    }
    cursor=s.end;
  }
  if (lines) content.append(markdown(lines.slice(cursor).join('\n')));
  book.append(content);
  const headings=[...book.querySelectorAll('h1,h2,h3,h4')];
  $('toc').replaceChildren(...headings.map(h=>{
    const b=button(h.innerText,()=>{closePanels();jump(h);},h.tagName);
    if (task.sections.some(s=>s.t.chapter_title.includes(h.innerText))) b.classList.add('covered');
    return b;
  }));
  $('catalog').hidden=!headings.length;
  const meta=task.demo?.metadata;
  book.scrollTop=0;
  $('heading').textContent=task.sections.length>1 ? (headings[0]?.innerText||task.title) : task.title;
  $('heading').title=$('heading').textContent;
  Formula.render($('heading'),false);
  $('desk').href=meta?'/#'+meta.sample_id:'/';
  const run=task.experiment;
  $('version').textContent=run?'V3.2-EA开发回测 · '+sources[sourceOf(run)]+' · '+run.id.slice(-3):
    (meta?.archive?'开发回放 · 关闭思考':meta?.live?'在线审校 · 本次输入':meta?'早期演示 · '+meta.source_revision:'本地导入')+(lines?'　整章阅读 · 核查'+task.sections.length+'节':'　仅核查小节');
  $('version').title=run?run.model+' · '+run.id+' · SHA256 '+run.sha256:'';
  $('partner').hidden=!run?.pair;
  $('partner').textContent=run?.side==='before'?'看修正版':'看含错版';
  $('no-claims').hidden=task.points.length>0;
  $('legend').replaceChildren(...Object.keys(statusNames).map(v=>{
    const count=task.points.filter(p=>p.c.final_verdict===v).length;
    return el('span',statusNames[v]+' '+count,v);
  }));
}

function filtered() {
  const f=$('filter').value;
  return task.points.filter(p=>f==='all'||(f==='open'&&!p.saved)||p.c.final_verdict===f);
}
function updateQueue() {
  const rows=filtered(),total=task.points.length;
  const n=task.points.filter(p=>p.saved).length;
  $('done').textContent='已归档 '+n+' / '+total;
  $('percent').textContent=(total?Math.round(100*n/total):0)+'%';
  $('progress').max=total||1;
  $('progress').value=n;
  $('queue').replaceChildren(...rows.map(p=>{
    const b=button(null,()=>select(p),'item '+p.c.final_verdict);
    b.setAttribute('aria-pressed',String(p===current));
    b.append(el('b',p.index+1),el('strong',p.label),el('span',(p.saved?p.saved.action+' · ':'')+'第'+p.line+'行'));
    return b;
  }));
  if (!rows.length) $('queue').append(el('p',total?'没有匹配项':'本节未提取核查点'));
  const i=rows.indexOf(current);
  $('position').textContent=i<0?'— / '+rows.length:(i+1)+' / '+rows.length;
  $('prev').disabled=i<=0;
  $('next').disabled=i+1>=rows.length;
}
function details(title,...children) {
  const d=el('details');
  d.append(el('summary',title),...children);
  return d;
}
function checksOf(r) {
  try {
    const list=JSON.parse(r.tool_output_summary).result.checks;
    if (Array.isArray(list)) return list.filter(x=>x && x.lhs!=null && x.rhs!=null);
  } catch {}
  return [];
}
function difference(check) {
  const numeric = x=>{
    const [a,b=1]=String(x).split('/');
    return Number(a)/Number(b);
  };
  const l=numeric(check.lhs), r=numeric(check.rhs);
  if (check.legal===false || !Number.isFinite(l) || !Number.isFinite(r)) return false;
  const tol=1e-9*Math.max(1,Math.abs(l),Math.abs(r));
  return check.relation==='eq' ? Math.abs(l-r)>tol :
    check.relation==='le' ? l-r>tol : check.relation==='ge' && r-l>tol;
}
function showChecks(checks, preferDifference=false, captions) {
  const view=el('div',null,'checks');
  let index=preferDifference?Math.max(0,checks.findIndex(difference)):0;
  const body=el('div');
  function render() {
    const check=checks[index];
    const columns=el('div',null,'values'+(difference(check)?' different':''));
    const [lhs,rhs,caption]=captions?.[index]||['左式','右式'];
    for (const [name,value] of [[lhs,check.lhs],[rhs,check.rhs]]) {
      const cell=el('div');
      const number=el('strong',String(value));
      if (/^-?\d+\/\d+$/.test(String(value))) Formula.render(number);
      cell.append(el('span',name),number);
      columns.append(cell);
    }
    const label=el('p',caption||check.label);
    const params=el('div',null,'params');
    for (const [k,v] of Object.entries(check.case_params||{})) {
      params.append(el('code',k+' = '+(typeof v==='object'?JSON.stringify(v):v)));
    }
    if (check.legal===false) params.prepend(el('b','输入不符合前提'));
    body.replaceChildren(columns,label,params);
    for (const [i,b] of Array.from(nav.children).entries()) b.setAttribute('aria-pressed',String(i===index));
  }
  const head=el('div',null,'row'), nav=el('div',null,'cases');
  for (let i=0;i<checks.length;i++) nav.append(button(i+1,()=>{index=i;render();}));
  head.append(el('h3','计算对照'),nav);
  view.append(head,body);
  render();
  return view;
}
function traceView(p) {
  const {c,t}=p;
  const view=el('div',null,'steps');
  const step=(title,...items)=>{
    const s=el('section');
    s.append(el('h3',title),...items);
    view.append(s);
  };
  step('提出问题',markdown(c.falsifiable_question||c.highlight_span));
  const anchors=[...(t.context_anchors||[]),...(t.manual_context_hits||[])].filter(a=>
    a.pid===c.context_anchor_pid||a.cited_by?.includes(c.claim_id));
  if (anchors.length) step('对照同版前文',...anchors.map(a=>details(a.section_heading||a.pid,markdown(a.text))));
  if (!c.ledger_rounds.length) step('没有完整运行记录');
  c.ledger_rounds.forEach((r,i)=>{
    const tool={PYTHON_SANDBOX:'沙箱验算',CROSS_SECTION_SEARCH:'检索前文',AUTHORITY_SEARCH:'查阅来源'};
    step('第'+(i+1)+'轮 · '+(tool[r.action_type]||'取证'),markdown(r.experiment_summary||r.action_type),
      details('输入与执行记录',el('pre',JSON.stringify(r.tested_params,null,2)),el('pre',r.code_or_query),
        el('pre',r.tool_output_summary)));
    const checks=checksOf(r);
    if (checks.length) view.lastChild.append(showChecks(checks));
    step(i<c.ledger_rounds.length-1?'审计反馈 · 继续补查':'审计意见',markdown(r.auditor_note||r.outcome_summary||'未记录'));
  });
  return view;
}
function patchView(p) {
  const patch=p.c.patch;
  const box=el('div',null,'patch');
  if (!patch) {
    box.append(el('p',p.recheck==='NEEDS_MANUAL_PATCH'?'需人工修改，未生成可复验的修订。':'这条核查记录没有修订文本。'));
    return box;
  }
  box.append(el('h3','原文'),markdown(patch.old_text),el('h3','建议修订'),markdown(patch.new_text));
  const label=recheckLabels;
  box.append(el('p','记录中的复验结果 · '+(label[p.recheck]||'未记录')));
  if (task.demo?.reverify_available.includes(p.c.claim_id)) {
    const sample_id=task.demo.metadata.sample_id;
    const run=button('在本机复验修订',async()=>{
      run.disabled=true;
      output.textContent='正在沙箱中执行…';
      try {
        const result=await fetchJSON('/api/reverify_patch',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({sample_id,claim_id:p.c.claim_id})});
        rechecks.set(p.key,result);
        show(result);
      } catch {output.textContent='复验未完成，请检查本地沙箱。';}
      finally {run.disabled=false;}
    },'primary');
    const output=el('div');
    function show(result) {
      output.replaceChildren(el('p','本次复验'+(label[result.status]||'未完成')+' · '+result.coverage+'组有效算例'));
      if (result.result?.checks?.length) output.append(showChecks(result.result.checks));
    }
    if (rechecks.has(p.key)) show(rechecks.get(p.key));
    box.append(run,output);
  }
  return box;
}
function renderEvidence(p) {
  const {c}=p;
  const panel=$('evidence');
  const title=el('div',null,'finding '+c.final_verdict);
  const header=el('div',null,'row');
  header.append(el('span',statusNames[c.final_verdict]+' · '+c.final_verdict,'badge'),el('span','第'+p.line+'行'));
  const summaryText=task.experiment?c.falsifiable_question:claimSummary(c,p.copy,false);
  title.append(header,el('h2',p.label),markdown(summaryText));
  const tabs=el('div',null,'tabs');
  const area=el('div',null,'area');
  function summary() {
    const box=el('div');
    if(p.review) box.append(details('AI初核 · '+p.review.category,markdown(p.review.reason)));
    if ((task.experiment || task.demo?.metadata.archive) && p.recheck) box.append(el('p','修订复验 · '+(recheckLabels[p.recheck]||'未记录'),'review-status'));
    const checks=checksOf(c.ledger_rounds.at(-1)||{});
    if (checks.length) box.append(showChecks(checks,c.final_verdict==='ERROR',p.copy.captions));
    const replay=replayFor(p);
    if (replay) {
      const link=el('a','▶　回放这次核查','play');
      link.href=replay;
      link.target='_blank';
      link.rel='noopener';
      box.prepend(link);
    }
    box.append(el('h3','判断依据'),markdown(c.evidence_summary||c.falsifiable_question||'请人工核对原文。'),
      details('查看原句',markdown(c.highlight_span)));
    return box;
  }
  const views=[['证据',summary],['取证过程',()=>traceView(p)],['修订对照',()=>patchView(p)]];
  for (const [name,make] of views) {
    const b=button(name,()=>{
      for (const child of tabs.children) child.setAttribute('aria-pressed',String(child===b));
      area.replaceChildren(make());
    });
    tabs.append(b);
  }
  panel.replaceChildren(title,tabs,area);
  tabs.firstChild.click();
  panel.scrollTop=0;
}
function renderDecision() {
  const p=current;
  $('decision').hidden=!p;
  if (!p) return;
  const draft=drafts.get(p.key);
  $('saved').textContent=p.saved?'已归档 · '+p.saved.action:'';
  $('reason').value=draft?.reason??p.saved?.reason??'';
  for (const b of $('actions').children) {
    b.setAttribute('aria-pressed',String(draft?.action===b.dataset.action));
    b.onclick=()=>{
      drafts.set(p.key,{action:b.dataset.action,reason:$('reason').value});
      renderDecision();
    };
  }
  $('reason').oninput=()=>drafts.set(p.key,{action:draft?.action,reason:$('reason').value});
  $('save').hidden=!draft?.action;
  if (draft?.action) $('save').textContent='确认归档 · '+draft.action;
}
function closePanels() {
  document.body.classList.remove('menu-open','detail-open');
}
function replayFor(p) {
  if (!p) return null;
  if ((task.experiment || task.demo?.metadata.live || task.demo?.metadata.archive) && p.c.ledger_rounds.length)
    return '/replay.html#'+task.id+'/'+p.c.claim_id;
  if (!task.demo) return null;
  const links={'dev_pos_05_c376ac7:C04':'/replay.html','dev_neg_01:C03':'/replay.html#probability'};
  return links[p.t.section_id+':'+p.c.claim_id];
}
function select(p, open=true) {
  current=p;
  if (task.experiment || task.demo?.metadata.live || task.demo?.metadata.archive) {
    const hash=task.id+(p?'/'+p.c.claim_id:'');
    history.replaceState(null,'',location.pathname+'#'+hash);
  }
  const replay=replayFor(p);
  $('replay-link').href=replay||'/replay.html';
  $('replay-link').title=replay?'回放当前核查':'当前核查没有回放，查看演示案例';
  closePanels();
  if (open && p) document.body.classList.add('detail-open');
  if (p && !filtered().includes(p)) $('filter').value='all';
  for (const point of task.points) {
    point.pin.classList.toggle('active',point===p);
    point.mark?.classList.toggle('active',point.mark===p?.mark);
    point.block.classList.toggle('active',point.block===p?.block);
  }
  updateQueue();
  $('locate').disabled=!p;
  if (p) {renderEvidence(p);jump(p.mark||p.block);}
  else $('evidence').replaceChildren(el('p','暂无匹配的核查点。可从顶部「运行回放」查看演示案例。'));
  renderDecision();
}
function listSections(source,id) {
  const list=$('samples');
  list.replaceChildren();
  if(source==='demo'){
    for(const r of demos) list.add(new Option((r.live?'在线 · ':r.archive?'开发回放 · ':'')+r.title,r.sample_id));
    for(const [key,r] of imports) list.add(new Option('导入 · '+r.title,key));
  }else{
    for(const r of experiments.values()) if(sourceOf(r)===source)
      list.add(new Option(r.id.slice(-3)+' · '+r.title+(r.count?'':'（未选出）'),r.id));
  }
  $('dataset').value=source;
  if(id) list.value=id;
}
async function load(id,key,claimId) {
  const ticket=++request;
  let result=imports.get(id);
  if (experimentID(id)) {
    const data=await fetchJSON('/api/experiments/'+id);
    if(data.metadata.id!==id || data.metadata.sha256!==experiments.get(id)?.sha256)
      throw Error('实验记录已变化，请刷新页面。');
    result=await buildTask([data]);
    result.experiment=data.metadata;
  }
  if (!result) {
    const data=await fetchJSON('/api/edition/'+encodeURIComponent(id))
      .catch(()=>fetchJSON('/api/trace/'+encodeURIComponent(id)));
    result=await buildTask([{trace:data.agent}],data.chapter,data);
  }
  if (ticket!==request) return;
  task=result;
  task.id=id;
  listSections(result.experiment?sourceOf(result.experiment):'demo',id);
  $('samples').disabled=false;
  $('filter').value='all';
  history.replaceState(null,'',location.pathname+(task.demo||task.experiment?'#'+id:''));
  refreshDecisions();
  renderBook();
  const target=task.points.find(p=>key?p.key===key:p.c.claim_id===claimId);
  const p=target||task.points.find(p=>task.demo?.reverify_available.includes(p.c.claim_id))||
    task.points.find(p=>p.c.final_verdict==='ERROR')||task.points.find(p=>p.c.final_verdict==='NEEDS_HUMAN')||task.points[0];
  select(p,!!target);
  if (key && !target) notice('记录已更新，未自动应用旧裁定。');
  if (task.demo && !task.demo.metadata.live && !task.demo.metadata.section_only && !task.lines) notice('同版完整教材不可用，当前显示核查原文。');
  document.fonts.ready.then(()=>{if (ticket===request && current===p) jump(p?.mark||p?.block);});
}
function openTask(id,key,claimId) {
  pending=load(id,key,claimId).catch(()=> {
    listSections(task?.experiment?sourceOf(task.experiment):'demo',task?.id);
    notice('无法载入核查记录，请确认工作台服务和数据版本。');
  });
}
$('import').onclick=async()=>{
  const files=Array.from($('json').files);
  const md=$('md').files[0];
  $('problem').textContent='';
  $('import').disabled=true;
  try {
    if (!files.length) throw Error('请选择已完成的JSON记录。');
    const records=await Promise.all(files.map(async file=>{
      const data=JSON.parse((await file.text()).replace(/^\uFEFF/,''));
      if (data.status!=='COMPLETE'||!data.trace||!data.patch_rechecks) throw Error('请选择agent目录中状态为COMPLETE的结果。');
      return {trace:data.trace,patch_rechecks:data.patch_rechecks};
    }));
    const result=await buildTask(records,await md?.text());
    const id='local-'+crypto.randomUUID();
    imports.set(id,result);
    await load(id);
    $('importer').close();
    $('json').value=$('md').value='';
  } catch (e) { $('problem').textContent=e instanceof SyntaxError?'JSON格式无法解析。':e.message; }
  finally { $('import').disabled=false; }
};
$('save').onclick=saveDecision;
$('history').onclick=showHistory;
$('open-import').onclick=()=>$('importer').showModal();
$('menu').onclick=()=>document.body.classList.toggle('menu-open');
$('back').onclick=()=>{closePanels();jump(current?.mark||current?.block);};
$('locate').onclick=()=>{closePanels();jump(current?.mark||current?.block);};
$('samples').onchange=()=>openTask($('samples').value);
$('dataset').onchange=()=>{
  listSections($('dataset').value);
  openTask($('samples').value);
};
$('partner').onclick=()=>openTask(task.experiment.pair);
$('filter').onchange=()=>{
  const menu=document.body.classList.contains('menu-open');
  select(filtered()[0],false);
  if (menu) document.body.classList.add('menu-open');
};
$('prev').onclick=()=>select(filtered()[filtered().indexOf(current)-1]);
$('next').onclick=()=>select(filtered()[filtered().indexOf(current)+1]);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!document.querySelector('dialog[open]'))closePanels();});
window.addEventListener('storage',e=>{
  if (task && e.key===historyKey) {refreshDecisions();updateQueue();renderDecision();}
});

let demos=[];
async function init() {
  const [list,runs]=await Promise.all(['/api/samples','/api/experiments'].map(url=>fetchJSON(url).catch(()=>[])));
  demos=list;
  if(Array.isArray(runs)) for (const r of runs) if(experimentID(r.id)) experiments.set(r.id,r);
  for (const [source,title] of Object.entries(sources)){
    const count=[...experiments.values()].filter(r=>sourceOf(r)===source).length;
    if (count) $('dataset').add(new Option('EA · '+title+' ('+count+')',source));
  }
  const [hash,claim]=location.hash.slice(1).split('/');
  const fallback=experiments.get('bme-section_043')?.id||list.find(r=>r.sample_id==='dev_pos_05_c376ac7')?.sample_id||list[0]?.sample_id||experiments.keys().next().value;
  const id=experiments.has(hash)||list.some(r=>r.sample_id===hash)?hash:fallback;
  if (!id) throw Error('没有可用的记录');
  await load(id,null,claim);
  window.addEventListener('hashchange',()=>{
    const [next,point]=location.hash.slice(1).split('/');
    if (experiments.has(next)||list.some(r=>r.sample_id===next))
      openTask(next,null,point);
  });
  if (experimentID(hash) && id!==hash) notice('指定的实验记录不可用，已切换至其他小节。');
}
const ready=init();
let pending=ready;
$('replay-link').onclick=async event=>{
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  const loading=pending;
  await loading.catch(()=>{});
  if (loading===pending) location.assign($('replay-link').href);
};
ready.catch(()=>notice('示例暂时不可用，仍可导入本地审校结果。'));
