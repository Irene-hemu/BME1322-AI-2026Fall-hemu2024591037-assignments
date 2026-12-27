'use strict';

// Narration is editorial. The quoted text, program and checks come from saved traces.
const $ = id => document.getElementById(id);
const cases = [
  {sample:'dev_pos_05_c376ac7', claim:'C04', verdict:'ERROR'},
  {sample:'dev_neg_01', claim:'C03', verdict:'VERIFIED'}
];
const buttons = [...$('cases').children];
let current, index, frame, elapsed, last, rate = 1, loading = 0;

function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}

function math(text, cls) {
  const el = node('div', Formula.prepare(text), cls);
  Formula.render(el, true);
  return el;
}

function paper(title, ...content) {
  const el = node('section', null, 'paper');
  el.append(node('div', title, 'caption'), ...content);
  return el;
}

function equation(tex) {
  return math('$$' + tex + '$$', 'equation');
}

function snippet(round, from, to, highlight) {
  const pre = node('pre', null, 'snippet');
  round.code_or_query.split('\n').slice(from, to).forEach((line, i) => {
    const row = node('span', line, highlight.includes(i+from+1) ? 'focus' : '');
    row.dataset.line = i + from + 1;
    pre.append(row);
  });
  return pre;
}

function table(headings, rows) {
  const grid = node('table');
  for (const [i, row] of [headings, ...rows].entries()) {
    const tr = grid.insertRow();
    for (const cell of row) tr.append(node(i ? 'td' : 'th', cell));
  }
  return grid;
}

function learning({claim, context, rounds, checks}) {
  const [target, update, control] = checks[0];
  const params = target.case_params;
  const value = check => [check.lhs, check.rhs].map(x => String(Number(x)));
  const [left, right] = value(target);
  const formula = claim.highlight_span.split('$')[1];
  if (!formula || !context.text.includes('真实终止时目标为') ||
      !params.terminated || control.case_params.terminated !== false ||
      left === right || Number(control.lhs) !== Number(control.rhs) ||
      claim.patch?.reverify_status !== 'VERIFIED') throw Error('Unexpected experiment');
  return [
    ['定位原句', 'Decomposer', '回合结束后，|还要算下一步吗？',
      'Agent从教材中选出一条采样公式。它把本次奖励和下一步的估值加在一起，却没有说明回合结束时怎么办。',
      paper('9.2.4　算法特性　/　'+claim.pid,
        node('p', claim.highlight_span.split('$')[0].trim()), equation(formula),
        node('p', claim.highlight_span.split('$')[2]+'。')), '教材原句'],
    ['提出疑问', 'Decomposer', '前文说的“终止”，|在这里还适用吗？',
      '同章前文区分了两种情况。真正终止时只取奖励。如果只是到了采样时限，任务还能继续，就要保留下一步的估值。',
      paper('同章前文　/　第'+context.line_start+'行',
        math(context.text.split('；')[0].split('。').at(-1), 'rule'),
        node('p','对照原句，终止时还会多读这一项'),
        equation(String.raw`\gamma \max_{a'} Q(s_{t+1},a')`)), '前文约束'],
    ['设计实验', 'Executor', '用同一组数，|分别算两种目标',
      '把奖励设为'+params.reward+'，折扣系数设为'+params.gamma+'。故意在终止态表里留下'+params.Q_terminal_init+'，就能测出程序有没有多读一次表。',
      snippet(rounds[0], 1, 10, [7,9]), 'Python脚本节选'],
    ['沙箱验算', 'Sandbox', '只在真正终止时，|两边差了'+(Number(left)-Number(right))+'分',
      '直接代入得到'+left+'，按前文只取奖励得到'+right+'。再看非终止对照，两种写法又给出了相同的目标。',
      paper('沙箱输出　/　目标值对照', node('strong',left+' ≠ '+right,'difference'),
        table(['转移','直接代入','按前文'],[['真正终止',...value(target)],['任务继续',...value(control)]])), '计算结果'],
    ['审计结论', 'Auditor', '需要补上|真正终止的条件',
      '审计器判定原句漏写了终止条件。修订后，任务继续时仍保留下一步估值，真正终止时只取奖励。原测试用例复验通过。',
      paper('修订建议　/　已通过记录中的复验',
        math(claim.patch.new_text,'revision'),
        math('终止时更新后的Q值　$'+value(update).join(' \\to ')+'$','change')), '修订与复验']
  ];
}

function probability({claim, context, rounds, checks}) {
  const [first, second] = checks;
  if (!rounds[0].auditor_note.includes('[gate:') || second.length < 3 ||
      !context.text.includes('0.348') || !claim.highlight_span.includes('0.35')) throw Error('Unexpected rounding data');
  const fraction = first[0].lhs;
  const target = first[0].rhs;
  // The sandbox records exact fractions even after rounding to two decimal places.
  function decimal(check) {
    const [a,b=1] = check.lhs.split('/').map(Number);
    if (a/b !== Number(check.rhs)) throw Error('Unexpected comparison');
    return (a/b).toFixed(2);
  }
  return [
    ['定位原句', 'Decomposer', '同一个概率，|为什么有两个数？',
      '教材先算出发烧时感染的概率，下一段却换了一个数字。Agent把这两处放在一起核对。',
      paper('5.1.2　边缘化与条件概率',
        node('p',context.pid+'　由联合概率计算'),equation(context.text.split(' = ').at(-1).replaceAll('$','')),
        node('p',claim.pid+'　已知发烧时'), equation(claim.highlight_span.split('$')[1])), '相邻两段'],
    ['确定精度', 'Decomposer', '先统一精度，|再判断有没有矛盾',
      '后一句用了约等号。Agent要核对的是，精确值和上一段的近似值分别保留两位小数后，能否得到同一个结果。',
      paper('待核对的问题',node('p','从精确值保留两位小数'),equation('\\frac{0.08}{0.23} \\approx '+target+' \\;?'),
        node('p','从前一段的近似值保留两位小数'),equation('0.348 \\approx '+target+' \\;?')), '四舍五入'],
    ['首次验算', 'Executor', '用分数算一次，|避免浮点误差',
      '执行器先用分数算出精确值'+fraction+'，再用整数商和余数做四舍五入。第一轮的两个计算都得到'+target+'。',
      snippet(rounds[0], 10, 20, [17,20]), 'Python脚本节选'],
    ['退回补查', 'Auditor', '数字对上了，|为什么还要再查？',
      '第一轮的几次计算用了同一组概率。系统要求核对符号关系，并提供多组有效算例。这一轮没有通过检查。',
      paper('第一轮　/　证据不足',table(['起点','保留两位','原文'], [[fraction,decimal(first[1]),first[1].rhs],['0.348',decimal(first[2]),first[2].rhs]]),
        node('div','退回执行器，补充不同的输入','change retry')), '审计反馈'],
    ['更换输入', 'Executor', '改变发烧人群占比，|保持组内比例',
      '第二轮把分子和分母一起放大或缩小。执行器对三组输入分别计算条件概率，再核对四舍五入的结果。',
      paper('第二轮　/　沙箱结果',table(['同时感染和发烧','发烧','保留两位'],second.slice(0,3).map(c=>
        [c.case_params.P_tt,c.case_params.P_fever,decimal(c)]))), '三组对照'],
    ['审计结论', 'Auditor', '精度不同，|两处表述一致',
      '审计器确认原文无需修改。三组输入的比值都是8/23，所以这次只核实了教材中的算例，其他舍入边界还没测过。',
      paper('第二轮　/　核验通过',node('p','同一个条件概率'), equation('\\frac{8}{23}=0.347826\\ldots'),
        table(['保留三位小数','保留两位小数'],[['0.348',target]])), '核验结果']
  ];
}

function archivedScenes({claim,context,rounds,recheck}) {
  const verdict={ERROR:'发现错误',VERIFIED:'检验通过',NEEDS_HUMAN:'待人工复核'};
  const status={VERIFIED:'复验通过',FAILED:'复验未通过',NEEDS_MANUAL_PATCH:'需人工修改',PENDING:'待复验'};
  const scenes=[['定位原句','拆解器','要核查什么？',claim.falsifiable_question,paper('教材原句 · '+claim.pid,
    math(claim.highlight_span)), '原文定位',1]];
  if(context && context.pid!==claim.pid) scenes.push(['对照前文','拆解器','核对关联段落','对照同版教材中引用的定义与条件。',
    paper('关联段落 · '+context.pid,math(context.text)),'引用上下文',1]);
  for (const r of rounds) {
    const result=JSON.parse(r.tool_output_summary).result;
    const checks=result?.checks||[];
    const code=node('pre',r.code_or_query);
    scenes.push(['验证脚本','执行器','怎样验证？',r.experiment_summary||claim.falsifiable_question,
      paper('已保存的Python脚本',code),'只读回放',r.round_id]);
    const rows=checks.map(c=>[({eq:'是否相等',le:'左式是否不大于右式',ge:'左式是否不小于右式'})[c.relation]||c.relation,c.lhs,c.rhs]);
    const values=rows.length?table(['核查问题','左式','右式'],rows):node('pre',JSON.stringify(result,null,2));
    Formula.render(values);
    scenes.push(['沙箱结果','沙箱','计算得到什么？',r.outcome_summary||result?.notes||'输入参数和完整输出见原记录。',
      paper('沙箱输出',values),'计算结果',r.round_id]);
    scenes.push(['审计意见','审计器',r===rounds.at(-1)?verdict[claim.final_verdict]:'继续补查',
      claim.evidence_summary,paper('审计记录',math(r.auditor_note||'未记录')),'审计意见',r.round_id]);
  }
  if(recheck) scenes.push(['修订复验','修订记录',status[recheck]||recheck,
    recheck==='VERIFIED'?'修订通过了记录中的测试，仍需核对假设。':recheck==='FAILED'?'这次修订未通过记录中的测试。':'请维护者核对原文并处理修订。',
    claim.patch?paper('修订建议',math(claim.patch.new_text)):paper('待修改的原句',math(claim.highlight_span)),
    '修订与复验',rounds.at(-1).round_id]);
  return scenes;
}

async function readExperiment(id,claimId) {
  const sample=id.startsWith('live-') || id.startsWith('demo_');
  const response=await fetch((sample?'/api/trace/':'/api/experiments/')+id);
  if(!response.ok) throw Error('Missing archive');
  const record=await response.json();
  const {metadata}=record, trace=sample?record.agent:record.trace;
  const claim=trace.claims.find(c=>c.claim_id===claimId);
  if (!claim?.ledger_rounds.length || (sample?metadata.sample_id:metadata.id)!==id) throw Error('No recorded round');
  const context=[...(trace.context_anchors||[]),...trace.paragraphs].find(p=>p.pid===claim.context_anchor_pid);
  const data={claim,context,rounds:claim.ledger_rounds,metadata,
    recheck:sample?claim.patch?.reverify_status:record.patch_rechecks[claimId]};
  $('edition').textContent=metadata.archive?'开发回放 · 关闭思考 · '+claimId:
    metadata.live?'在线审校 · '+claimId:'V3.2-EA开发回测 · '+metadata.source.toUpperCase()+' '+id.slice(-3)+' · '+claimId;
  $('chapter').href=$('return-run').href='/chapter.html#'+id+'/'+claimId;
  $('return-run').hidden=false;
  $('cases').hidden=true;
  $('player').classList.add('archived');
  return {...data,scenes:archivedScenes(data)};
}

function showRecord() {
  pause();
  const {claim, context, rounds, metadata} = current;
  const article = $('record').querySelector('article');
  article.replaceChildren(node('p',[metadata.id||metadata.sample_id, claim.claim_id, metadata.model].join(' · ')),
    node('h3','教材原句 · '+claim.pid),math(claim.highlight_span));
  if(context) article.append(node('h3','关联段落 · '+context.pid),math(context.text));
  article.append(node('h3','核验问题'),math(claim.falsifiable_question));
  for (const r of rounds) {
    const details = node('details');
    details.append(node('summary','查看完整脚本和沙箱输出'),node('pre',r.code_or_query),
      node('pre',JSON.parse(r.tool_output_summary).raw_stdout||r.tool_output_summary));
    article.append(node('h3','第'+r.round_id+'轮 · '+r.experiment_summary),details,node('p',r.auditor_note));
  }
  article.append(node('h3','最终判定 · '+claim.final_verdict),math(claim.plain_summary||claim.evidence_summary));
  if (claim.patch) article.append(math(claim.patch.new_text));
  if (current.recheck||claim.patch) article.append(node('p','修订复验 · '+(current.recheck||claim.patch.reverify_status)));
  if (metadata.sha256) article.append(node('p','记录SHA256 · '+metadata.sha256));
  $('record').showModal();
  article.scrollTop = 0;
}

const duration = 8000;
function progress() {
  $('progress').style.transform = 'scaleX('+((index + elapsed / duration) / current.scenes.length)+')';
}

function render(step) {
  index = step;
  elapsed = 0;
  const [,role,title,body,content,caption] = current.scenes[step];
  const copy = node('div', null, 'copy');
  const heading = node('h2');
  const [first,second] = title.split('|');
  heading.append(first, node('br'),node('span',second));
  const round = current.scenes[step][6] ?? (current.rounds.length === 1 || step < 4 ? 1 : 2);
  const formatted=current.metadata.id||current.metadata.live||current.metadata.archive;
  const description=node('p',formatted?Formula.prepare(body):body);
  if(formatted) Formula.render(description);
  copy.append(node('div',role+'　/　第'+round+'轮','role'), heading, description);
  const evidence = node('div',null,'evidence');
  evidence.append(node('div',caption,'tag'),content);
  $('scene').replaceChildren(copy,evidence);
  for (const [i,b] of [...$('steps').children].entries()) {
    if (i === step) b.setAttribute('aria-current','step');
    else b.removeAttribute('aria-current');
    b.classList.toggle('done',i < step);
  }
  $('count').textContent = String(step+1).padStart(2,'0')+' / '+String(current.scenes.length).padStart(2,'0');
  $('prev').disabled = step === 0;
  $('next').disabled = step === current.scenes.length-1;
  progress();
}

function controls() {
  $('play').classList.toggle('playing',!!frame);
  $('play').firstElementChild.textContent = frame ? '暂停' : elapsed === duration ? '重播' : '播放';
}
function pause() {
  cancelAnimationFrame(frame);
  frame = 0;
  controls();
}
function seek(step) {
  pause();
  render(Math.min(current.scenes.length-1,Math.max(0,step)));
  controls();
}
function tick(now) {
  elapsed += Math.max(now-last,0)*rate;
  last = now;
  if (elapsed >= duration) {
    if (index === current.scenes.length-1) {
      elapsed = duration;
      progress();
      pause();
      return;
    }
    render(index+1);
  }
  progress();
  frame = requestAnimationFrame(tick);
}
function toggle() {
  if (frame) return pause();
  if (elapsed === duration) render(0);
  last = performance.now();
  frame = requestAnimationFrame(tick);
  controls();
}

async function openCase(i,run) {
  const request = ++loading;
  pause();
  current = null;
  $('player').hidden = true;
  $('notice').hidden = false;
  $('notice').textContent = '正在读取开发记录…';
  buttons.forEach((b,j) => b.setAttribute('aria-pressed',i===j));
  try {
    if (run) {
      const data=await readExperiment(run[1],run[2]);
      if (request!==loading) return;
      current=data;
    } else {
      const item = cases[i];
      $('chapter').href='/chapter.html#'+item.sample;
      const response = await fetch('/api/trace/'+item.sample);
      if (!response.ok) throw Error('Trace unavailable');
      const {metadata,agent} = await response.json();
      if (request !== loading) return;
      const claim = agent.claims.find(c => c.claim_id === item.claim);
      const context = [...agent.context_anchors,...agent.paragraphs].find(p => p.pid === claim.context_anchor_pid);
      const rounds = claim.ledger_rounds;
      if (agent.section_id !== item.sample || claim.final_verdict !== item.verdict ||
          rounds.length !== i+1 || !context) throw Error('Trace changed');
      const checks = rounds.map(r => JSON.parse(r.tool_output_summary).result.checks);
      const data = {metadata,claim,context,rounds,checks};
      current = {...data, scenes:(i ? probability : learning)(data)};
    }
    $('steps').replaceChildren(...current.scenes.map(([label],j) => {
      const b = node('button',label);
      b.prepend(node('span',String(j+1).padStart(2,'0')));
      b.onclick = () => seek(j);
      return b;
    }));
    $('notice').hidden = true;
    $('player').hidden = false;
    seek(0);
  } catch {
    if (request !== loading) return;
    current = null;
    $('player').hidden = true;
    $('notice').hidden = false;
    $('notice').textContent = '无法载入匹配的开发记录。请确认工作台服务已启动、记录版本一致，再点击案例重试。';
  }
}

buttons.forEach((b,i) => b.onclick = () => openCase(i));
$('prev').onclick = () => seek(index-1);
$('next').onclick = () => seek(index+1);
$('play').onclick = toggle;
$('rate').onchange = () => { rate = Number($('rate').value); };
$('source').onclick = showRecord;
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
document.addEventListener('click', e => { if (e.target.closest('.inspect-formula')) pause(); },true);
document.addEventListener('keydown', e => {
  if (e.target.closest('.inspect-formula') && ['Enter',' '].includes(e.key)) pause();
  if (!current || e.altKey || e.ctrlKey || e.metaKey || document.querySelector('dialog[open]') ||
      e.target.closest('select, .inspect-formula')) return;
  if (e.key === 'ArrowRight') seek(index+1);
  else if (e.key === 'ArrowLeft') seek(index-1);
  else if (e.key === ' ' && !e.target.closest('button,a')) toggle();
  else return;
  e.preventDefault();
});
openCase(location.hash === '#probability' ? 1 : 0,
  location.hash.match(/^#((?:bme|d2l)-section_\d{3}|live-[a-f0-9]{32}|demo_[a-z0-9_]+)\/(C\d+)$/));
