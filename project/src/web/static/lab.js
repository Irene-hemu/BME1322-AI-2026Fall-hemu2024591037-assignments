'use strict';
// This page presents one exported, instructor-selected example. It does not alter model decisions.
const $ = id => document.getElementById(id);
const sample = 'dev_pos_05_c376ac7', claimId = 'C04';
const requestIds = {sample_id:sample, claim_id:claimId};
let data, claim, round, anchor, params, prediction, terminal = true;
let busy = false, selected = null, approved = false;
const trials = [];
function text(id, value){$(id).textContent=value;}
function math(node, content){
  node.textContent=content;
  Formula.render(node);
}
function stage(index){
  document.querySelectorAll('.route li').forEach((node,i)=>{
    node.className=i<index?'done':i===index?'active':'';
    if(i===index) node.setAttribute('aria-current','step');else node.removeAttribute('aria-current');
  });
}
function error(message){
  text('error',message);
  $('error').hidden=!message;
}
async function api(path,body){
  if(location.protocol==='file:') throw Error('请在项目根目录启动 python -m project.src.web.server，再从教材检查台打开反例实验室。');
  const res=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  if(!res.ok) throw Error('本地工作台返回 HTTP '+res.status+'，请检查服务和开发记录。');
  return res.json();
}
function numeric(id,n){
  const t=$(id), s=n===null?'?':String(Number(n.toPrecision(8)));
  t.textContent=s;
  t.style.fontSize=Math.min(id==='q'?28:63,300/Math.max(1,s.length))+'px';
}
function press(id,attr,key){
  $(id).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset[attr]===key)));
}
function readQ(){
  const val=$('value').valueAsNumber;
  return Number.isSafeInteger(val)?val:null;
}
function counterexample(){
  if(selected&&selected.left!==selected.right)return selected;
  return trials.findLast(t=>t.left!==t.right);
}
function sync(){
  const counter=counterexample();
  $('run').disabled=busy||!prediction||readQ()===null||!!selected;
  $('run').hidden=!!selected;
  $('inputs').disabled=busy||!data;
  $('predict').querySelectorAll('button').forEach(b=>b.disabled=busy||!!selected);
  $('reason').readOnly=!!selected;
  ['sourceStep','editStep','back','reset','keep','drop','defer','retry'].forEach(id=>$(id).disabled=busy||!data);
  $('trialStep').disabled=busy||!trials.length;
  $('reviewStep').disabled=$('review').disabled=busy||!counter;
  $('verifyStep').disabled=$('verify').disabled=busy||!approved;
  $('review').classList.toggle('primary',!!counter&&!!selected);
  text('review',counter?'反例 #'+counter.number+'　进入人工裁定 →':'04 人工裁定 · 两个结果不同时解锁');
  $('retry').hidden=!selected||!!counter;
  if(selected&&!counter){
    text('retry',!terminal&&selected.q!==0?'换成「回合真正结束」再试':'换用表值 '+params.Q_terminal_init+' 再试');
  }
  $('ledger').hidden=$('records').hidden=!trials.length;
  $('code').hidden=!selected;
  for(const b of $('trials').querySelectorAll('button'))b.disabled=busy;
  $('code').disabled=busy||!selected;
  $('history').disabled=busy||!data||!trials.length;
}
function target(){
  const q=readQ();
  if(q===null)text('q','—');else numeric('q',q);
  text('state',terminal?'真实终止':'任务继续');
  press('scenario','terminal',terminal?'yes':'no');
  press('predict','prediction',prediction);
  text('qHelp',terminal?'回合结束后，表里存的值还会影响结果吗？':'这里填下一状态可选动作中最大的Q值。');
}
function edit(){
  if(selected)$('notes').open=false;
  $('reason').value='';
  selected=null;prediction=null;target();error('');
  numeric('lhs',null);numeric('rhs',null);
  $('circuit').classList.remove('fresh');
  text('headline',readQ()===null?'表值请填整数。':'什么时候会算出不同的结果？');
  $('substitution').hidden=true;
  $('substitution').replaceChildren();
  text('explain','选好任务状态和表值，先猜一下，再验算。');
  text('status','已连接');
  stage(1);markTrial();sync();
}
function markTrial(){
  Array.from($('trials').querySelectorAll('button')).forEach((b,i)=>b.setAttribute('aria-pressed',String(trials[i]===selected)));
}
function reset(){
  if(!data||busy)return;
  trials.length=0;terminal=true;approved=false;
  $('value').value=0;
  $('human').hidden=true;$('experiment').hidden=false;
  $('notes').open=false;
  $('verify').hidden=$('verified').hidden=true;
  text('feedback','');text('verified','');
  document.querySelectorAll('.decisions button').forEach(b=>b.removeAttribute('aria-pressed'));
  $('trials').replaceChildren();
  edit();
}
async function boot(){
  try{
    const payload=await api('/api/trace/'+sample);
    const c=payload.agent.claims.find(x=>x.claim_id===claimId);
    const a=payload.agent.context_anchors.find(x=>x.pid===c.context_anchor_pid);
    const r=c.ledger_rounds.find(x=>x.action_type==='PYTHON_SANDBOX');
    if(!r||!a||!payload.reverify_available.includes(claimId)||!c.patch)throw Error('开发记录缺少上下文、复验脚本或计算证据。');
    const matches=c.highlight_span.match(/\$[^$]+\$/);
    const p=r.tested_params.terminated_transition;
    if(!matches||![p.reward,p.gamma,p.Q_terminal_init].every(Number.isFinite))throw Error('找不到原式或参数。');
    claim=c;round=r;params=p;anchor=a;data=payload;
    text('location',payload.agent.chapter_title+' · '+c.pid);
    math($('formula'),'$y = '+matches[0].slice(1,-1)+'$');
    text('r',p.reward);text('gamma',p.gamma);text('preset','原实验 '+p.Q_terminal_init);
    reset();
  }catch(e){text('status','未连接');error(e.message+' 请检查本地服务后刷新。');}
}
// Keep the recorded computational lines, omitting the original fixed-value explanatory strings.
function buildProbe(q){
  if(!Number.isSafeInteger(q))throw Error('输入必须是安全整数。');
  const src=round.code_or_query.split(/^audit_result\s*=/m);
  if(src.length!==2||!src[0].includes('checks = [')||!src[0].includes('Q_term = '+params.Q_terminal_init+'\n'))throw Error('记录中的脚本格式已变，未执行替换。');
  const script=src[0].replace(/^Q_term = .+$/m,'Q_term = '+q);
  return script+[
    'print("=== VAR_MAP ===")',
    'print("r: reward, gamma: discount, Q_term: stored test value, y: target")',
    'print("=== RESULT ===")',
    'print(json.dumps({"checks":checks,"symbolic_applicable":False,"symbolic_equivalence":False,"notes":"Local numeric comparison"},ensure_ascii=False))',
    'print("=== PLOT_DATA_JSON ===")',"print('{}')"
  ].join('\n');
}
function showTrial(t){
  selected=t;terminal=t.terminal;prediction=t.prediction;
  $('experiment').hidden=false;$('human').hidden=true;
  $('value').value=t.q;target();markTrial();
  $('reason').value=t.reason;
  $('notes').open=!!t.reason.trim();
  numeric('lhs',t.left);numeric('rhs',t.right);
  const equal=t.left===t.right;
  text('headline',(equal?'结果相同':'找到反例')+'　'+$('lhs').textContent+(equal?' = ':' ≠ ')+$('rhs').textContent);
  Formula.render($('headline'));
  // Display only recorded inputs and the two sandbox outputs for this trial.
  const expanded=params.reward+' + '+params.gamma+' × '+(t.q<0?'('+t.q+')':t.q);
  const calculation=$('substitution');
  calculation.replaceChildren();
  for(const [label,expression,value] of [
    ['按原句',expanded,t.left],
    ['按同章条件',terminal?params.reward:expanded,t.right]
  ]){
    const line=document.createElement('div'),caption=document.createElement('span');
    caption.textContent=label;
    const equation=document.createElement('span');
    math(equation,'y = '+expression+(expression===value?'':' = '+value));
    line.append(caption,equation);
    calculation.append(line);
  }
  calculation.hidden=false;
  const reason=!terminal?'任务还在继续，两边都要算上后续价值。':
    equal?'表值是零，加上这一项也看不出差别。':
    '回合结束后只取即时奖励。直接代入原式会多算 γ × Q。';
  math($('explain'),(equal===(prediction==='equal')?'预测正确。':'结果和预测不同。')+reason);
  text('status','验算完成');
  $('circuit').classList.add('fresh');
  stage(2);sync();
}
async function run(){
  if(busy||selected||!prediction||readQ()===null)return;
  const q=readQ();
  busy=true;sync();error('');stage(2);
  text('status','本地计算中');text('run','运行中…');
  $('circuit').classList.add('working');
  try{
    const code=buildProbe(q);
    const resp=await api('/api/sandbox/probe',{...requestIds,code});
    if(resp.status!=='COMPLETED'||resp.exit_code!==0||resp.timed_out||!resp.result?.checks)throw Error('验算未完成，没有更新结果。');
    const check=resp.result.checks.find(c=>c.case_params?.terminated===terminal&&c.case_params.alpha===undefined);
    if(!check||check.relation!=='eq'||!Number.isFinite(Number(check.lhs))||!Number.isFinite(Number(check.rhs)))throw Error('没有找到所选分支的数值结果。');
    const item={terminal,q,prediction,code,reason:$('reason').value,left:Number(check.lhs),right:Number(check.rhs),ms:resp.duration_ms,number:trials.length+1};
    trials.push(item);
    const button=document.createElement('button');
    button.textContent='#'+item.number+' '+(terminal?'终止':'继续')+' Q='+q+' '+(item.left===item.right?'＝':'≠');
    button.onclick=()=>{if(!busy){error('');showTrial(item);}};
    $('trials').append(button);
    $('trials').scrollLeft=$('trials').scrollWidth;
    showTrial(item);
  }catch(e){error(e.message);stage(1);text('status','验算未完成');}
  finally{
    busy=false;sync();text('run','▶　运行 Python 验算');
    $('circuit').classList.remove('working');
    if(selected)(counterexample()?$('review'):$('retry')).focus();
  }
}
function openReview(verification=false){
  const counter=counterexample();
  if(busy||!counter)return;
  showTrial(counter);stage(verification?4:3);error('');
  text('status',$('verified').hidden?'人工裁定':'复验通过');
  $('human').hidden=false;$('experiment').hidden=true;
  math($('context'),'前文第'+anchor.line_start+'行　'+anchor.text.split('；')[0].replaceAll('\u0060',''));
  const targetId=verification?($('verified').hidden?'verify':'verified'):'reviewTitle';
  $(targetId).focus();
}
function decide(id){
  if(busy)return;
  stage(3);text('status','人工裁定');
  document.querySelectorAll('.decisions button').forEach(b=>b.setAttribute('aria-pressed',String(id===b.id)));
  approved=id==='keep';
  $('verify').hidden=!approved;$('verified').hidden=true;error('');
  text('feedback',id==='defer'?'可以回看记录再选。':
    id==='drop'?'计时器只暂停了采样，任务还有下一步。':
    '任务还会继续，所以要保留后续价值。');
  sync();
}
async function verify(){
  if(busy||!approved)return;
  busy=true;sync();error('');stage(4);text('status','复验中');
  $('verified').hidden=true;
  try{
    const resp=await api('/api/reverify_patch',requestIds);
    if(resp.status!=='VERIFIED'||!resp.result?.checks?.length)throw Error('原补丁的本地复验未通过。');
    const checks=resp.result.checks;
    text('verified',checks.length+' 项检查通过');
    text('feedback','');
    $('verify').hidden=true;
    const scope=document.createElement('p');
    scope.textContent='程序测了终止和继续两种情况。计时结束的例子由你判断。';
    $('verified').append(scope);
    const details=document.createElement('details'),summary=document.createElement('summary');
    summary.textContent='查看修订与验算明细';details.append(summary);
    const sub=document.createElement('small');
    sub.textContent='按原实验参数复验，用时'+resp.duration_ms.toFixed(1)+'毫秒。';
    details.append(sub);
    const patch=document.createElement('p');math(patch,claim.patch.new_text);details.append(patch);
    for(const c of checks){
      const row=document.createElement('p');math(row,c.label+'　'+c.lhs+' = '+c.rhs);details.append(row);
    }
    $('verified').append(details);$('verified').hidden=false;
    $('verified').focus();text('status','复验通过');
  }catch(e){stage(3);text('status','复验未完成');error(e.message);}
  finally{busy=false;sync();}
}
function dialog(title,items){
  text('dialogTitle',title);$('detail').replaceChildren();
  for(const [name,value,code] of items){
    const h=document.createElement('h3'),p=document.createElement(code?'pre':'p');
    h.textContent=name;if(code)p.textContent=value;else math(p,value);
    $('detail').append(h,p);
  }
  $('dialog').showModal();$('dialog').scrollTop=0;
}
$('history').onclick=()=>{
  const baseline=data.baseline.claims.find(c=>c.pid===claim.pid);
  const entries=[
    ['01 / 教材原句 · '+claim.pid,claim.highlight_span],
    ['对照 · 同模型单轮回答',baseline?.evidence_summary||'本段没有单轮回答'],
    ['02 / Agent 拆题',claim.falsifiable_question],
    ['03 / 取回同版前文 · 第 '+anchor.line_start+' 行',anchor.text],
    ['04 / 实验 · 第 '+round.round_id+' 轮',round.experiment_summary+'。'+claim.evidence_summary],
    ['05 / 审计意见',round.auditor_note],
    ['建议修订 · 历史记录',claim.patch.new_text]
  ];
  dialog('已保存的开发记录 · '+data.metadata.model,entries);
};
$('code').onclick=()=>{if(selected)dialog('本机验算 · #'+selected.number,[['两种情况同时计算，用时'+selected.ms.toFixed(1)+'毫秒',selected.code,true]]);};
$('close').onclick=()=>$('dialog').close();
$('scenario').onclick=e=>{if(!busy&&e.target.dataset.terminal){terminal=e.target.dataset.terminal==='yes';edit();}};
$('predict').onclick=e=>{if(!busy&&e.target.dataset.prediction){prediction=e.target.dataset.prediction;target();sync();}};
$('zero').onclick=()=>{$('value').value=0;edit();};
$('preset').onclick=()=>{$('value').value=params.Q_terminal_init;edit();};
$('value').oninput=edit;
$('run').onclick=run;$('reset').onclick=reset;
$('retry').onclick=()=>{
  if(!terminal&&selected.q!==0)terminal=true;
  else $('value').value=params.Q_terminal_init;
  edit();$('predict').querySelector('button').focus();
};
$('sourceStep').onclick=()=>dialog('教材原句',[[$('location').textContent,claim.highlight_span]]);
$('editStep').onclick=()=>{
  $('experiment').hidden=false;$('human').hidden=true;
  if(selected)edit();
  $('value').focus();
};
$('trialStep').onclick=$('back').onclick=()=>{
  error('');showTrial(selected||trials.at(-1));$('trials').querySelector('[aria-pressed=true]').focus();
};
$('reviewStep').onclick=$('review').onclick=()=>openReview();
$('verifyStep').onclick=()=>openReview(true);
for(const id of ['keep','drop','defer'])$(id).onclick=()=>decide(id);
$('verify').onclick=verify;
boot();
