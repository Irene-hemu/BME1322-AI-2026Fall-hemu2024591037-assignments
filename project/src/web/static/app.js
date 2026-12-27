"use strict";
const $ = id => document.getElementById(id);
const state = {samples: [], data: null, claim: 0, round: 0, baseline: false, applied: new Map(), busy: false, loadVersion: 0, probes: new Map(), probeBusy: false, manual: null};
const colors = ["#dc5061", "#128575", "#495ade", "#c27a1b"];
const statusClass = verdict => verdict === "ERROR" ? "error" : verdict === "VERIFIED" ? "verified" : "warning";
const statusText = verdict => ({ERROR:"发现问题",VERIFIED:"验算通过",NEEDS_HUMAN:"待复核"}[verdict] || "待复核");
const escapeHTML = text => String(text ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const selectedClaim = () => state.data?.agent.claims[state.claim];
const claimKey = claim => state.data.agent.section_id + ":" + claim.claim_id;
function math(element) { Formula.render(element); }
function markdown(text) {
  const fragments=[];
  const protectedText=readable(text).replace(/\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$(?!\$)[^\n$]+?(?<!\\)\$/g,value=>{fragments.push(value.replace(/\\\\(?=[A-Za-z%])/g,'\\').replace(/\times\b/g,'\\times').replace(/\frac\b/g,'\\frac').replace(/\right\b/g,'\\right').replace(/\x08eta\b/g,'\\beta'));return 'MATHSLOT'+(fragments.length-1)+'END';});
  return DOMPurify.sanitize(marked.parse(protectedText).replace(/MATHSLOT(\d+)END/g,(_,i)=>escapeHTML(fragments[Number(i)])),{FORBID_TAGS:['style','iframe','form','input','button']});
}
function renderMarkdown(id, text) {$(id).innerHTML=markdown(text); math($(id));}
function json(value) {return JSON.stringify(value, null, 2);}
function number(value) {if(typeof value === "number") return value; if(typeof value!=="string") return NaN; const pair=value.split("/"); return pair.length===2 ? Number(pair[0])/Number(pair[1]) : Number(value);}
function format(value) {const n=number(value); if(!Number.isFinite(n)) return String(value); return Math.abs(n)>=1e7 || (n!==0 && Math.abs(n)<.001) ? n.toExponential(3) : Number.isInteger(n) ? n.toLocaleString("en-US") : Number(n.toPrecision(7)).toString();}
function toolOutput(round) {try {return JSON.parse(round?.tool_output_summary || "{}");}catch {return {raw_stdout:round?.tool_output_summary || "",format_notice:"记录长度受限，显示原始摘要"};}}
function readable(value){return String(value??'').replace(/\\u([0-9a-fA-F]{4})/g,(_,hex)=>String.fromCharCode(parseInt(hex,16)));}
function renderObjectTable(node,value){
  const table=document.createElement('table');
  for(const [key,item] of Object.entries(value||{})){
    const row=table.insertRow();
    row.insertCell().textContent=key;
    const cell=row.insertCell();
    if(typeof item==='string'){
      cell.innerHTML=markdown(item);
      Formula.render(cell,false);
    }else cell.textContent=JSON.stringify(item);
  }
  node.replaceChildren(table);
}
function renderVarMap(value){const node=$('var-map-content');try{const parsed=JSON.parse(value);if(parsed&&typeof parsed==='object'){renderObjectTable(node,parsed);return;}}catch{}node.textContent=readable(value||'未记录');}
async function api(path, options) {const response=await fetch(path, options); const data=await response.json(); if(!response.ok) throw new Error(data.error || data.message || `HTTP ${response.status}`); return data;}
function error(message) {$('app-error').textContent=message;$('app-error').hidden=false;}
function renderSamples() {
  const select=document.createElement('select');select.className='sample-select';select.setAttribute('aria-label','选择章节样本');
  const current=state.samples.findIndex(sample=>sample.sample_id===state.data?.agent.section_id);
  state.samples.forEach((sample,index)=>{
    const option=document.createElement('option');
    option.value=sample.sample_id;
    option.textContent=String(index+1).padStart(2,'0')+'  ·  '+sample.title.replace(/^#+\s*/,'').replace(/\s*\([A-Za-z].*?\)/,'');
    option.selected=index===current;
    select.append(option);
  });
  for(const [id,index] of [['prev-sample',current-1],['next-sample',current+1]]){
    const button=$(id);
    button.disabled=state.busy||current<0||!state.samples[index];
    button.onclick=()=>loadSample(state.samples[index].sample_id);
  }
  select.disabled=state.busy;select.onchange=()=>loadSample(select.value);$('sample-tabs').replaceChildren(select);
  const count=v=>state.samples.filter(s=>s.verdict===v).length;
  $('global-stats').innerHTML=`<span>${state.samples.length}节样例</span><span><i class="dot error"></i>有误 ${count('ERROR')}</span><span><i class="dot warning"></i>待核 ${count('NEEDS_HUMAN')}</span><span><i class="dot verified"></i>通过 ${count('VERIFIED')}</span>`;
}
async function loadSample(id) {
  if(state.busy) return;
  const version=++state.loadVersion;
  try {
    const data=await api('/api/trace/'+encodeURIComponent(id));
    const copy=await editionFor(data.agent);
    if(version!==state.loadVersion)return;
    state.data=data;
    state.copy=copy;
    const errorIndex=data.agent.claims.findIndex(c=>c.final_verdict==='ERROR');
    state.claim=errorIndex>=0?errorIndex:Math.max(0,data.agent.claims.findIndex(c=>c.modeling_ambiguity||c.binding_ambiguity));
    state.round=Math.max(0,(selectedClaim()?.ledger_rounds.length||1)-1);$('app-error').hidden=true;
    const title=data.agent.chapter_title;
    const english=title.match(/\s+\(([A-Za-z][^()]+)\)$/);
    $('source-title').textContent=english?title.slice(0,english.index):title;
    if(english){
      const subtitle=document.createElement('small');
      subtitle.textContent=english[1];
      $('source-title').append(subtitle);
    }
    document.querySelector('.instrument').scrollTop=0;
    $('source-revision').textContent=data.metadata.archive?'开发回放 · 关闭思考':data.metadata.live?'在线审校 · 本次输入':id.includes('dev_neg')?'当前版本 · 对照小节':'历史版本 · 开发样例';
    $('model-name').textContent=state.data.metadata.actual_models.join(' + ')||'模型未记录';
    const metadata=state.data.metadata;
    $('session-status').textContent=metadata.live?'在线审校 · '+metadata.model:'开发集演示 · 本地验算';
    $('source-tags').innerHTML=`<span class="tag ${statusClass(metadata.verdict)}">${statusText(metadata.verdict)}</span><span class="tag neutral">${metadata.claim_count} 个检查点</span><span class="tag neutral">${metadata.live?'在线审校':metadata.current_engine===false?'历史有效记录':'重跑记录'}</span><span class="tag neutral">${metadata.duration_sec==null?'耗时未记录':(metadata.duration_scope==='patch_reverification'?'复验 ':'审计 ')+metadata.duration_sec.toFixed(1)+'s'}</span>`;
    $('context-banner').hidden=true;$('source-document').scrollTop=0;renderSamples();renderAll();focusSource();document.body.dataset.sample=id;
    document.fonts?.ready.then(()=>{if(version===state.loadVersion)focusSource();});
  } catch(e) {if(version===state.loadVersion){renderSamples();error('载入失败：'+e.message);}}
}
function displayCopy(claim){return state.copy?.[claim.claim_id]||{};}
function renderAll() {renderClaims();renderDocument();renderRounds();renderEvidence();renderComparison();showContext(selectedClaim());renderMemory();}
const editorDrafts = new Map();
function updateDraft(){
  if(selectedClaim()) editorDrafts.set(claimKey(selectedClaim()),[$('decision').value,$('comment').value]);
  $('copy-status').textContent='';
}
$('decision').onchange=updateDraft;
$('comment').oninput=updateDraft;
$('copy-decision').onclick=async()=>{
  const claim=selectedClaim();
  if(!claim)return;
  const id=claimKey(claim);
  const note=['### '+state.data.metadata.title,'- 定位 '+claim.pid+' / '+claim.claim_id,
    '- 判断 '+$('decision').value,'- 依据 '+($('comment').value.trim()||'待补充')].join('\n');
  let msg='已复制';
  try{await navigator.clipboard.writeText(note);}catch{msg='复制失败，请手动复制意见。';}
  if(selectedClaim() && claimKey(selectedClaim())===id)$('copy-status').textContent=msg;
};
function renderClaims() {
  $('chapter-link').href='/chapter.html#'+encodeURIComponent(state.data.agent.section_id);
  $('learn-link').href=state.data.metadata.live?'/learn.html':'/learn.html#'+encodeURIComponent(state.data.agent.section_id);
  const id=state.data.agent.section_id, claim=selectedClaim();
  const replay=(state.data.metadata.live || state.data.metadata.archive) && claim?.ledger_rounds.length?'#'+id+'/'+claim.claim_id:
    id==='dev_neg_01'?'#probability':'';
  $('replay-link').href='/replay.html'+replay;
  $('editor').hidden=!selectedClaim();
  const draft=selectedClaim() && editorDrafts.get(claimKey(selectedClaim()));
  $('decision').value=draft?.[0]||'待复核';
  $('comment').value=draft?.[1]||'';
  $('copy-status').textContent='';
  $('claim-tabs').replaceChildren();state.data.agent.claims.forEach((claim,index)=>{
    const button=document.createElement('button');button.className='claim-tab'+(index===state.claim?' active':'');button.dataset.claim=claim.claim_id;
    const verdict=state.applied.has(claimKey(claim))?'VERIFIED':claim.final_verdict;
    button.setAttribute('aria-pressed',String(index===state.claim));
    const label=displayCopy(claim).label||claim.short_label||'检查点 '+(index+1);
    button.setAttribute('aria-label',`检查点${index+1}，${label}，${statusText(verdict)}`);
    button.title=button.getAttribute('aria-label');
    button.innerHTML=`<i class="dot ${statusClass(verdict)}"></i>${escapeHTML(label)}`;
    button.onclick=()=>{selectClaim(index);$('claim-tabs').children[index]?.focus({preventScroll:true});};button.disabled=state.busy;$('claim-tabs').append(button);math(button);
  });
}
function focusSource(){
  const doc=$('source-document'),node=doc.querySelector('.selected');
  if(!node)return;
  const top=node.getBoundingClientRect().top-doc.getBoundingClientRect().top;
  const margin=Math.max(0,Math.min(doc.clientHeight*.15,(doc.clientHeight-node.offsetHeight)/2));
  doc.scrollTop+=top-margin;
}
window.addEventListener('resize',focusSource);
$('jump-evidence').onclick=()=>document.querySelector('.instrument').scrollIntoView();
$('jump-source').onclick=()=>{focusSource();$('source-document').scrollIntoView({block:'center'});};
function selectClaim(index) {if(state.busy)return;state.claim=index;state.round=Math.max(0,(selectedClaim()?.ledger_rounds.length||1)-1);renderAll();focusSource();document.querySelector('.instrument').scrollTop=0;}
function renderDocument() {
  const doc=$('source-document');const scroll=doc.scrollTop;doc.replaceChildren();const selected=selectedClaim();
  state.data.agent.paragraphs.forEach(paragraph=>{
    const claims=state.data.agent.claims.filter(c=>c.pid===paragraph.pid);const claim=claims.find(c=>c.claim_id===selected?.claim_id)||claims[0];
    const node=document.createElement('section');node.className='paragraph';node.dataset.pid=paragraph.pid;
    let text=paragraph.text;
    state.data.agent.claims.filter(c=>c.pid===paragraph.pid).forEach(c=>{const applied=state.applied.get(claimKey(c));if(applied&&c.patch)text=text.replace(c.patch.old_text,c.patch.new_text);});
    if(claim){const applied=state.applied.has(claimKey(claim));const verdict=applied?'VERIFIED':claim.final_verdict;node.className+=' claim-paragraph '+statusClass(verdict)+(claim.claim_id===selected?.claim_id?' selected':'');
      const span=applied?claim.patch.new_text:claim.highlight_span;
      if(span&&text.includes(span)&&!/\$|\\[([]/.test(text))text=text.replace(span,`<mark class="claim-mark">${span}</mark>`);
      node.tabIndex=0;node.onclick=()=>{selectClaim(state.data.agent.claims.indexOf(claim));showContext(claim);};
      node.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();node.click();}};
    }
    node.innerHTML=markdown(text);math(node);
    if(claim){const span=(state.applied.has(claimKey(claim))?claim.patch.new_text:claim.highlight_span).replace(/\s|\$/g,'');node.querySelectorAll('.katex').forEach(el=>{const source=el.querySelector('annotation')?.textContent.replace(/\s/g,'');if(source&&span&&(span.includes(source)||source.includes(span)))el.classList.add('claim-mark');});}
    if(claim && state.baseline){claims.forEach(c=>{const related=state.data.baseline.claims.filter(b=>b.pid===c.pid && (b.highlight_span.includes(c.highlight_span)||c.highlight_span.includes(b.highlight_span)));const red=related.some(b=>b.final_verdict==='ERROR');const uncertain=related.some(b=>b.final_verdict==='NEEDS_HUMAN');const badge=document.createElement('div');badge.className='inline-comparison';
      const other=red?'检出':uncertain?'待复核':state.data.metadata.baseline_abstention_reason?'格式弃权':c.final_verdict==='ERROR'?'漏检 / 未报错':'未报错';
      badge.innerHTML=`<span class="${statusClass(c.final_verdict)}">Agent · ${statusText(c.final_verdict)}</span><span class="${red?'error':uncertain?'warning':'neutral'}">单轮回答 · ${other}</span>`;
      node.append(badge);});}
    if(claim && state.applied.has(claimKey(claim))){const stamp=document.createElement('div');stamp.className='verified-stamp';stamp.textContent=`✓ 修改后公式已通过本地沙箱验算 · ${(state.applied.get(claimKey(claim)).duration_ms/1000).toFixed(2)}s`;node.append(stamp);}
    doc.append(node);
  });doc.scrollTop=scroll;
}
function showContext(claim) {
  const pid=claim?.context_anchor_pid;const card=$('context-banner');
  document.querySelectorAll('.anchor-highlight').forEach(el=>el.classList.remove('anchor-highlight'));
  if(!pid){card.hidden=true;return;}
  const anchor=[...(state.data.agent.context_anchors||[]),...(state.data.agent.manual_context_hits||[])].find(p=>p.pid===pid)||state.data.agent.paragraphs.find(p=>p.pid===pid);
  card.hidden=true;card.innerHTML=`<strong>前文 · ${escapeHTML(pid)}</strong><div>${anchor?markdown(anchor.text):'这条记录没有保存前文。'}</div><div class="anchor-current">↳ 当前核查 ${escapeHTML(claim.pid)}<br>${markdown(claim.highlight_span)}</div>`;math(card);
  const source=[...$('source-document').children].find(el=>el.dataset.pid===pid);if(source)source.classList.add('anchor-highlight');
}
function renderComparison() {
  $('comparison').hidden=!state.baseline;if(!state.baseline)return;
  const baseline=state.data.baseline;const selected=selectedClaim();const relevant=baseline.claims.filter(c=>c.pid===selected?.pid);const items=relevant.length?relevant:baseline.claims;
  $('comparison').innerHTML=`<div class="comparison-head"><strong>单轮回答 · 对照</strong><span class="tag ${statusClass(state.data.metadata.baseline_verdict)}">${escapeHTML(statusText(state.data.metadata.baseline_verdict))}</span></div><div class="comparison-evidence">${items.map(c=>`<p><b>${escapeHTML(statusText(c.final_verdict))}</b>　${escapeHTML(c.evidence_summary)}</p>`).join('')||(state.data.metadata.baseline_abstention_reason?'结构化输出失败，系统弃权；原响应不构成有效的数学判定。':'基线未提出可核查声明。')}<p>同一小节 · ${escapeHTML(state.data.metadata.baseline_models.join(', '))} · 单轮，无沙箱或检索证据。两者结论不同时，结合右侧证据审阅。</p></div>`;math($('comparison'));
}
function currentProbeKey(){return selectedClaim()?claimKey(selectedClaim())+':'+state.round:'';}
function naturalLabel(value,fallback){return /[\u3400-\u9fff]/.test(String(value))?String(value):fallback;}
function renderRounds() {
  const claim=selectedClaim(),rounds=claim?.ledger_rounds||[];
  $('round-count').textContent=rounds.length?'第 '+(state.round+1)+' / '+rounds.length+' 轮':'未记录实验';
  renderMarkdown('core-question',claim?.falsifiable_question||claim?.highlight_span||'本节尚无完整核查问题。');
  const flow=document.createElement('div');flow.className='round-flow';
  rounds.forEach((round,index)=>{
    const output=toolOutput(round);
    const button=document.createElement('button');button.className='round-step'+(index===state.round?' active':'');button.dataset.round=index;
    const [brief,outcome]=roundCopy(round,displayCopy(claim).steps?.[index],output,checkViolation);
    const result=claim.binding_ambiguity?.round_id===round.round_id?'两种数法得到的数量不同':outcome;
    button.setAttribute('aria-pressed',String(index===state.round));
    const action={PYTHON_SANDBOX:'本地验算',CROSS_SECTION_SEARCH:'前文检索',AUTHORITY_SEARCH:'参考核对'};
    button.innerHTML=`<strong>第${index+1}轮 · ${action[round.action_type]||'证据核对'}</strong><span>${escapeHTML(brief)}</span><span class="outcome">${escapeHTML(result)}</span>`;
    button.onclick=()=>{if(state.probeBusy)return;state.round=index;renderRounds();renderEvidence();$('round-tabs').querySelector('.active')?.focus({preventScroll:true});};math(button);flow.append(button);
  });$('round-tabs').replaceChildren(flow);
  if(rounds.length>=2){const wrap=document.createElement('div');wrap.innerHTML='<svg class="feedback-svg" viewBox="0 0 760 37" role="img" aria-label="根据上轮结果继续核对"><path class="feedback-path" d="M720 2C720 31 45 31 45 5M39 12L45 5L51 12"/><text x="380" y="17" text-anchor="middle">继续核对</text></svg>';$('round-tabs').append(wrap);}
  const round=rounds[state.round];$('round-summary').textContent=round?'第'+round.round_id+'轮原始记录':'';
  if(!round){
    $('audit-note').textContent='本次没有完整的验算记录。';
    for(const id of ['tested-params','experiment-code','sandbox-output','var-map-content'])$(id).replaceChildren();
    $('var-map').className='tag';$('var-map').textContent='VAR_MAP N/A';$('sandbox-status').textContent='尚无执行记录';
    $('probe-code').value='';$('probe-code').dataset.key=currentProbeKey();$('probe-status').textContent='';
    $('probe-output').hidden=true;$('probe-run').disabled=true;
    return;
  }
  $('audit-note').innerHTML='<span class="note-title">独立审计 · '+({PYTHON_SANDBOX:'本地数学实验',CROSS_SECTION_SEARCH:'同版本前文检索',AUTHORITY_SEARCH:'外部参考核对'}[round.action_type]||'证据核对')+'</span>'+markdown(round.auditor_note);math($('audit-note'));
  renderObjectTable($('tested-params'),round.tested_params);$('var-map').className='tag '+(round.var_map_check==='PASS'?'verified':'error');$('var-map').textContent='VAR_MAP '+round.var_map_check;
  const code=readable(round.code_or_query);$('experiment-code').innerHTML=escapeHTML(code).replace(/(&quot;[^\n]*?&quot;|&#39;[^\n]*?&#39;)/g,'<span class="token-string">$1</span>').replace(/\b(import|from|for|in|if|else|def|return|True|False|None|and|or|not)\b/g,'<span class="token-key">$1</span>');
  const output=toolOutput(round);$('sandbox-output').textContent=readable(output.raw_stdout||json(output));renderVarMap(output.var_map_block||output.var_map);$('sandbox-status').textContent=round.action_type==='PYTHON_SANDBOX'?`退出码 ${output.exit_code??'?'}${output.timed_out?' · 超时':''}`:'同版本只读检索';
  const key=currentProbeKey();if($('probe-code').dataset.key!==key){$('probe-code').value=round.action_type==='PYTHON_SANDBOX'?round.code_or_query:'';$('probe-code').dataset.key=key;$('probe-status').textContent='';$('probe-output').hidden=true;}
  $('probe-run').disabled=state.probeBusy||round.action_type!=='PYTHON_SANDBOX';
}
$('reading-label').onclick=()=>{
  $('technical-drawer').open=true;
  $('technical-drawer').querySelector('summary').focus();
  $('technical-drawer').scrollIntoView({block:'start'});
};
function renderEvidence() {
  const claim=selectedClaim();
  $('reading-label').hidden=true;
  $('original-summary').textContent='';
  $('reverify-button').hidden=!claim?.patch;
  $('reverify-details').hidden=true;
  $('probe-notice').hidden=true;
  if(!claim){
    $('plain-summary').textContent='这次没有选出要检查的原句。';
    $('claim-verdict').className='tag warning';
    $('claim-verdict').textContent='待复核';
    $('evidence-title').textContent='未选出原句';
    $('chart-container').textContent='没有验算结果';
    for(const id of ['evidence-summary','numeric-checks','patch-diff','reverify-result','reverify-stdout'])$(id).replaceChildren();
    $('reverify-button').disabled=true;
    return;
  }
  const key=claimKey(claim),applied=state.applied.get(key);const verdict=applied?'VERIFIED':claim.final_verdict;
  $('claim-verdict').className='tag '+statusClass(verdict);
  $('claim-verdict').textContent=applied?'修订已复验':({ERROR:'Agent判错',VERIFIED:'核验通过',NEEDS_HUMAN:'待复核'}[verdict]||verdict);
  $('evidence-title').textContent='原始审校记录';
  const copy=displayCopy(claim);
  renderMarkdown('plain-summary',claimSummary(claim,copy,applied));
  $('reading-label').hidden=!!applied;
  $('original-summary').textContent=claim.plain_summary||'';
  renderMarkdown('evidence-summary',claim.evidence_summary);
  const round=claim.ledger_rounds[state.round];const probe=state.probes.get(currentProbeKey());const output=probe||toolOutput(round);const checks=output.result?.checks||[];$('probe-notice').hidden=!probe;$('probe-notice').textContent=probe?'改参验算 · '+probe.duration_ms.toFixed(1)+'毫秒，原审校结论不变。':'';
  renderChart(output.plot_data||(state.round===claim.ledger_rounds.length-1?claim.chart_spec:null),checks);$('numeric-checks').replaceChildren();checks.slice(0,12).forEach(check=>{const node=document.createElement('div');node.className='numeric-check';const a=number(check.lhs),b=number(check.rhs);const equal=Math.abs(a-b)<=1e-9*Math.max(1,Math.abs(a),Math.abs(b)),agrees=!checkViolation(check);node.innerHTML=`<div class="label">${markdown(naturalLabel(check.label,'原式与独立复算 · 第 '+(checks.indexOf(check)+1)+' 项'))}</div><div class="number-pair"><span class="${agrees?'rhs':'lhs'}">${escapeHTML(format(check.lhs))}</span><span class="relation">${equal?'=':check.relation==='eq'?'≠':check.relation==='le'?(agrees?'≤':'>'):(agrees?'≥':'<')}</span><span class="rhs">${escapeHTML(format(check.rhs))}</span></div>`;if(check.case_params){const params=document.createElement('div');params.className='check-params';params.textContent=readable(JSON.stringify(check.case_params));node.append(params);}math(node);$('numeric-checks').append(node);});
  $('reverify-details').hidden=!applied;$('reverify-result').className='reverify-result';$('reverify-button').className='reverify-button';
  if(claim.patch){$('patch-diff').innerHTML=`<div class="diff-line removed"><span>原书写法</span><span>${markdown(claim.patch.old_text)}</span></div><div class="diff-line added"><span>建议改为</span><span>${markdown(claim.patch.new_text)}</span></div>`;math($('patch-diff'));
    const available=state.data.reverify_available.includes(claim.claim_id);$('reverify-button').disabled=!available||state.busy;$('reverify-button').textContent=applied?'再次复验':'复验修订建议';
    $('reverify-result').textContent=available?(state.data.reverify_origins?.[claim.claim_id]==='local_mathematical_review'?'模型复验未通过，这里改用人工编写的脚本。':'只在本机验算，不改教材。'):'这条建议暂时无法复验。';
  }else{
    $('patch-diff').replaceChildren();
    $('reverify-button').disabled=true;
    $('reverify-result').textContent='';
  }
  const ambiguity=claim.binding_ambiguity;
  const boundary=claim.modeling_ambiguity;
  if(boundary){
    $('claim-verdict').textContent='建模歧义 · 待复核';
    $('evidence-title').textContent='同一转移的两种收益口径';
    $('plain-summary').textContent=claim.falsifiable_question;
    $('round-count').textContent='跨段核对';
    $('round-summary').textContent=claim.context_anchor_pid+' 的即时奖励 → '+claim.pid+' 的后续价值';
    $('audit-note').textContent=boundary.reason;math($('audit-note'));
    $('sandbox-status').textContent='按原文数值直接计算';
    $('var-map').textContent='状态与收益';
    renderObjectTable($('var-map-content'),{'即时奖励':boundary.reward_quote,'折扣因子':'$'+boundary.discount_quote+'$','后续价值':'$'+claim.highlight_span+'$'});
    const card=document.createElement('div');card.className='type-evidence';
    const title=document.createElement('strong');title.textContent='进入「'+boundary.state+'」后的分支回报';
    const detail=document.createElement('p');detail.textContent='按原文计入后续价值 '+format(Number(boundary.reward)+Number(boundary.discount)*Number(boundary.continuation))+'　·　若立即终止且无后续收益 '+format(boundary.reward);
    card.append(title,detail);$('chart-container').replaceChildren(card);
    $('patch-diff').textContent='到达这个状态后，还能获得新的奖励吗？两种假设会算出不同的结果。';
    $('reverify-button').textContent='需先明确终止条件';
  }
  if(ambiguity){
    $('claim-verdict').textContent='定义歧义 · 待复核';
    $('evidence-title').textContent='同一组输入的两种读法';
    $('plain-summary').textContent=claim.plain_summary;math($('plain-summary'));
    $('patch-diff').textContent=claim.evidence_summary;math($('patch-diff'));
    $('reverify-button').textContent='需先明确集合定义';
    if(!probe && ambiguity.round_id===round?.round_id){
      $('chart-container').innerHTML=`<div class="type-evidence"><strong>按编号保留 ${Number(ambiguity.identities)} 个　·　按取值去重 ${Number(ambiguity.distinct_values)} 个</strong><p>第 ${Number(ambiguity.round_id)} 轮，第 ${Number(ambiguity.check_index)+1} 项</p></div>`;
      const row=checks[ambiguity.check_index];
      if(Array.isArray(row?.case_params?.samples) && Array.isArray(row.members)){
        const ids=new Set(row.members.map(pair=>pair[0]));
        const records=row.case_params.samples.filter(item=>ids.has(item[0]));
        const detail=document.createElement('p');
        detail.textContent=records.slice(0,5).map(([id,value,target])=>
          '编号'+id+' · 取值 '+JSON.stringify(value)+(target===undefined?'':' · 输出 '+JSON.stringify(target))
        ).join('　/　')+(records.length>5?' …':'');
        $('chart-container').firstElementChild.append(detail);
      }
      $('var-map').className='tag warning';
      $('var-map').textContent='样本编号待确认';
    }
  }
  if(applied){$('reverify-result').classList.add('success');$('reverify-result').textContent=`✓ 修改后公式已通过本地沙箱验算 · ${(applied.duration_ms/1000).toFixed(2)} 秒`;$('reverify-button').classList.add('success');$('reverify-stdout').textContent=readable(applied.stdout);}
}
function numericSeries(data,path='') {let out=[];if(!data||typeof data!=='object')return out;Object.entries(data).forEach(([key,value])=>{const label=path?path+'.'+key:key;if(Array.isArray(value)&&value.length&&value.every(x=>Number.isFinite(number(x))))out.push({label,values:value.map(number)});else if(value&&typeof value==='object'&&!Array.isArray(value))out.push(...numericSeries(value,label));});return out;}
function checkViolation(check){const lhs=number(check.lhs),rhs=number(check.rhs);if(!Number.isFinite(lhs)||!Number.isFinite(rhs))return false;const close=Math.abs(lhs-rhs)<=1e-9*Math.max(1,Math.abs(lhs),Math.abs(rhs));return !close&&(check.relation==='le'?lhs>rhs:check.relation==='ge'?lhs<rhs:lhs!==rhs);}
function renderChart(spec,checks) {
  const box=$('chart-container');box.replaceChildren();box.parentElement.classList.toggle('checks-only',!spec);
  const title=document.createElement('div');title.className='chart-title';title.innerHTML=markdown(naturalLabel(spec?.title,'原式与独立复算对照'));box.append(title);math(title);
  if(!spec&&!checks.length)return;spec=spec||{template:'numeric_comparison',data:{}};
  const series=numericSeries(spec.data);let svg='',curveCaption='';const ns='http://www.w3.org/2000/svg';
  const puzzle=spec.template==='grid_counterexample'||/puzzle|拼图|棋盘|逆序/.test(JSON.stringify(spec));
  if(puzzle){
    svg=`<svg viewBox="0 0 760 220" xmlns="${ns}" role="img" aria-label="三阶与四阶拼图：空格移动跨过两块与三块棋子">`;
    [3,4].forEach((n,j)=>{const cell=37,ox=95+j*370,oy=12;
      for(let k=0;k<n*n;k++){const blank=k===n*n-1,cross=k>=n*n-n&&k<n*n-1;const x=ox+(k%n)*cell,y=oy+Math.floor(k/n)*cell;
        svg+=`<rect x="${x}" y="${y}" width="32" height="32" rx="5" fill="${blank?'#fffbeb':cross?'#e1edfa':'#f1f5f9'}" stroke="${blank?'#d99724':'#dbe3eb'}"/><text x="${x+16}" y="${y+22}" text-anchor="middle" font-size="15" fill="#42617c">${blank?'□':k+1}</text>`;
      }
      const x=ox+n*cell+10,y=oy+(n-1)*cell+17;
      svg+=`<path d="M${x} ${y}v-${cell}m-5 6l5-6 5 6" fill="none" stroke="#d18a16" stroke-width="3"/><text x="${ox+n*cell/2}" y="185" text-anchor="middle" font-size="16" fill="#334d64">${n} × ${n}：跨 ${n-1} 块棋子</text><text x="${ox+n*cell/2}" y="210" text-anchor="middle" font-size="14" fill="${n===3?'#059669':'#c17d12'}">${n===3?'逆序数奇偶不变':'逆序数奇偶翻转'}</text>`;
    });svg+='</svg>';
  }else if(spec.template==='curve_deviation'&&series.length>=2){
    const xSeries=series.find(s=>/^(x|n|t|b|gamma|steps|depth|parameters)(?:_values)?$/i.test(s.label));const candidates=series.filter(s=>s!==xSeries);const book=candidates.find(s=>/book|original|wrong|教材|原式/i.test(s.label));const truth=candidates.find(s=>/correct|true|exact|真实|复算/i.test(s.label));const chosen=book&&truth?[book,truth]:candidates.slice(-2);const values=chosen.flatMap(s=>s.values);const low=Math.min(...values),high=Math.max(...values),range=high-low||1;
    svg=`<svg viewBox="0 0 450 252" xmlns="${ns}" role="img" aria-label="原式与复算值曲线"><path d="M45 18V185H430" stroke="#94a3b8" fill="none"/>`;
    [0,.5,1].forEach(t=>{const y=185-t*150;svg+=`<path d="M45 ${y}H430" stroke="#e2e8f0"/><text x="39" y="${y+3}" text-anchor="end" font-size="13" fill="#64748b">${escapeHTML(format(low+t*range))}</text>`;});
    if(chosen.length===2&&chosen[0].values.length===chosen[1].values.length){const points=chosen[0].values.map((v,j)=>`${45+j*380/Math.max(1,chosen[0].values.length-1)},${185-(v-low)*150/range}`).concat(chosen[1].values.map((v,j)=>`${45+j*380/Math.max(1,chosen[1].values.length-1)},${185-(v-low)*150/range}`).reverse()).join(' ');svg+=`<polygon points="${points}" fill="#ffe4e6" opacity=".6"/>`;}
    chosen.forEach((line,i)=>{const pts=line.values.map((v,j)=>`${45+j*380/Math.max(1,line.values.length-1)},${185-(v-low)*150/range}`).join(' ');svg+=`<polyline points="${pts}" fill="none" stroke="${colors[i]}" stroke-width="2.5" ${i===0?'stroke-dasharray="6 4"':''}/><text x="${45+i*190}" y="244" font-size="13" fill="${colors[i]}">${escapeHTML(naturalLabel(line.label,i===0?'教材原式':'独立复算'))}${i===0?' ┄':' ━'}</text>`;});if(xSeries){const last=xSeries.values.length-1;svg+=`<text x="45" y="208" font-size="12" fill="#64748b">${escapeHTML(format(xSeries.values[0]))}</text><text x="425" y="208" text-anchor="end" font-size="12" fill="#64748b">${escapeHTML(format(xSeries.values[last]))}</text>`;if(chosen.length===2){curveCaption=`在 ${xSeries.label.replace(/_values$/,'')} = ${format(xSeries.values[last])} 时，教材少算了 ${format(chosen[1].values[last]-chosen[0].values[last])}。`;}}svg+='</svg>';
  }else{
    if(checks.length&&checks.every(c=>[0,1].includes(number(c.lhs))&&[0,1].includes(number(c.rhs)))){
      const check=checks.find(checkViolation)||checks[0];const panel=document.createElement('div');panel.className='type-evidence';
      const label=document.createElement('strong');label.textContent=naturalLabel(check.label,'逐项检查条件是否成立');
      const result=document.createElement('p');result.textContent=checkViolation(check)?'原文条件与独立检查的结果不一致。':'这些测试点均满足所检查的条件。';
      panel.append(label,result);box.append(panel);math(label);return;
    }
    const counterexample=checks.find(checkViolation)||checks[0];
    const categories=spec.data.categories,categoryValues=spec.data.values;
    let bars=Array.isArray(categories)&&Array.isArray(categoryValues)&&categories.length===categoryValues.length?categories.map((label,i)=>({label,value:number(categoryValues[i])})):checks.length?[{label:'原式计算',value:number(counterexample.lhs)},{label:'独立复算',value:number(counterexample.rhs)}]:series.slice(-2).map(v=>({label:naturalLabel(v.label,'数值组 '+(series.indexOf(v)+1)),value:v.values[0]}));
    if(!bars.length)bars=Object.entries(spec.data).filter(([,v])=>Number.isFinite(number(v))).slice(0,4).map(([label,value])=>({label:naturalLabel(label,'数值比较'),value:number(value)}));
    bars=bars.filter(b=>Number.isFinite(b.value)).slice(0,6);
    if(bars.length){
      const low=Math.min(0,...bars.map(b=>b.value)),high=Math.max(0,...bars.map(b=>b.value)),span=high-low||1;
      const x=v=>(v-low)/span*100;
      for(const [i,bar] of bars.entries()){
        const row=document.createElement('div');
        row.className='bar-row';
        const color=colors[(Array.isArray(categories)?i+2:i)%colors.length];
        const start=Math.min(x(0),x(bar.value)),width=Math.abs(x(bar.value)-x(0));
        row.innerHTML=`<span>${escapeHTML(bar.label)}</span>
          <svg viewBox="0 0 100 8" preserveAspectRatio="none" role="img" aria-label="${escapeHTML(bar.label)} ${escapeHTML(format(bar.value))}">
            <rect width="100" height="8" fill="#e9edf5"/>
            <rect x="${start}" width="${width}" height="8" fill="${color}"/>
            ${low<0?'<path stroke="#64748b" stroke-width=".4" d="M'+x(0)+' 0v8"/>':''}
          </svg><b>${escapeHTML(format(bar.value))}</b>`;
        box.append(row);math(row.firstElementChild);
      }
    }
  }
  if(svg){const visual=document.createElement('div');visual.innerHTML=DOMPurify.sanitize(svg,{USE_PROFILES:{svg:true,svgFilters:true}});box.append(visual);}
  if(puzzle){const note=document.createElement('div');note.className='grid-caption';note.textContent='规则示意：上下移一步，偶数阶棋盘还要把空格行号算进去。';box.append(note);return;}
  if(curveCaption){const note=document.createElement('div');note.className='delta-badge';note.textContent=curveCaption;box.append(note);return;}
  const first=checks.find(checkViolation);
  if(first){const a=number(first.lhs),b=number(first.rhs),delta=b-a;const note=document.createElement('div');note.className='delta-badge';note.textContent=`复算差值　${delta>0?'+':''}${format(delta)}${a!==0?' ('+(delta>0?'+':'')+(delta/Math.abs(a)*100).toFixed(2)+'%)':''}`;box.append(note);}
}
async function reverify() {
  const claim=selectedClaim();if(state.busy||!claim)return;state.busy=true;const key=claimKey(claim);$('reverify-button').disabled=true;const began=performance.now();const timer=setInterval(()=>{$('reverify-button').textContent=`本地复算中 · ${Math.round(performance.now()-began)} ms`;},40);$('reverify-button').textContent='本地复算中 · 0 ms';$('reverify-result').textContent='正在本机复验…';renderSamples();renderClaims();
  try {const result=await api('/api/reverify_patch',{method:'POST',headers:{'Content-Type':'application/json'},body:json({sample_id:state.data.agent.section_id,claim_id:claim.claim_id})});
    if(result.status==='VERIFIED'){state.applied.set(key,result);$('session-status').textContent=`最近复验通过 · ${(result.duration_ms/1000).toFixed(2)} 秒`;}else{throw new Error(`沙箱复验 ${result.status} · exit ${result.exit_code}`);}
    state.busy=false;renderAll();
  }catch(e){state.busy=false;renderEvidence();$('reverify-result').className='reverify-result failure';$('reverify-result').textContent=e.message;}
  clearInterval(timer);renderSamples();renderClaims();
}
$('baseline-toggle').onchange=e=>{state.baseline=e.target.checked;renderComparison();renderDocument();focusSource();};$('reverify-button').onclick=reverify;
$('copy-code').onclick=async()=>{try{await navigator.clipboard.writeText(selectedClaim().ledger_rounds[state.round].code_or_query);$('copy-code').textContent='已复制';}catch{$('copy-code').textContent='请选择代码复制';}};
(async()=>{
  try{
    state.samples=await api('/api/samples');
    if(!state.samples.length)throw new Error('尚未导出开发轨迹');
    renderSamples();
    const preferred=state.samples.find(s=>s.sample_id===location.hash.slice(1)) ||
      state.samples.find(s=>s.verdict==='ERROR'&&s.rounds>=2) ||
      state.samples.find(s=>s.verdict==='ERROR') || state.samples[0];
    await loadSample(preferred.sample_id);
    loadManualIndex();
    const settings=await api('/api/settings').catch(()=>null);
    if(!settings){$('new-review').hidden=true;return;}
    $('submit-review').disabled=!settings.live;
    $('review-help').textContent=settings.live?
      '将正文和前文发给 '+settings.model+' 运行多步审校，另用正文作单轮对照。调用可能计费，请求会在本机缓存，请勿输入敏感材料。':
      '当前未启用在线审校。在仓库根目录运行 python -m project.src.web.server --live 后即可发送。';
  }catch(e){error('无法载入审稿台：'+e.message);}
})();

function renderMemory(){
  const metadata=state.data.metadata,claim=selectedClaim();
  $('memory-browse').textContent='关联前文 · '+(state.data.agent.manual_context_hits?.length||state.data.agent.context_anchors?.length||0)+' 条 ↗';
  $('manual-location').textContent=(metadata.chapter_file||state.data.agent.chapter_title)+' · '+(metadata.source_revision?.slice(0,7)||'样本历史版本')+' · '+(metadata.source_line_start?'L'+metadata.source_line_start+'–'+metadata.source_line_end:'');
  const hits=state.data.agent.manual_context_hits?.length?state.data.agent.manual_context_hits:state.data.agent.context_anchors||[];
  $('memory-summary').textContent='本节前文定义与约定 · '+hits.length+' 条关联片段（样本同版本）';
  $('manual-context-cards').replaceChildren();
  hits.forEach(hit=>{const node=document.createElement('article');const cited=hit.pid===claim?.context_anchor_pid||hit.cited_by?.includes(claim?.claim_id);node.className='memory-card'+(cited?' cited':'');node.innerHTML=`<div class="citation">${cited?'● 直接引用约束 · ':''}${escapeHTML(hit.chapter_file)} · ${escapeHTML(hit.section_heading||'前文')} · L${hit.line_start}–${hit.line_end} · ${escapeHTML(hit.pid)}</div>`+markdown(hit.text);math(node);$('manual-context-cards').append(node);});
  if(state.data.preceding){
    const input=document.createElement('article');
    input.className='memory-card';
    input.textContent='提交的前文 · '+state.data.preceding;
    $('manual-context-cards').append(input);
    $('memory-browse').textContent='查看提交的前文 ↗';
    $('memory-summary').textContent='送审时提供的前文';
  }else if(!hits.length)$('manual-context-cards').textContent=metadata.live?'本次未提供前文。':'这份历史轨迹没有保存前文片段；可通过全书浏览器人工查阅。';
}
async function loadManualIndex(){
  try{state.manual=await api('/api/manual/chapters');const info=state.manual.index;$('manual-index-status').textContent=`已挂载只读手册 ${info.chapter_count} 章 · ${info.paragraph_count.toLocaleString('en-US')} 段落 · 内存 BM25 索引`;
  $('manual-chapter-list').replaceChildren();state.manual.chapters.forEach(chapter=>{const details=document.createElement('details'),summary=document.createElement('summary');summary.textContent='第 '+Number((chapter.id.match(/\d+/)||[''])[0])+' 章 · '+chapter.title;details.append(summary);chapter.files.forEach(file=>{const button=document.createElement('button');button.textContent=file.split('/').at(-1).replace(/\.md$/,'');button.onclick=()=>browseChapter(file);details.append(button);});$('manual-chapter-list').append(details);});}
  catch(e){$('manual-index-status').textContent='手册索引暂不可用：'+e.message;}
}
let manualVersion=0,previousFocus=null;
async function openManual(){previousFocus=document.activeElement;$('manual-modal').hidden=false;if(!state.manual)await loadManualIndex();$('manual-query').focus();}
function closeManual(){$('manual-modal').hidden=true;manualVersion++;previousFocus?.focus();}
async function browseChapter(filename,pid){
  const version=++manualVersion;$('manual-search-status').textContent='读取只读章节…';
  try{const result=await api('/api/manual/chapter?path='+encodeURIComponent(filename));if(version!==manualVersion)return;
    const doc=$('manual-results');doc.innerHTML='<h2>'+escapeHTML(filename)+'</h2>';
    result.paragraphs.forEach(paragraph=>{const node=document.createElement('section');node.className='manual-paragraph';node.dataset.manualPid=paragraph.pid;node.innerHTML=`<div class="citation">${escapeHTML(paragraph.pid)} · L${paragraph.line_start}–${paragraph.line_end}</div>`+markdown(paragraph.text);math(node);doc.append(node);});
    $('manual-search-status').textContent=result.paragraphs.length+' 段 · HEAD 只读浏览 · 0 LLM';doc.scrollTop=0;if(pid)doc.querySelector('[data-manual-pid="'+CSS.escape(pid)+'"]')?.scrollIntoView({block:'center'});
  }catch(e){if(version===manualVersion)$('manual-search-status').textContent=e.message;}
}
async function searchManual(event){event?.preventDefault();const query=$('manual-query').value.trim();if(!query)return;const version=++manualVersion;$('manual-search-status').textContent='检索中…';
  try{const result=await api('/api/manual/search?q='+encodeURIComponent(query));if(version!==manualVersion)return;
    $('manual-search-status').textContent=`${result.hits.length} 条结果 · ${result.duration_ms.toFixed(1)} ms · 0 LLM`;
    $('manual-results').replaceChildren();result.hits.forEach(hit=>{const node=document.createElement('article');node.className='memory-card';node.tabIndex=0;node.innerHTML=`<div class="citation">${escapeHTML(hit.chapter_file)} · ${escapeHTML(hit.pid)} · L${hit.line_start}–${hit.line_end}</div>`+markdown(hit.text)+'<button class="text-button">在章节中查看 ↗</button>';math(node);node.querySelector('button').onclick=()=>browseChapter(hit.chapter_file,hit.pid);$('manual-results').append(node);});if(!result.hits.length)$('manual-results').textContent='没有匹配片段，请换一个概念或符号。';$('manual-results').scrollTop=0;
  }catch(e){if(version===manualVersion)$('manual-search-status').textContent=e.message;}
}
async function runProbe(){
  if(state.probeBusy||!selectedClaim())return;const key=currentProbeKey(),version=state.loadVersion,sample=state.data.agent.section_id,claim=selectedClaim().claim_id;state.probeBusy=true;$('probe-run').disabled=true;const began=performance.now();const timer=setInterval(()=>{$('probe-status').textContent='本地运行 '+Math.round(performance.now()-began)+' ms';},40);
  try{const result=await api('/api/sandbox/probe',{method:'POST',headers:{'Content-Type':'application/json'},body:json({sample_id:sample,claim_id:claim,code:$('probe-code').value})});if(version!==state.loadVersion||key!==currentProbeKey())return;
    $('probe-status').textContent=(result.status==='COMPLETED'?'完成':'执行失败')+' · '+result.duration_ms.toFixed(1)+' ms · 0 LLM';$('probe-output').hidden=false;$('probe-output').textContent=readable(result.stdout+(result.stderr?'\n'+result.stderr:''));
    if(result.status==='COMPLETED'){state.probes.set(key,result);renderEvidence();}else{state.probes.delete(key);renderEvidence();$('probe-notice').hidden=false;$('probe-notice').textContent='现场脚本未完成，图表保留原审计证据。请查看执行输出。';}
  }catch(e){$('probe-status').textContent=e.message;}
  finally{clearInterval(timer);state.probeBusy=false;$('probe-run').disabled=false;}
}
$('manual-open').onclick=openManual;$('memory-browse').onclick=()=>{openManual();$('manual-results').innerHTML=$('manual-context-cards').innerHTML;math($('manual-results'));};$('manual-close').onclick=closeManual;
$('manual-modal').onclick=e=>{if(e.target===$('manual-modal'))closeManual();};$('manual-search-form').onsubmit=searchManual;
document.addEventListener('keydown',e=>{if(!$('manual-modal').hidden){if(document.querySelector('.formula-dialog[open]'))return;if(e.key==='Escape')closeManual();if(e.key==='Tab'){const nodes=[...$('manual-modal').querySelectorAll('button,input,summary')].filter(n=>n.getClientRects().length&&!n.disabled),first=nodes[0],last=nodes.at(-1);if(e.shiftKey&&document.activeElement===first){e.preventDefault();last?.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first?.focus();}}}});
$('probe-run').onclick=runProbe;$('probe-reset').onclick=()=>{if(state.probeBusy)return;$('probe-code').value=selectedClaim()?.ledger_rounds[state.round]?.code_or_query||'';state.probes.delete(currentProbeKey());$('probe-output').hidden=true;$('probe-status').textContent='已恢复本轮脚本与证据';renderEvidence();};

$('new-review').onclick=()=>$('review-dialog').showModal();
$('close-review').onclick=()=>$('review-dialog').close();
$('review-form').onsubmit=async e=>{
  e.preventDefault();
  const button=$('submit-review');
  if(button.disabled||state.busy)return;
  button.disabled=true;
  $('review-status').textContent='正在运行单轮对照和多步审校，请稍候。';
  try {
    const item=await api('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},
      body:json({text:$('section').value,preceding:$('preceding').value})});
    state.samples=await api('/api/samples');
    await loadSample(item.sample_id);
    if(state.data?.metadata.sample_id!==item.sample_id)throw Error('审校完成，请在小节列表中选择本次记录。');
    history.replaceState(null,'',location.pathname+'#'+item.sample_id);
    $('review-dialog').close();
    $('review-status').textContent='';
  }catch(err){$('review-status').textContent=err.message;}
  finally{button.disabled=false;}
};
