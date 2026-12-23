'use strict';

// Display only. Never rewrite a trace, a student's answer, or executable code.
window.Formula = (() => {
  const options = {trust:false, strict:'ignore', maxExpand:500, maxSize:20,
    preProcess:tex=>tex.replace(/([_^])\\(inf|sup)\b/g,'$1{\\$2}')};
  const delimiters = [
    {left:'$$',right:'$$',display:true}, {left:'\\[',right:'\\]',display:true},
    {left:'\\(',right:'\\)',display:false}, {left:'$',right:'$',display:false}
  ];
  const symbols = {
    'α':'alpha','β':'beta','γ':'gamma','π':'pi','θ':'theta','ε':'varepsilon','Σ':'sum','∑':'sum',
    '∞':'infty','≤':'le','≥':'ge','≠':'ne','≈':'approx','∈':'in','→':'to','←':'gets',
    '×':'times','·':'cdot','÷':'div','√':'sqrt'
  };
  // Only short, recognisable arithmetic fragments. Leave prose, IDs and code alone.
  const chunks = /(?:\([\u3400-\u9fff]{1,8}\)|[a-zA-Z0-9αβγπεθΣ∑∞≤≥≠≈∈→←×·÷√²³+−=<>^_!*/().,|'{}\[\] \-])+/g;
  const atom = /(?:\\sqrt\{[\d.a-z]+\}|\\varepsilon *|\|[A-Za-z]\||N_\{\\mathrm\{[A-Z]+\}\}|\([^()]+\)|(?:\d+(?:\.\d+)?!?|[A-Za-z])(?:[_^](?:\{[^{}]+\}|[A-Za-z0-9]))?)/.source;
  const fraction = new RegExp('(?<![\\w/})])('+atom+')/('+atom+')(?![\\w/^{(])','g');
  function unwrap(term) {
    return term.startsWith('(') && term.endsWith(')') ? term.slice(1,-1) : term;
  }
  function toTex(raw) {
    raw=raw.replace(/\bepsilon\b/g,'ε').replace(/\bI\[([a-z]) in ([A-Z])\]/g,'I[$1∈$2]');
    if(raw.includes('ε-greedy'))return;
    if (/^\d+-\d+$|^\d{4}\/\d{1,2}$|\d+\.\d+\.\d+|^[-+<>*=^_]+$/.test(raw))return;
    if (!raw || raw.length>240 || /[\\$]|\.{3}|\/\//.test(raw)) return;
    if (!/\d[eE][+-]?\d|[αβγπεθΣ∑∞≤≥≠≈∈→←×÷√²³=<>^_+]|[0-9a-zA-Z)]\s*[·*/−-]\s*[(0-9a-zA-Z]/.test(raw)
        && !/^(?:[a-zA-Z]|\(\d+,\s*\d+\)|\d+!)$/.test(raw)) return;
    const words=raw.match(/[a-zA-Z]{2,}/g)||[];
    if(words.some(w=>!/^(?:IDS|BFS|Infection|Fever|false|true|sum|cos|log|pi|alpha|sqrt|argmax|maxQ?|expansion)$/.test(w)))return;
    if(/[\u3400-\u9fff]/.test(raw) && !/[A-Za-zπ]\([\u3400-\u9fff]+\)/.test(raw))return;
    if (/\bP\d+\b|[A-Za-z]{2,}-|[<>]=|[=+×·/^_-]$|^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}$/.test(raw)) return;
    const pairs={')':'(',']':'[','}':'{'};
    const stack=[];
    for(const c of raw){
      if('([{'.includes(c))stack.push(c);
      if(pairs[c] && stack.pop()!==pairs[c])return;
    }
    if(stack.length)return;
    const tex=raw
      .replace(/(\w)\.\.(\w)/g,'$1,\\ldots,$2')
      .replace(/\(([\u3400-\u9fff]+)\)/g,'(\\text{$1})')
      .replace(/\bargmax\b/g,'\\arg\\max ')
      .replace(/−/g,'-').replace(/²/g,'^{2}').replace(/³/g,'^{3}')
      .replace(/(\d+(?:\.\d+)?)e([+-]?\d+)\b/gi,'$1\\times 10^{$2}')
      .replace(/\^(\d+(?:\.\d+)?)/g,'^{$1}')
      .replace(/_(IDS|BFS)\b/g,'_{\\mathrm{$1}}')
      .replace(/\bBFS_expansion\b/g,'\\mathrm{BFS}_{\\mathrm{expansion}}')
      .replace(/\b(Infection|Fever|true|false)\b/g,'\\mathrm{$1}')
      .replace(/\b([asv])(\d+)\b/g,'$1_{$2}')
      .replace(/sqrt\(([^()]+)\)|√(\d+(?:\.\d+)?)/g,(_,a,b)=>'\\sqrt{'+(a||b)+'}')
      .replace(/\blog10\b/g,'\\log_{10}')
      .replace(/\b(sum|cos|pi|alpha)(?=\b|_)|max(?=[Q_\s(])/g,name=>'\\'+name+' ')
      .replace(/[αβγπεθΣ∑∞≤≥≠≈∈→←×·÷√]/g,c=>'\\'+symbols[c]+' ')
      .replace(/\|\|/g,'\\Vert ').replace(/\^\*/g,'^{\\ast}').replace(/\*/g,'\\cdot ')
      .replace(/I\[([a-z])\\in ([A-Z])\]\/\|([A-Z])\|/g,'\\frac{\\mathbb{1}[$1\\in $2]}{|$3|}')
      .replace(/\{([a-z]_\{\d+\})\}/g,'\\{$1\\}')
      .replace(fraction,(_,a,b)=>'\\frac{'+unwrap(a)+'}{'+unwrap(b)+'}');
    return tex;
  }

  // Trace excerpts can start inside a larger equation, without the source delimiters.
  function prepare(text) {
    const source=String(text??'');
    if (/[$\x60]|\\[([]/.test(source)) return source;
    if (source.includes('\\') && /^[\x20-\x7e\s]+$/.test(source.replace(/\\text\{[^{}]*\}/g,'')) && source.includes('&'))
      return '\\[\\begin{aligned}'+source+'\\end{aligned}\\]';
    return source.replace(/[^\u3400-\u9fff，。；：？！\n]+/g,part=>{
      const raw=part.trim();
      if(/^[A-Z]\\[A-Z]$/.test(raw)) return part.replace(raw,()=>'$'+raw.replace('\\','\\setminus ')+'$');
      if(!/\\(?:frac|sqrt|sum|mathbf|mathbb|text|cos|cdot|dots|setminus|partial|ln|lim|infty|inf|gamma|pi|theta)\b/.test(raw))return part;
      let tex=raw;
      if(tex.includes('&')) tex='\\begin{aligned}'+tex+'\\end{aligned}';
      try { katex.renderToString(options.preProcess(tex),{...options,throwOnError:true}); }
      catch { return part; }
      return part.replace(raw,()=>'\\('+tex+'\\)');
    });
  }

  function typesetText(node) {
    const text=node.data;
    if(!text.trim() || /[$\\\x60]|https?:/.test(text))return;
    const parts=document.createDocumentFragment();
    let end=0;
    for(const match of text.matchAll(chunks)){
      const raw=match[0].trim();
      const tex=toTex(raw);
      if(!tex)continue;
      const span=document.createElement('span');
      try{ katex.render(tex,span,{...options,throwOnError:true}); }
      catch { continue; }
      const start=match.index+match[0].indexOf(raw);
      parts.append(text.slice(end,start),span);
      end=start+raw.length;
      if(raw.length<16 && /[。，；！？、]/.test(text[end]||'')){
        span.className='formula-tail';
        span.append(text[end++]);
      }
    }
    if(end)node.replaceWith(parts,text.slice(end));
  }

  function render(el, infer=true) {
    if(!window.renderMathInElement || !window.katex)return;
    renderMathInElement(el,{...options,delimiters,throwOnError:false,ignoredClasses:['katex','katex-error','check-params','citation']});
    if(infer){
      const walker=document.createTreeWalker(el,NodeFilter.SHOW_TEXT);
      const nodes=[];
      while(walker.nextNode()){
        if(!walker.currentNode.parentElement.closest('pre,code,script,style,textarea,svg,.katex,.katex-error,.check-params,.citation,.number-pair'))nodes.push(walker.currentNode);
      }
      nodes.forEach(typesetText);
    }
    for(const math of el.querySelectorAll('.katex')){
      if(math.closest('button,a,summary,label,.claim-paragraph:not(.selected)') || el.matches('button'))continue;
      math.classList.add('inspect-formula');
      math.setAttribute('role','button');
      math.tabIndex=0;
      math.title='放大公式 · 复制LaTeX';
      math.setAttribute('aria-haspopup','dialog');
      if(!math.closest('.katex-display') && math.parentNode){
        const host=(math.parentNode.tagName==='SPAN' && math.parentNode.childNodes.length===1 && !math.parentNode.className)
          ? math.parentNode : math;
        const next=host.nextSibling;
        const tex=math.querySelector('annotation')?.textContent||'';
        if(host.parentNode && next && next.nodeType===3 && tex.length<=80){
          const tail=next.data.match(/^[）)】》」』、，。；：！？.,;:!?]+/);
          if(tail){
            const keep=document.createElement('span');
            keep.className='formula-keep';
            host.before(keep);
            keep.append(host,document.createTextNode(tail[0]));
            next.data=next.data.slice(tail[0].length);
          }
        }
      }
    }
  }

  const popup=document.createElement('dialog');
  popup.className='formula-dialog';
  popup.setAttribute('aria-label','公式详情');
  popup.innerHTML='<div class="formula-head"><strong>公式详情</strong><button type="button" aria-label="关闭公式详情">关闭 ×</button></div>'+
    '<div class="formula-preview"></div><label>LaTeX<textarea readonly rows="3" spellcheck="false"></textarea></label>'+
    '<div class="formula-actions"><span role="status"></span><button type="button">复制LaTeX</button></div>';
  document.body.append(popup);
  const source=popup.querySelector('textarea'), status=popup.querySelector('[role=status]');
  popup.querySelector('.formula-head button').onclick=()=>popup.close();
  popup.querySelector('.formula-actions button').onclick=async()=>{
    try{await navigator.clipboard.writeText(source.value);status.textContent='已复制';}
    catch{source.select();status.textContent='已选中，请手动复制';}
  };
  function inspect(e){
    if(e.type==='keydown' && !['Enter',' '].includes(e.key))return;
    const target=e.target.closest?.('.inspect-formula');
    if(!target||popup.open)return;
    // In the chapter reader, the first click opens the review for a marked formula.
    const mark=target.closest('#book mark[data-index]');
    if(mark && (!mark.classList.contains('active') || matchMedia('(max-width:800px)').matches)){
      e.preventDefault();
      mark.click();
      return;
    }
    const tex=target.querySelector('annotation')?.textContent;
    if(!tex)return;
    e.preventDefault();
    e.stopPropagation();
    status.textContent='';
    source.value=tex;
    katex.render(tex,popup.querySelector('.formula-preview'),{...options,displayMode:true,throwOnError:false});
    popup.showModal();
  }
  document.addEventListener('click',inspect,true);
  document.addEventListener('keydown',inspect,true);
  return {render,prepare};
})();
