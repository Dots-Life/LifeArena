// Optional shared notes for the current shopping pair; votes remain authoritative.
const el=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
function conciseItems(checklist) {
  const result = [], seen = new Map();
  for (const item of checklist?.items || []) {
    if (!item.quote || item.kind === 'evidence_integrity') continue;
    const label = String(item.quote).replace(/^[“「"'\s]+|[”」"'\s。；]+$/g, '').trim();
    if (!label || /^(请帮我|请推荐|帮我挑).{0,20}[：:]?$/.test(label)) continue;
    if (seen.has(label)) {
      seen.get(label).id += '+' + item.id;
      continue;
    }
    const row = {id: item.id, label};
    result.push(row);
    seen.set(label, row);
  }
  return result;
}
export function mountShoppingChecks({pair,api,onReason}) {
  const root=document.getElementById('pv-judge'),stage=root.querySelector('.stage');
  const aside=el('aside');aside.className='shopping-check-sidebar';
  aside.append(el('h2','看这几项'));
  const hint=el('p','按需标记，不必填满');hint.className='check-hint';aside.append(hint);
  const counts=el('p');counts.className='check-counts';aside.append(counts);
  const table=el('table');table.className='shopping-check-table';
  const head=el('thead'),hr=el('tr');for(const t of ['要求','A · 左','B · 右'])hr.append(el('th',t));head.append(hr);table.append(head);
  const body=el('tbody');table.append(body);aside.append(table);
  const legend=el('p','✓ 满足　× 不满足　? 待核实');legend.className='check-hint';aside.append(legend);
  const status=el('p','读取标记…');status.className='check-save';aside.append(status);
  const retry=el('button','重试保存');retry.type='button';retry.hidden=true;aside.append(retry);
  const reason=el('button','把问题带入理由');reason.type='button';reason.className='check-reason';reason.disabled=true;aside.append(reason);
  let items=[],marks={},loaded=false,dirty=false,disposed=false,timer,chain=Promise.resolve();
  const sourceLists=new Map(),states=[['pass','✓','满足'],['fail','×','不满足'],['unknown','?','待核实']];
  root.classList.add('shopping-with-checks');stage.after(aside);
  for(const [side,label] of [['left','A · 左'],['right','B · 右']])root.querySelector('[data-side="'+side+'"] .tag').textContent=label;
  const save=()=>{
    clearTimeout(timer);
    if(!dirty||disposed)return chain;
    const snapshot=JSON.parse(JSON.stringify(marks));dirty=false;status.textContent='保存中…';retry.hidden=true;
    chain=chain.catch(()=>{}).then(()=>api('api/panel/checks/'+encodeURIComponent(pair.assignment_id),{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({marks:snapshot})})).then(()=>{
      if(!disposed)status.textContent=dirty?'待保存':'已保存';
    }).catch(e=>{if(!disposed){dirty=true;status.textContent='保存失败';retry.hidden=false;}throw e;});
    chain.catch(()=>{});return chain;
  };
  function update(){
    const issue=[];
    for(const [side,label] of [['left','A'],['right','B']]){
      const values=marks[pair[side].run_id]||{};
      for(const item of items)if(['fail','unknown'].includes(values[item.id]))issue.push(label+'：'+item.label+'（'+(values[item.id]==='fail'?'不满足':'待核实')+'）');
    }
    counts.textContent=['left','right'].map((side,i)=>('AB'[i])+' 已查 '+items.filter(x=>(marks[pair[side].run_id]||{})[x.id]).length+'/'+items.length).join(' · ');
    reason.disabled=!issue.length;reason.onclick=()=>onReason(issue.join('；'));
  }
  function render(){
    body.replaceChildren();
    for(const item of items){
      const tr=el('tr');tr.append(el('th',item.label));
      for(const side of ['left','right']){
        const td=el('td'),run=pair[side].run_id;td.className='check-options';
        for(const [value,symbol,label] of states){
          const b=el('button',symbol);b.type='button';b.dataset.value=value;b.setAttribute('aria-label',(side==='left'?'A':'B')+' '+item.label+'：'+label);
          b.setAttribute('aria-pressed',String(marks[run]?.[item.id]===value));b.disabled=!loaded;
          b.onclick=()=>{marks[run]??={};if(marks[run][item.id]===value)delete marks[run][item.id];else marks[run][item.id]=value;
            dirty=true;status.textContent='待保存';render();clearTimeout(timer);timer=setTimeout(save,350);};
          td.append(b);
        }
        tr.append(td);
      }body.append(tr);
    }update();
  }
  function receive(event){
    const side=event.target.closest('#viewer-left')?'left':event.target.closest('#viewer-right')?'right':null;
    if(!side||!event.detail.src.includes(pair[side].run_id))return;
    sourceLists.set(side,conciseItems(event.detail.checklist));
    if(sourceLists.size===2&&JSON.stringify(sourceLists.get('left'))!==JSON.stringify(sourceLists.get('right'))){
      items=[];hint.textContent='两份核查项不一致，请按题面判断';render();return;
    }
    items=sourceLists.get(side);if(!items.length)hint.textContent='请直接按题面判断';render();
  }
  root.addEventListener('shopping-checks-ready',receive);
  const ready=api('api/panel/checks/'+encodeURIComponent(pair.assignment_id)).then(data=>{
    if(disposed)return;marks=data.marks||{};loaded=true;status.textContent=data.updated_at?'已恢复标记':'尚未标记';render();
  }).catch(()=>{if(!disposed){status.textContent='暂时无法读取标记，请刷新';}});
  retry.onclick=()=>save().catch(()=>{});
  return {flush:async()=>{await ready;await save();},lock:()=>{loaded=false;render();reason.disabled=true;},
    destroy:()=>{disposed=true;clearTimeout(timer);root.removeEventListener('shopping-checks-ready',receive);aside.remove();root.classList.remove('shopping-with-checks');}};
}
