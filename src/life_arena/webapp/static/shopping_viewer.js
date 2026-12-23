import { mountProductPanels } from "./shopping_products.js";
const node = (tag, text) => { const n=document.createElement(tag); if(text!=null)n.textContent=text; return n; };
// Existing handoff Markdown HTML is reduced to inert formatting nodes.
function formatted(html) {
  const parsed=document.createElement('template');parsed.innerHTML=html;
  const allowed=new Set('P H1 H2 H3 H4 H5 H6 UL OL LI TABLE THEAD TBODY TR TH TD STRONG EM CODE PRE BLOCKQUOTE HR BR'.split(' '));
  const copy=n=>{
    if(n.nodeType===3)return document.createTextNode(n.textContent);
    const out=allowed.has(n.tagName)?document.createElement(n.tagName.toLowerCase()):document.createDocumentFragment();
    for(const child of n.childNodes)out.append(copy(child));
    return out;
  };
  return copy(parsed.content);
}
export const shoppingViewer={
  mount(host,{src,openImageLightbox}) {
    const wrap=node('section');wrap.className='shopping-review';
    const status=node('p','正在读取选购建议…');wrap.append(status);host.replaceChildren(wrap);
    let ready=false, seenCallback=null;
    fetch(src).then(r=>{if(!r.ok)throw new Error('HTTP '+r.status);return r.json();}).then(data=>{
      if(data.schema_version!==1 || typeof data.answer!=='string' || !data.answer.trim())throw new Error('答案格式不完整');
      status.remove();
      const answer=node('div');answer.className='shopping-answer';if(data.answer_html){answer.append(formatted(data.answer_html));answer.classList.add('formatted');}else answer.textContent=data.answer;wrap.append(answer);
      answer.classList.add('is-collapsed');
      const expand=node('button','展开完整答案');expand.type='button';expand.className='shopping-expand';
      expand.setAttribute('aria-expanded','false');
      expand.addEventListener('click',()=>{const collapsed=answer.classList.toggle('is-collapsed');expand.textContent=collapsed?'展开完整答案':'收起完整答案';expand.setAttribute('aria-expanded',String(!collapsed));});
      wrap.append(expand);
      requestAnimationFrame(()=>{if(answer.scrollHeight<=answer.clientHeight+2){answer.classList.remove('is-collapsed');expand.hidden=true;}});

      host.dispatchEvent(new CustomEvent('shopping-checks-ready',{bubbles:true,detail:{src,checklist:data.checklist}}));
      const products=node('details');products.className='model-products';products.shoppingEvidence=data.evidence;
      const sum=node('summary','商品与图片');const count=node('span');count.className='product-count';sum.append(count);
      const template=node('template');template.content.append(document.createTextNode(data.answer));
      const body=node('div');body.className='product-body';products.append(sum,template,body);wrap.append(products);
      mountProductPanels(wrap, {openImage: src => openImageLightbox([src], 0, "商品留档原图")});ready=true;seenCallback?.();
    }).catch(e=>{status.textContent='无法读取这份答案：'+e.message;});
    return {element:wrap,whenSeen(fn){seenCallback=fn;if(ready)fn();}};
  }
};
