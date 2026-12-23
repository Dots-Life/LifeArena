/* 只读当前轨迹的商品快照；不请求外部商品页，不判断推荐是否正确。 */
function collectProducts(run) {
  const catalog = new Map();
  for (const step of run.steps || []) for (const call of step.ecom?.calls || []) {
    let current = null;
    for (const part of call.parts || []) {
      if (part.type === 'image') {
        if (current) current.parts.push(part);
        continue;
      }
      if (part.type !== 'text') continue;
      const text = part.text || '';
      const marker = /(?:^|\n)[ \t]*(?:type:[ \t]*(?:sku|smzdm_product)[ \t]*\n[ \t]*)?id:[ \t]*((?:sku|smzdm)-[A-Za-z0-9]+)(?=\s|$)/g;
      let match, cursor = 0;
      while ((match = marker.exec(text))) {
        if (current && match.index > cursor) current.parts.push({type:'text',text:text.slice(cursor,match.index)});
        const id = match[1];
        current = {id, step:step.index, call:call.name, raw:call.rawResultUrl, timestamp:step.timestamp, parts:[]};
        if (!catalog.has(id)) catalog.set(id, []);
        catalog.get(id).push(current);
        cursor = match.index;
      }
      if (current) current.parts.push({type:'text',text:text.slice(cursor)});
    }
  }
  return catalog;
}
function mentionedProducts(answer, catalog) {
  const ids = [...new Set(answer.match(/\b(?:sku|smzdm)-[A-Za-z0-9]+\b/g) || [])];
  const refs = answer.match(/\b(?:img|cmt)-[A-Za-z0-9]+-[A-Za-z0-9]+\b/g) || [];
  for (const [id, records] of catalog) {
    if (!ids.includes(id) && records.some(r => r.parts.some(p => p.type === 'text' && refs.some(ref => p.text.includes(ref))))) ids.push(id);
  }
  return ids;
}
// 仅从答案现成的结论段提取编号，不让展示代码编造推荐关系。
function conclusionProducts(answer) {
  const sections=answer.split(/(?=^#{1,6}\s)/m);
  const candidates=sections.filter(s=>/^(?:#{1,6}\s)[^\n]*(?:结论|最终买法|最终建议|最终推荐|购买清单|推荐方案|首选)/.test(s));
  const positiveIds = block => {
    const lines=block.split(/\n|(?<=[。！？；])\s*/);
    const keep=lines.filter(l=>!/(?:不推荐|不建议|不选|排除|超预算|别选错|可选|非必需)/.test(l));
    return [...new Set(keep.join('\n').match(/\b(?:sku|smzdm)-[A-Za-z0-9]+\b/g)||[])];
  };
  // 明确首选的购买句优先于结论整段。结论还会讨论颜色、淘汰项和旁证，
  // 它们出现商品编号不代表用户应该购买。保留同一购买句中的多件组合。
  for(const section of candidates){
    const units=section.split(/\n(?=[ \t]*(?:[-*+]\s|\d+[.)、]\s*))/);
    for(const unit of units){
      const paragraphs=unit.split(/\n\s*\n/);
      for(const paragraph of paragraphs){
        const line=paragraph.replace(/^#{1,6}[^\n]*\n?/,'').trim();
        if(!/^(?:[-*+]\s*|\d+[.)、]\s*)?(?:\*\*)?(?:首选|主推|主购|最终推荐|最终购买|推荐购买|建议购买|推荐\s*(?:sku-|smzdm-)|买\s*(?:\*\*)?(?:sku-|smzdm-))/.test(line))continue;
        const ids=positiveIds(line);if(ids.length)return {ids,excerpt:line};
      }
    }
  }
  for(const section of candidates){const ids=positiveIds(section);if(ids.length)return {ids,excerpt:section.trim()};}
  for(const paragraph of answer.split(/\n\s*\n/)){
    if(!/(?:推荐|首选|主购|建议买)/.test(paragraph))continue;
    const ids=positiveIds(paragraph);if(ids.length)return {ids,excerpt:paragraph.trim()};
  }
  return {ids:[],excerpt:''};
}
if (typeof module !== 'undefined') module.exports = {collectProducts, mentionedProducts, conclusionProducts};
function mountProductPanels(root=document, {openImage}={}) {
  const el = (tag, cls, text) => { const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n; };
  function recordView(record) {
    const box=el('div','product-record');
    const origin=el('p','muted','查询步骤 '+record.step+' · '+record.call+(record.timestamp?' · '+record.timestamp:''));
    if (record.raw?.startsWith('/raw/')) { const a=el('a',null,' 查看本次原始返回 ↗');a.href=record.raw;a.target='_blank';a.rel='noopener';origin.append(a); }
    const specs=el('details','product-specs');specs.append(el('summary',null,'查看完整商品资料'),origin);
    const gallery=el('div','product-gallery');let imageLabel='商品图片';
    for (const p of record.parts) {
      if(p.type==='image') {
        if (!/^data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/.test(p.src||''))continue;
        const fig=el('figure');const link=el('a');link.href=p.src;link.target='_blank';link.rel='noopener';
        link.addEventListener('click',event=>{if(openImage){event.preventDefault();openImage(p.src);}});
        const img=el('img');img.src=p.src;img.alt=imageLabel;img.loading='lazy';link.append(img);fig.append(link,el('figcaption',null,imageLabel+' · 点击放大'));gallery.append(fig);continue;
      }
      const text=(p.text||'').trim();if(!text)continue;
      if (/^[-\s]*(?:商品展示图|商品描述图|评价图)?\s*img-[A-Za-z0-9]+-[A-Za-z0-9]+\s*$/.test(text)) {imageLabel=text.replace(/^[-\s]+/,'');continue;}
      for (const section of text.split(/(^--+[^\n]+--+$)/m)) {
        if(!section.trim())continue;
        specs.append(/^--+[^\n]+--+$/.test(section)?el('h5',null,section.replace(/^-+\s*|\s*-+$/g,'')):el('div','product-text',section.trim()));
      }
    }
    if(gallery.children.length)box.append(gallery);
    box.append(specs);
    return box;
  }
  for (const panel of root.querySelectorAll('.model-products')) {
    if(panel.dataset.bound)continue;panel.dataset.bound='true';
    panel.addEventListener('toggle',async () => {
      if(!panel.open || panel.dataset.loaded || panel.dataset.loading)return;
      panel.dataset.loading='true';const body=panel.querySelector('.product-body');body.replaceChildren(el('p','muted','正在读取本次商品资料…'));
      try {
        const run=panel.shoppingEvidence;
        if(!run)throw new Error('没有随答案封存的商品证据');
        const catalog=collectProducts(run),answer=(panel.querySelector('template').content.textContent ?? panel.querySelector('template').textContent ?? ''),ids=mentionedProducts(answer,catalog);
        body.replaceChildren();

        const conclusion=conclusionProducts(answer),mainIds=conclusion.ids.filter(id=>ids.includes(id)),mainSet=new Set(mainIds);


        const main=el('div','main-products');body.append(main);
        if(!mainIds.length)main.append(el('p','muted','未定位到带商品编号的明确结论，请以答案原文为准。'));

        if(!ids.length)body.append(el('p','muted','答案没有可定位的商品编号，请结合答案原文及原始轨迹核对。'));
        for(const id of mainIds) {
          const records=catalog.get(id)||[],unique=[];const seen=new Set();
          for(const r of records) {const key=JSON.stringify(r.parts);if(!seen.has(key)){seen.add(key);unique.push(r);}}
          // 详情优先；不同时间或内容的记录全部保留，不跨SKU合并。
          unique.sort((a,b)=>Number(b.call.includes('fetch_product'))-Number(a.call.includes('fetch_product')) || b.step-a.step);
          const product=el('details','product-card');product.open=mainIds.length===1;
          const allText=unique.flatMap(r=>r.parts.filter(p=>p.type==='text').map(p=>p.text)).join('\n');
          const name=allText.match(/(?:商品名称|名称):\s*([^\n]+)/)?.[1]||id;
          const finalPrice=allText.match(/到手价:\s*([^\n]+)/)?.[1];
          const listPrice=allText.match(/(?:^|\n)价格:\s*([^\n]+)/)?.[1];
          const price=finalPrice?'到手 '+finalPrice:(listPrice?'标价 '+listPrice:'');
          const sum=el('summary');sum.append(el('strong',null,name),el('span','product-meta',id+(price?' · '+price:'')));product.append(sum);

          if(!unique.length)product.append(el('p','muted','轨迹中未定位到该商品的详情记录。保留编号供核对，不用其他商品资料替代。'));
          else {
            if(!unique.some(r=>r.call.includes('fetch_product')))product.append(el('p','evidence-note','只有搜索摘要，没有读取该商品详情。'));
            unique.forEach((r,i)=>{if(i===0){product.append(recordView(r));return;}const snapshot=el('details','product-snapshot');snapshot.append(el('summary',null,'其他查询记录 · '+(r.call.includes('fetch_product')?'详情':'摘要')),recordView(r));product.append(snapshot);});
          }
          main.append(product);
        }
        panel.querySelector('.product-count').textContent=' · '+mainIds.length+' 件';panel.dataset.loaded='true';
      }catch(error){body.replaceChildren(el('p','evidence-note','资料暂未加载成功：'+error.message+'。收起后展开可重试。'));}
      finally{delete panel.dataset.loading;}
    });
  }
}
export { mountProductPanels };
