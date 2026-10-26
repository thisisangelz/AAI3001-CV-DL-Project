'use strict';
(() => {
  const pkg=window.REVIEW_PACKAGE;
  const $=id=>document.getElementById(id);
  const choices=['FLAG_CORRECT','FLAG_INCORRECT','AMBIGUOUS','INSUFFICIENT_VISUAL_EVIDENCE'];
  const preview=new URLSearchParams(location.search).get('preview')==='1';
  if(!pkg || pkg.cases.length!==30){$('fatal').textContent='Review data missing. Extract the complete folder and open review/index.html in Chrome or Edge.';return;}
  const key='chimpact_native_pair_review_v1:'+pkg.fingerprint;
  const ids=new Map(pkg.cases.map(c=>[c.case_id,c]));
  const blank=()=>({schema:1,package_id:pkg.package_id,fingerprint:pkg.fingerprint,last_case:0,reviewer_name:'',records:{}});
  let state=blank(),blocked=false,saveOK=true;
  function validate(value){
    if(value.schema!==1||value.package_id!==pkg.package_id||value.fingerprint!==pkg.fingerprint||!value.records||typeof value.records!=='object'||Array.isArray(value.records)||typeof value.reviewer_name!=='string'||!Number.isInteger(value.last_case)||value.last_case<0||value.last_case>=pkg.cases.length)throw new Error('Backup belongs to a different package or has an invalid schema.');
    for(const [id,r] of Object.entries(value.records)){
      const c=ids.get(id);
      if(!c||r.case_id!==id||r.sample_id!==c.sample_id||r.candidate_class!==c.candidate_class||!['',...choices].includes(r.decision)||['reviewer_name','short_reason','optional_notes','reviewed_at'].some(k=>typeof r[k]!=='string'))throw new Error('Unknown case, changed source metadata or invalid review value.');
    }
    return value;
  }
  if(!preview){try{const saved=localStorage.getItem(key);if(saved)state=validate(JSON.parse(saved));}catch(e){blocked=true;$('fatal').textContent='Saved data cannot be loaded safely. No overwrite will occur. Use a separate browser profile or recover your backup. '+e.message;}}
  let index=state.last_case;
  const current=()=>pkg.cases[index];
  function record(c){return state.records[c.case_id]||{case_id:c.case_id,sample_id:c.sample_id,candidate_class:c.candidate_class,decision:'',reviewer_name:'',short_reason:'',optional_notes:'',reviewed_at:''};}
  const complete=r=>choices.includes(r.decision)&&r.reviewer_name.trim()&&r.short_reason.trim();
  function persist(){
    if(preview){$('status').textContent='Test preview: no save';return false;}
    if(blocked){$('status').textContent='Storage conflict: export backup before continuing';$('status').className='error';return false;}
    try{localStorage.setItem(key,JSON.stringify(state));saveOK=true;$('status').textContent='Saved locally';$('status').className='';return true;}
    catch(e){saveOK=false;$('status').textContent='SAVE FAILED: export JSON now. '+e.message;$('status').className='error';return false;}
  }
  function list(){
    const count=pkg.cases.filter(c=>complete(record(c))).length;
    $('counter').textContent=`${count} / ${pkg.cases.length} complete`;$('progress').value=count;
    $('list').replaceChildren();
    for(const [n,c] of pkg.cases.entries()){
      const done=!!complete(record(c));
      if(($('filter').value==='pending'&&done)||($('filter').value==='complete'&&!done))continue;
      const b=document.createElement('button');b.textContent=`${c.case_id}: ${done?'completed':'incomplete'}`;b.setAttribute('aria-current',String(n===index));b.onclick=()=>show(n);$('list').append(b);
    }
  }
  function refreshDecision(){
    const r=record(current());
    for(const b of $('decisions').children)b.setAttribute('aria-pressed',String(r.decision===b.dataset.value));
    $('formStatus').textContent=complete(r)?'Complete. Saved locally; export to share.':'Draft: decision, reviewer name and short reason are required.';
    list();
  }
  function update(fields){
    if(blocked||preview)return;
    const c=current(),r={...record(c),...fields};
    if(fields.decision&&!r.reviewed_at)r.reviewed_at=new Date().toISOString();
    state.records[c.case_id]=r;
    state.reviewer_name=$('name').value;
    persist();refreshDecision();
  }
  function show(n){
    index=Math.max(0,Math.min(pkg.cases.length-1,n));state.last_case=index;
    const c=current(),r=record(c);
    $('caseTitle').textContent=`${c.case_id} (${index+1}/${pkg.cases.length})`;
    $('question').textContent=c.review_question;
    $('given').textContent='GIVEN labels at anchor: '+JSON.parse(c.given_labels).join(', ');
    $('meta').textContent=`Video: ${c.video} | Anchor source frame ${c.anchor_frame} at ${c.anchor_time_seconds.toFixed(3)}s | Target UUID: ${c.target_chimp_uuid} | Sample: ${c.sample_id}`;
    $('definition').replaceChildren();
    for(const text of [`Official ChimpACT definition: ${c.official_definition}`,`Inclusion: ${c.ethogram_inclusion}`,`Exclusion / limits: ${c.ethogram_exclusion}`]){const p=document.createElement('p');p.textContent=text;$('definition').append(p);}
    const link=document.createElement('a');link.href=c.ethogram_source;link.target='_blank';link.rel='noopener';link.textContent='Official Appendix A.1 ethogram';$('definition').append(link);
    $('interpretation').textContent=c.decision_interpretation;
    $('video').pause();$('video').src=c.review_video;$('video').playbackRate=Number($('speed').value);
    $('anchor').src=c.anchor_image;$('anchorLink').href=c.anchor_image;
    $('name').value=r.reviewer_name||state.reviewer_name;$('reason').value=r.short_reason;$('notes').value=r.optional_notes;
    $('prev').disabled=index===0;$('next').disabled=index===pkg.cases.length-1;
    if(!blocked&&!preview)persist();refreshDecision();
  }
  for(const choice of choices){const b=document.createElement('button');b.dataset.value=choice;b.textContent=choice;b.disabled=preview||blocked;b.onclick=()=>update({decision:choice,reviewer_name:$('name').value});$('decisions').append(b);}
  $('name').oninput=()=>update({reviewer_name:$('name').value});$('reason').oninput=()=>update({short_reason:$('reason').value,reviewer_name:$('name').value});$('notes').oninput=()=>update({optional_notes:$('notes').value,reviewer_name:$('name').value});
  $('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);$('filter').onchange=list;
  $('saveNext').onclick=()=>{if(!complete(record(current()))){$('formStatus').textContent='Please enter a decision, reviewer name and short reason first.';return;}if(persist()&&saveOK)show(index+1);};
  $('speed').onchange=()=>{$('video').playbackRate=Number($('speed').value);};$('replay').onclick=()=>{$('video').currentTime=0;$('video').play().catch(e=>{$('fatal').textContent=e.message;});};
  $('video').onerror=()=>{$('fatal').textContent='Video could not load. Keep review/ and media/ as sibling folders. Open locally in Chrome or Edge.';};
  function download(name,content,type){const url=URL.createObjectURL(new Blob([content],{type}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  function csvCell(value){let text=String(value??'');if(/^\s*[=+@-]/.test(text))text="'"+text;return '"'+text.replaceAll('"','""')+'"';}
  $('export').onclick=()=>{if(preview)return;const columns=['case_id','sample_id','candidate_class','decision','reviewer_name','short_reason','optional_notes','reviewed_at'];const lines=[columns,...pkg.cases.map(c=>columns.map(k=>record(c)[k]))];download('ChimpACT_native_label_review.csv','\uFEFF'+lines.map(r=>r.map(csvCell).join(',')).join('\r\n')+'\r\n','text/csv;charset=utf-8');};
  $('backup').onclick=()=>{if(!preview)download('ChimpACT_native_label_review_backup.json',JSON.stringify(state,null,2),'application/json');};
  $('restore').onclick=()=>{if(!preview&&!blocked)$('import').click();};
  $('import').onchange=async()=>{
    const file=$('import').files[0];if(!file)return;
    try{const incoming=validate(JSON.parse(await file.text()));const conflicts=Object.keys(incoming.records).filter(id=>state.records[id]&&JSON.stringify(state.records[id])!==JSON.stringify(incoming.records[id]));if(conflicts.length&&!confirm(`Replace ${conflicts.length} differing local review records? Export your backup first. Cancel preserves all local work.`))return;
      // Empty backup rows never erase existing work.
      for(const [id,r] of Object.entries(incoming.records))if(r.decision||r.reviewer_name||r.short_reason||r.optional_notes)state.records[id]=r;
      state.reviewer_name=incoming.reviewer_name;state.last_case=incoming.last_case;persist();show(state.last_case);
    }catch(e){$('fatal').textContent='Restore rejected: '+e.message;}finally{$('import').value='';}
  };
  window.addEventListener('storage',event=>{if(event.key===key){blocked=true;$('fatal').textContent='Another tab changed the saved reviews. This tab is blocked from overwriting them. Export a backup and reload.';persist();}});
  if(preview){$('previewNotice').hidden=false;for(const id of ['name','reason','notes','export','backup','restore','saveNext'])$(id).disabled=true;}
  show(index);
})();
