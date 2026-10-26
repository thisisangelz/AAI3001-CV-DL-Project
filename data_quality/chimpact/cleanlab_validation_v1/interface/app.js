"use strict";
let data, current=0, dirty=false;
const $=id=>document.getElementById(id);
const remembered=key=>{try{return localStorage.getItem(key);}catch{return null;}};
const remember=(key,value)=>{try{localStorage.setItem(key,value);}catch{}};
function setMessage(text,error=false){$("message").textContent=text;$("message").style.color=error?"#a52424":"#126a70";}
function decisions(){return new Map(data.decisions.map(r=>[r.sample_id,r]));}
function render(){
 const row=data.samples[current],saved=decisions().get(row.sample_id);
 $("item-title").textContent=`Review item ${current+1} of ${data.samples.length}`;
 $("progress").textContent=`${data.decisions.filter(r=>r.review_decision).length} / ${data.samples.length} saved`;
 $("save-state").textContent=saved.review_decision?`Saved by ${saved.reviewer}`:"Not yet reviewed";
 $("metadata").replaceChildren();
 for(const [label,value] of [["Stable sample ID",row.sample_id],["Chimp identity",row.chimp_id],["Video",row.video],["Centre frame",`${row.frame} (${Number(row.timestamp_seconds).toFixed(3)} seconds)`]]){
  const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=label;dd.textContent=value;$("metadata").append(dt,dd);
 }
 $("labels").textContent=JSON.parse(row.original_labels).join(", ")||"[] — no annotated action";
 $("context").src="/"+row.context_asset;$("context-link").href="/"+row.context_asset;$("jump").value=String(current);
 $("reviewer").value=saved.reviewer||remembered("chimp-reviewer")||"";$("decision").value=saved.review_decision;
 $("notes").value=saved.notes;$("provide-labels").checked=Boolean(saved.corrected_labels);
 const corrected=saved.corrected_labels?JSON.parse(saved.corrected_labels):[];
 document.querySelectorAll("#class-options input").forEach(input=>{input.checked=corrected.includes(input.value);input.disabled=!$("provide-labels").checked;});
 $("previous").disabled=current===0;$("next").disabled=current===data.samples.length-1;
 $("excerpt").pause();$("video-section").hidden=true;$("excerpt").removeAttribute("src");$("excerpt").load();
 $("original-path").textContent=row.source_video_path;
 setMessage("");dirty=false;remember("chimp-last-sample",row.sample_id);
}
function navigate(index){if(dirty&&!confirm("Leave this item without saving your edits?")){$("jump").value=String(current);return;}current=index;render();}
$("previous").onclick=()=>navigate(Math.max(0,current-1));$("next").onclick=()=>navigate(Math.min(data.samples.length-1,current+1));
$("jump").onchange=()=>navigate(Number($("jump").value));
$("unreviewed").onclick=()=>{const map=decisions();for(let step=1;step<=data.samples.length;step++){const index=(current+step)%data.samples.length;if(!map.get(data.samples[index].sample_id).review_decision){navigate(index);return;}}setMessage("All items have a saved decision.");};
$("provide-labels").onchange=()=>{document.querySelectorAll("#class-options input").forEach(input=>input.disabled=!$("provide-labels").checked);};
$("review-form").addEventListener("input",()=>dirty=true);
$("longer").onclick=()=>{const row=data.samples[current];$("video-section").hidden=false;$("excerpt").src="/"+row.excerpt_asset;$("video-caption").textContent=`Original-video interval: ${Number(row.excerpt_start_seconds).toFixed(2)}–${(Number(row.excerpt_start_seconds)+Number(row.excerpt_duration_seconds)).toFixed(2)} s. Annotated centre occurs ${Number(row.excerpt_center_seconds).toFixed(2)} s into this excerpt.`;$("excerpt").load();};
$("seek-center").onclick=()=>{$("excerpt").currentTime=Number(data.samples[current].excerpt_center_seconds);};
$("close-video").onclick=()=>{$("excerpt").pause();$("video-section").hidden=true;};
$("review-form").onsubmit=async event=>{
 event.preventDefault();const row=data.samples[current], saved=decisions().get(row.sample_id);
 const corrected=$("provide-labels").checked?Array.from(document.querySelectorAll("#class-options input:checked"),input=>input.value):null;
 const payload={sample_id:row.sample_id,blind_id:row.blind_id,review_decision:$("decision").value,corrected_labels:corrected,notes:$("notes").value,reviewer:$("reviewer").value,expected_revision:Number(saved.revision)};
 try{const response=await fetch("/api/decision",{method:"POST",headers:{"Content-Type":"application/json","X-Review-Token":data.csrf_token},body:JSON.stringify(payload)});const result=await response.json();if(!response.ok)throw Error(result.error);data.decisions=data.decisions.map(r=>r.sample_id===row.sample_id?result.saved:r);remember("chimp-reviewer",payload.reviewer);render();setMessage("Saved to this computer. You may resume later.");}catch(error){setMessage(error.message,true);}
};
window.addEventListener("beforeunload",event=>{if(dirty){event.preventDefault();event.returnValue="";}});
(async()=>{try{const response=await fetch("/api/bootstrap");if(!response.ok)throw Error("Could not load local review data");data=await response.json();
 data.samples.forEach((row,index)=>{const option=document.createElement("option");option.value=String(index);option.textContent=String(index+1);$("jump").append(option);});
 data.classes.forEach(name=>{const label=document.createElement("label"),input=document.createElement("input");input.type="checkbox";input.value=name;label.append(input,document.createTextNode(name));$("class-options").append(label);});
 const resume=remembered("chimp-last-sample"), index=data.samples.findIndex(row=>row.sample_id===resume);current=index<0?0:index;render();
 }catch(error){$("item-title").textContent="Unable to load review interface";setMessage(error.message,true);}})();
