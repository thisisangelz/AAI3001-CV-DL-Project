// Render source-backed revisions into the existing live presentation.
const C={ink:'#19373E',body:'#273E45',accent:'#146C74',muted:'#52666C',line:'#CBD8DA',header:'#E9F1F2'};
function text(slide,name,value,x,y,w,h,size=18,bold=false,color=C.body){
  if(!value)return;
  const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  s.text=value;s.text.insets=0;s.text.style={fontFamily:'Arial',fontSize:`${size}pt`,bold,color};return s;
}
function section(slide,label,body,x,y,w,h,size=18){
  if(!body)return;
  text(slide,label+' label',label,x,y,w,24,15,true,C.accent);
  text(slide,label+' body',body,x,y+31,w,h-31,size);
}
function table(slide,d,x,y,w){
  const heights=d.tableRowHeights;
  const h=heights.reduce((a,b)=>a+b,0);
  const t=slide.tables.add({rows:d.table.length,columns:d.table[0].length,left:x,top:y,width:w,height:h,columnWidths:d.tableWidths,values:d.table});
  heights.forEach((v,i)=>t.rows[i].height=v);
  t.position={...t.position,height:h};
  t.borders.assign({style:'solid',fill:C.line,width:1});
  for(let r=0;r<d.table.length;r++)for(let c=0;c<d.table[0].length;c++){
    const cell=t.getCell(r,c);cell.text.style={fontFamily:'Arial',fontSize:`${d.tableFontSize||17}pt`,bold:r===0,color:C.body};
    cell.fill=r===0?C.header:'#FFFFFF';
  }
  return h;
}
function bottom(s,d){
  if(d.caption)text(s,'caveat',d.caption,60,590,1160,29,12.5,false,C.muted);
  if(d.decision){
    text(s,'Decision label','Decision',60,625,1160,21,15,true,C.accent);
    text(s,'decision',d.decision,60,651,1160,45,17,true,C.accent);
  }
}

export async function renderBatch({presentation,input}){
  const output=[];
  for(const idx of (input.indices||Array.from({length:input.end-input.start},(_,j)=>j+input.start))){
    const d=input.slides[idx],n=idx+2;
    const existing=presentation.slides.items.length>n-1;
    const s=existing?presentation.slides.getItem(n-1):presentation.slides.add({width:1280,height:720});
    if(existing)for(const e of [...s.shapes.items,...s.tables.items,...s.images.items,...s.charts.items])presentation.delete(e.toSnapshot().aid);
    s.background.fill='#FFFFFF';
    text(s,'title',d.title,60,34,1160,94,32,true,C.ink);
    text(s,'section and slide',`${d.stage}   ${String(n).padStart(2,'0')}`,60,704,1160,14,9.5,false,C.muted);
    s.speakerNotes.text=d.notes;
    if(d.layout==='divider'){
      text(s,'appendix topics',d.finding,65,200,1140,300,26);
      text(s,'usage',d.decision,65,560,1135,80,19,false,C.accent);
    }else if(d.layout==='selection_matrix'){
      text(s,'comparison scope',d.purpose,60,125,1160,27,17);
      text(s,'AP definition','AP50:95 (%) repeats across tracker columns. Recall50 uses confidence .5 and IoU .5.',60,160,1160,26,18,true,C.accent);
      table(s,d,60,192,1160);
      text(s,'HOTA definition','HOTA (%) for each measured detector–tracker pipeline',60,354,1160,26,18,true,C.accent);
      table(s,{...d,table:d.hotaTable,tableWidths:[500,220,220,220]},60,386,1160);
      section(s,'Findings',d.finding,60,550,1160,65,17.5);
      bottom(s,d);
    }else if(d.layout==='three_panel'){
      text(s,'comparison scope',d.purpose,60,125,1160,50,17);
      for(const [j,p] of d.panelAssets.entries()){
        const x=60+j*397,ratio=p.width/p.height;
        text(s,'panel '+j,p.label,x,188,366,28,18,true,C.accent);
        const hh=Math.min(285,366/ratio),ww=hh*ratio;
        s.images.add({path:p.path,alt:p.label,fit:'contain',position:{left:x+(366-ww)/2,top:225+(285-hh)/2,width:ww,height:hh}});
        text(s,'readout '+j,p.readout,x,520,366,30,18,true,C.accent);
      }
      section(s,'Findings',d.finding,60,557,1160,65,17.5);
      bottom(s,d);
    }else if(d.layout==='comparison_pair'){
      text(s,'comparison legend',d.purpose,60,125,1160,27,17);
      for(const [j,p] of d.panelAssets.entries()){
        const x=60+j*600,ratio=p.width/p.height;
        const hh=Math.min(318,560/ratio),ww=hh*ratio;
        text(s,'panel '+j,p.label,x,158,560,28,19,true,C.accent);
        s.images.add({path:p.path,alt:p.label,fit:'contain',position:{left:x+(560-ww)/2,top:187+(318-hh)/2,width:ww,height:hh}});
        text(s,'panel readout '+j,p.readout,x,510,560,52,17.5);
      }
      section(s,d.findingLabel||'Findings',d.finding,60,565,1160,55,17.5);
      if(d.decision){
        text(s,'Decision label','Decision',60,625,1160,21,15,true,C.accent);
        text(s,'decision',d.decision,60,651,1160,45,17,true,C.accent);
      }
    }else if(d.layout==='gt_prediction_pair'){
      text(s,'Purpose body',d.purpose,60,127,1160,27,17.5);
      text(s,'Method body',d.method,60,158,1160,27,17);
      for(const [j,p] of d.panelAssets.entries()){
        const ratio=p.width/p.height;const hh=Math.min(285,560/ratio),ww=hh*ratio;
        const left=60+j*600;
        text(s,'panel '+j,p.label,left,190,560,28,19,true,C.accent);
        s.images.add({path:p.path,alt:p.label,fit:'contain',position:{left:left+(560-ww)/2,top:220+(285-hh)/2,width:ww,height:hh}});
      }
      section(s,d.findingLabel||'Findings',d.finding,60,520,1160,65,17.5);
      bottom(s,d);
    }else if(d.layout==='paired_evidence'){
      for(const p of d.imagePanels){
        text(s,p.label,p.label,p.position.left,148,p.position.width,30,20,true,C.accent);
        s.images.add({path:d.image,alt:d.title+' '+p.label,fit:'contain',position:p.position,crop:p.crop});
      }
      section(s,d.findingLabel||'Findings',d.finding,60,530,1160,55,17.5);
      bottom(s,d);
    }else if(d.layout==='evidence'||d.layout==='image'){
      s.images.add({path:d.image,alt:d.title,fit:'contain',position:d.imageFrame||{left:55,top:148,width:790,height:425},...(d.crop?{crop:d.crop}:{})});
      section(s,d.findingLabel||'Findings',d.finding||d.caption,875,160,345,400,18);
      bottom(s,d);
    }else if(d.layout==='wide'){
      const intro=d.purpose;
      if(intro)section(s,d.stage==='Q&A'?'Answer':'Purpose',intro,60,128,1160,d.introHeight||68,18);
      const top=intro?128+(d.introHeight||68)+8:145;
      const h=d.table?table(s,d,60,top,1160):0;
      const result=d.finding||d.method;
      if(result){
        const yy=Math.max(top+h+15, d.table?425:205);
        section(s,d.findingLabel||'Findings',result,60,yy,1160,Math.max(58,586-yy),17.5);
      }
      bottom(s,d);
    }else if(d.layout==='columns'&&d.stage==='Q&A'){
      section(s,'Answer',d.purpose,60,165,540,405,19);
      section(s,'Explanation',d.method,660,165,555,440,19);
    }else if(d.layout==='columns'){
      section(s,'Purpose',d.purpose,60,150,535,180,18);
      section(s,'Method',d.method,60,350,535,226,18);
      section(s,d.findingLabel||'Findings',d.finding,650,150,570,390,18);
      bottom(s,d);
    }else{
      section(s,d.purposeLabel||'Purpose and hypothesis',d.purpose,60,145,450,180,18);
      section(s,'Method',d.method,60,348,450,226,18);
      const h=d.table?table(s,d,550,150,670):0;
      const yy=Math.max(465,150+h+15);
      section(s,d.findingLabel||'Findings',d.finding,550,yy,670,Math.max(64,582-yy),17.5);
      bottom(s,d);
    }
    output.push({slide:n,title:d.title});
  }
  return {updated:output,total:presentation.slides.items.length};
}
