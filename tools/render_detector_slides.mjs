// Live Artifact Session renderer. Call this with the session's presentation.
const C={ink:'#19373E',body:'#273E45',accent:'#146C74',muted:'#52666C',line:'#CBD8DA',header:'#E9F1F2'};

function text(slide,name,value,x,y,w,h,size=20,bold=false,color=C.body){
  if(!value)return null;
  const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  s.text=value;s.text.insets=0;s.text.style={fontFamily:'Arial',fontSize:`${size}pt`,bold,color};
  return s;
}
function section(slide,label,body,x,y,w,h){
  text(slide,label+' label',label,x,y,w,28,15,true,C.accent);
  text(slide,label+' body',body,x,y+34,w,h-34,19);
}
function table(slide,values,x,y,w,h,rowHeights){
  const cols=values[0].length;
  const widths=cols===2?[w*.61,w*.39]:cols===3?[w*.39,w*.28,w*.33]:cols===4?[w*.40,w*.20,w*.20,w*.20]:[w*.34,...Array(cols-1).fill(w*.66/(cols-1))];
  if(rowHeights)h=rowHeights.reduce((a,b)=>a+b,0);
  const t=slide.tables.add({rows:values.length,columns:cols,left:x,top:y,width:w,height:h,columnWidths:widths,values});
  if(rowHeights)rowHeights.forEach((v,i)=>{t.rows[i].height=v;});
  t.borders.assign({style:'solid',fill:C.line,width:1});
  for(let r=0;r<values.length;r++)for(let c=0;c<cols;c++){
    const cell=t.getCell(r,c);cell.text.style={fontFamily:'Arial',fontSize:'17pt',bold:r===0,color:C.body};
    cell.fill=r===0?C.header:'#FFFFFF';
  }
  return t;
}

export async function renderBatch({presentation,input}){
  const results=[];
  for(let idx=input.start;idx<input.end;idx++){
    const d=input.slides[idx];const n=idx+2;
    if(!input.replace && presentation.slides.items.length!==n-1)throw Error(`Slide order mismatch: need ${n-1}, have ${presentation.slides.items.length}`);
    const s=input.replace?presentation.slides.getItem(n-1):presentation.slides.add({width:1280,height:720});
    if(input.replace){
      const elements=[...s.shapes.items,...s.tables.items,...s.images.items,...s.charts.items];
      for(const e of elements)presentation.delete(e.toSnapshot().aid);
    }
    s.background.fill='#FFFFFF';
    text(s,'title',d.title,60,38,1160,92,32,true,C.ink);
    text(s,'section and slide',`${d.stage}   ${String(n).padStart(2,'0')}`,60,700,1160,16,10,false,C.muted);
    s.speakerNotes.text=d.notes;
    if(d.layout==='divider'){
      text(s,'appendix topics',d.finding,65,200,1140,300,26);
      text(s,'usage',d.decision,65,560,1135,80,19,false,C.accent);
    }else if(d.layout==='image'){
      s.images.add({path:d.image,alt:d.title,fit:'contain',position:{left:55,top:135,width:1170,height:422},...(n===15?{crop:{left:0,right:0,top:.14,bottom:.10}}:{})});
      text(s,'caption',d.caption,60,565,1160,56,16,false,C.muted);
      text(s,'decision',d.decision,60,628,1160,50,18,true,C.accent);
    }else if(d.layout==='wide'){
      const intro=d.purpose||(!d.table?d.finding:'');
      if(intro)text(s,'purpose',intro,60,137,1160,65,19);
      const top=intro?205:150;
      if(d.table){
        const h=d.tableRowHeights?d.tableRowHeights.reduce((a,b)=>a+b,0):Math.min(380,Math.max(190,d.table.length*44));
        table(s,d.table,60,top,1160,h,d.tableRowHeights);
        const yy=top+h+17;
        const result=d.finding&&d.finding!==intro?d.finding:d.method;
        if(result)text(s,'finding',result,60,yy,1160,Math.min(77,584-yy),18);
      }
      if(d.caption)text(s,'caveat',d.caption,60,590,1160,43,13,false,C.muted);
      if(d.decision)text(s,'decision',d.decision,60,622,1160,62,17,true,C.accent);
    }else if(d.layout==='columns' && d.stage==='Q&A'){
      section(s,'Answer',d.purpose,60,165,540,405);
      section(s,'Explanation',d.method,660,165,555,440);
    }else if(d.layout==='columns'){
      section(s,'Purpose / answer',d.purpose,60,157,550,188);
      section(s,'Method / explanation',d.method,60,374,550,210);
      section(s,'Findings / implications',d.finding||d.caption,666,157,550,390);
      if(d.caption&&d.finding)text(s,'caveat',d.caption,666,551,550,74,15,false,C.muted);
      if(d.decision)text(s,'decision',d.decision,60,630,1160,50,18,true,C.accent);
    }else{
      section(s,'Purpose and hypothesis',d.purpose,60,150,450,195);
      section(s,'Method',d.method,60,365,450,220);
      if(d.table)table(s,d.table,550,158,670,Math.min(330,Math.max(190,d.table.length*52)),d.tableRowHeights);
      if(d.finding)text(s,'finding',d.finding,550,505,670,84,18);
      if(d.caption)text(s,'caveat',d.caption,60,591,1160,43,13,false,C.muted);
      if(d.decision)text(s,'decision',d.decision,60,630,1160,50,18,true,C.accent);
    }
    results.push({number:n,title:d.title});
  }
  return {created:results,total:presentation.slides.items.length};
}
