import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const root=process.cwd();
const skill='C:/Users/tzhik/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const {importRuntimeModule}=await import(pathToFileURL(path.join(skill,'container_tools/runtime_helpers.mjs')).href);
const {Presentation,PresentationFile}=await importRuntimeModule('@oai/artifact-tool');
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const build=path.join(root,'artifacts_build/detector_overview');
await fs.mkdir(build,{recursive:true});
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const slide=deck.slides.add();slide.background.fill='#FFFFFF';
function text(name,value,x,y,w,h,size,bold=false,color='#000000',italic=false){
 const s=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 s.text=value;s.text.style={fontFamily:'Arial',fontSize:`${size}pt`,bold,color,italic,alignment:'left',verticalAlignment:'middle'};
 s.text.insets=0;return s;
}
text('title','Detector work: the path we took',48,25,1184,62,32,true);
const rows=[
 {heading:'1  Baseline and initial model selection',y:123,items:['E04: detector baseline','Detector + tracker\ncomparison','RF-DETR Small selected']},
 {heading:'2  Broader training and model reassessment',y:295,items:['ChimpACT + PanAf','RF-DETR\nrefinements','Seven-detector\nreassessment','Faster R-CNN\nMobileNetV3-Large FPN']},
 {heading:'3  MobileNet diagnosis and improvement experiments',y:467,items:['Generalisation +\npipeline diagnostics','Soft-NMS +\nloss experiments','Reduced-budget\nframe selection','Obstruction, lighting\n+ overlap augmentation']},
];
for(const [i,row] of rows.entries()){
 text(`stage ${i+1}`,row.heading,60,row.y-9,1160,34,18,true);
 const n=row.items.length,gap=n===3?64:56,w=(1184-gap*(n-1))/n,by=row.y+34;
 for(const [j,label] of row.items.entries()){
  const x=48+j*(w+gap);
  const box=slide.shapes.add({name:`stage ${i+1} step ${j+1}`,geometry:'roundRect',position:{left:x,top:by,width:w,height:82},fill:'#E5EDD9',line:{fill:'#666666',width:1},borderRadius:12});
  box.text=label;box.text.style={fontFamily:'Arial',fontSize:`${i===1&&j===3?16:17}pt`,bold:true,color:'#000000',alignment:'center',verticalAlignment:'middle'};box.text.insets={left:8,right:8,top:6,bottom:6};
  if(j<n-1)slide.shapes.add({name:`stage ${i+1} arrow ${j+1}`,geometry:'rightArrow',position:{left:x+w+5,top:by+31,width:gap-10,height:20},fill:'#5D5D5D',line:{fill:'none',width:0}});
 }
}
text('footer','The questions, evidence and decisions behind each stage follow.',60,649,1160,30,15,false,'#737373',true);
slide.speakerNotes.text=`Roadmap slide matching the user's classifier overview reference: three numbered rows, pale green rounded boxes and grey arrows. Native editable shapes and text. This is an overview of the detector presentation, not a claim that every intervention improved performance or that each experiment directly caused the next. The rows group related work and simplify the detailed chronology.\n\nStage 1: E04 is the first supervised detector baseline requested by the user. It is exploratory, with no hypothesis assigned. Initial detector/tracker comparison led to RF-DETR Small. Grounding DINO is outside this selected detector-training baseline story.\nStage 2: expanded training on ChimpACT and PanAf; RF-DETR resolution, targeted context crops and training-efficiency screens; seven-detector reassessment led to Faster R-CNN with MobileNetV3-Large FPN. The RF-DETR context-crop model has a distinct recipe, not an initialization inherited by MobileNet experiments.\nStage 3: external ChimpBehave evaluation, train/validation gap and pipeline tracing; Soft-NMS and the quality-target/ranking loss experiments; reduced-budget random/informed frame selection; obstruction, lighting, and overlap-plus-appearance augmentation. Some investigations informed later work rather than the immediately following box. Detailed effect sizes and limitations remain on the corresponding evidence slides.\n\nSource: user-edited detector_journey_with_image_evidence.pptx and its latest edited derivative detector_journey_losses_and_confidence_evidence.pptx. Titles checked against docs/detector_presentation/loss_edit_baseline_snapshot.json (62-slide user baseline). User-supplied classifier screenshot used as a layout/style reference only.`;
await fs.writeFile(path.join(build,'overview.png'),new Uint8Array(await (await deck.export({slide,format:'png',scale:1})).arrayBuffer()));
const draft=path.join(build,'candidate.pptx');await (await PresentationFile.exportPptx(deck)).save(draft);
const finalPath=path.join(root,'docs/detector_presentation/detector_journey_overview.pptx');
const result=await finalizePresentation({workspaceDir:root,candidatePath:draft,finalPath,pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:1,layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
console.log(JSON.stringify(result));
