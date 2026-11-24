import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const out=path.join(process.cwd(),'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/empty_frame_annotation_review_v2');
const data=JSON.parse(await fs.readFile(path.join(out,'mobilenet_simple_data.json'),'utf8'));
// Preserve the existing five MobileNet-only GT-empty-frame candidates.
// Never import RF-DETR or other models' alarms into this workbook.
if(data.length!==5 || data.reduce((s,r)=>s+Number(r[2]),0)!==159)throw new Error('Unexpected MobileNet inputs');
const wb=Workbook.create();
for(const [name,rows,note] of [
 ['Validation',data.map(r=>[r[0],'val',Number(r[2]),r[3],'']),
  'MobileNet confidence 0.90. Detections on native GT-empty frames. Source-frame ranges include both endpoints.'],
 ['Train',[], 'Not scanned: no saved predictions from this MobileNet checkpoint. Blank counts mean unknown.'],
 ['Test',[], 'Not scanned: no saved predictions from this MobileNet checkpoint. Blank counts mean unknown.']
]){
 const sh=wb.worksheets.add(name);sh.showGridLines=true;
 sh.getRange('A1').values=[['Faster R-CNN MobileNet: '+name]];
 sh.getRange('A2').values=[[note]];
 sh.getRange('A3').values=[['Zero-based source frames. Use Notes to record your review. Flags are not confirmed annotation errors.']];
 sh.getRange('A5:E5').values=[['Video','Split','FP frames','Frame numbers','Notes']];
 const last=Math.max(10,rows.length+5);
 if(rows.length)sh.getRangeByIndexes(5,0,rows.length,5).values=rows;
 sh.getRange(`A1:E${last}`).format.font={name:'Arial',size:11};
 sh.getRange('A1').format.font={bold:true};sh.getRange('A5:E5').format.font={bold:true};
 [250,90,100,490,400].forEach((width,i)=>sh.getRangeByIndexes(0,i,last,1).format.columnWidthPx=width);
 sh.getRange(`A6:E${last}`).format.verticalAlignment='top';
 sh.getRange(`D6:E${last}`).format.wrapText=true;
 sh.getRange(`A6:E${last}`).format.rowHeight=48;
 if(rows.length)sh.getRange('A6:E6').format.rowHeight=100;
 sh.getRange(`C6:C${last}`).setNumberFormat('0');
 sh.freezePanes.freezeRows(5);
}
wb.recalculate();
console.log((await wb.inspect({kind:'table',range:'Validation!A5:E10',include:'values',tableMaxRows:6,tableMaxCols:5,maxChars:1600})).ndjson);
const preview=await wb.render({sheetName:'Validation',range:'A1:E10',scale:1,format:'png'});
await fs.writeFile(path.join(out,'mobilenet_split_preview.png'),new Uint8Array(await preview.arrayBuffer()));
const xlsx=await SpreadsheetFile.exportXlsx(wb);
await xlsx.save(path.join(out,'mobilenet_empty_frame_fp_train_val_test.xlsx'));
console.log('Saved plain MobileNet-only workbook: Validation, Train, Test; blank Notes columns.');
