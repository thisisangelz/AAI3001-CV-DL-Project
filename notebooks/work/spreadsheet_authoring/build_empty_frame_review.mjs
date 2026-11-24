import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const root=process.cwd();
const out=path.join(root,'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/empty_frame_annotation_review_v2');
const data=JSON.parse(await fs.readFile(path.join(out,'workbook_data.json'),'utf8'));
const wb=Workbook.create();
function add(name,matrix,title,notes,widths,tableName){
  const sh=wb.worksheets.add(name);sh.showGridLines=false;
  const end=matrix.length+6,cols=matrix[0].length;
  sh.getRangeByIndexes(0,0,end,cols).format.font={name:'Arial',size:10,color:'#233044'};
  sh.getRange('A2').values=[[title]];sh.getRange('A2').format.font={size:14,bold:true};
  for(let i=0;i<notes.length;i++)sh.getRangeByIndexes(i+2,0,1,1).values=[[notes[i]]];
  sh.getRangeByIndexes(6,0,matrix.length,cols).values=matrix;
  const headers=sh.getRangeByIndexes(6,0,1,cols);
  headers.format={fill:'#263C58',font:{color:'#FFFFFF',bold:true},wrapText:true,rowHeight:34,horizontalAlignment:'center',verticalAlignment:'center'};
  sh.getRangeByIndexes(7,0,matrix.length-1,cols).format.rowHeight=23;
  widths.forEach((w,i)=>sh.getRangeByIndexes(0,i,end,1).format.columnWidthPx=w);
  sh.tables.add(sh.getRangeByIndexes(6,0,matrix.length,cols),true,tableName);
  sh.freezePanes.freezeRows(7);sh.freezePanes.freezeColumns(2);
  return sh;
}
const review=add('Review videos',data.review,'GT-empty-frame annotation review',[
  'Test: 239 videos. No saved test predictions. Blank alarm counts mean unknown.',
  'Training flags use a historical RF-DETR sample at 0.50. Validation uses seven saved model thresholds.',
  'Alerts require visual review. All frame indices are zero based. Native empty GT is not a completeness certificate.'
],[95,450,145,340,220,140,150,130,270,270,480],'ReviewVideos');
review.getRange(`F8:H${data.review.length+6}`).setNumberFormat('#,##0');
review.getRange(`E8:E${data.review.length+6}`).conditionalFormats.add('containsText',{text:'Not scanned',format:{fill:'#FFF0CC',font:{color:'#805500'}}});
const coverage=add('Prediction coverage',data.coverage,'Prediction coverage across the merged release',[
  'Includes all 1,542 train, validation and test videos. Holdout is excluded.',
  'Current cached frame counts cover validation. Historical training counts are a separate sampled checkpoint.',
  'A video can have partial prediction coverage. Zero processed frames means no cached assessment.'
],[95,450,145,130,145,260,170,180,480],'PredictionCoverage');
coverage.getRange(`D8:E${data.coverage.length+6}`).setNumberFormat('#,##0');
coverage.getRange(`G8:H${data.coverage.length+6}`).setNumberFormat('#,##0');
const events=add('Flagged frames',data.events,'Exact cached detections on GT-empty frames',[
  'One row per model and source frame. There are no test events because saved test predictions are unavailable.',
  'Repeated frames across models are distinct model observations. Do not sum them as unique video frames.',
  'Sources: seven-model comparison caches and the separate draw75 RF-DETR training diagnostic.'
],[95,450,250,160,170,150,150,170,480],'FlaggedFrames');
events.getRange(`D8:D${data.events.length+6}`).setNumberFormat('0');
events.getRange(`E8:F${data.events.length+6}`).setNumberFormat('0.00');
events.getRange(`G8:G${data.events.length+6}`).setNumberFormat('0');
events.getRange(`H8:H${data.events.length+6}`).setNumberFormat('0.000');
wb.recalculate();
console.log((await wb.inspect({kind:'table',range:'Review videos!A7:H11',include:'values',tableMaxRows:5,tableMaxCols:8,maxChars:1600})).ndjson);
const preview=await wb.render({sheetName:'Review videos',range:'A1:H13',scale:1,format:'png'});
await fs.writeFile(path.join(out,'review_preview.png'),new Uint8Array(await preview.arrayBuffer()));
const file=await SpreadsheetFile.exportXlsx(wb);
await file.save(path.join(out,'empty_frame_review_train_val_test.xlsx'));
console.log('Saved Excel workbook with '+(data.review.length-1)+' review videos, including 239 test videos.');
