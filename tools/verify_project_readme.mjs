import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
// Optional documentation QA dependency, separate from the Python application.
const modules=process.env.RUNTIME_NODE_MODULES||process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES;
const require=createRequire(modules?path.join(modules,'__canopy_qa__.cjs'):import.meta.url);
const {chromium}=require('playwright');
const out=path.join(process.cwd(),'artifacts_build/readme_qa');
await fs.mkdir(out,{recursive:true});
const executablePath=process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH||
 (process.platform==='win32'?path.join(process.env['ProgramFiles(x86)']||'C:/Program Files (x86)','Microsoft/Edge/Application/msedge.exe'):undefined);
const browser=await chromium.launch({executablePath,headless:true});
try{
 const page=await browser.newPage({viewport:{width:1440,height:1100},deviceScaleFactor:1});
 await page.goto(pathToFileURL(path.join(out,'readme_preview.html')).href);
 await page.screenshot({path:path.join(out,'overview.png')});
 for(const id of ['2-system-and-model-choices','49-can-domain-specific-augmentation-help-difficult-zoo-scenes','58-smoothing-steadier-labels-lower-test-accuracy']){
   await page.locator(`[id="${id}"]`).evaluate(el=>el.scrollIntoView({block:'start'}));
   await page.screenshot({path:path.join(out,`${id}.png`)});
 }
 await page.locator('img[src$="pipeline.svg"]').screenshot({path:path.join(out,'pipeline.png')});
 await page.locator('img[src$="augmentation_real_cases.png"]').screenshot({path:path.join(out,'annotated_examples.png')});
 const report=await page.evaluate(()=>({
   headingCount:document.querySelectorAll('h2').length,
   tableCount:document.querySelectorAll('table').length,
   failedImages:[...document.images].filter(x=>!x.complete||!x.naturalWidth).map(x=>x.getAttribute('src')),
   brokenAnchors:[...document.querySelectorAll('a[href^="#"]')].filter(a=>!document.getElementById(a.getAttribute('href').slice(1))).map(x=>x.getAttribute('href')),
   horizontalOverflow:document.documentElement.scrollWidth>innerWidth,
 }));
 await page.setViewportSize({width:800,height:1000});
 report.narrowHorizontalOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
 if(report.failedImages.length||report.brokenAnchors.length||report.horizontalOverflow||report.narrowHorizontalOverflow)throw new Error(JSON.stringify(report));
 const reportPath=path.join(process.cwd(),'docs/readme_support/verification.json');
 const existing=JSON.parse(await fs.readFile(reportPath,'utf8'));
 existing.visual_preview=report;
 await fs.writeFile(reportPath,JSON.stringify(existing,null,2));
 console.log(JSON.stringify(report));
}finally{await browser.close();}
