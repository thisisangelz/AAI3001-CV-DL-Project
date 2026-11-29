import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const skill='C:/Users/tzhik/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES??='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const {importRuntimeModule}=await import(pathToFileURL(path.join(skill,'container_tools/runtime_helpers.mjs')).href);
const mod=await importRuntimeModule('playwright');
const {chromium}=mod.default??mod;
const out=path.join(process.cwd(),'artifacts_build/detector_metrics_review_qa');
await fs.mkdir(out,{recursive:true});
const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
try {
 const page=await browser.newPage({viewport:{width:1500,height:1080},deviceScaleFactor:1});
 await page.goto(pathToFileURL(path.join(process.cwd(),'docs/detector_metrics_review/detector_experiment_metrics_review.html')).href);
 await page.screenshot({path:path.join(out,'overview.png')});
 for(const id of ['e14','e24','e25']){
   await page.locator(`#${id}`).scrollIntoViewIfNeeded();
   await page.screenshot({path:path.join(out,`${id}.png`)});
 }
 const report=await page.evaluate(()=>({
   experimentHeadings:[...document.querySelectorAll('h2')].filter(n=>/^E\d\d /.test(n.textContent)).length,
   tables:document.querySelectorAll('table').length,
   brokenAnchors:[...document.querySelectorAll('a[href^="#"]')].filter(a=>!document.getElementById(a.getAttribute('href').slice(1))).map(a=>a.href),
   failedImages:[...document.images].filter(im=>!im.complete||!im.naturalWidth).map(im=>im.src),
   horizontalOverflow:document.documentElement.scrollWidth>innerWidth,
   bodyWidth:document.documentElement.scrollWidth,
   tableOverflows:[...document.querySelectorAll('.table-scroll')].filter(n=>n.scrollWidth>n.clientWidth+1).length,
 }));
 await page.setViewportSize({width:800,height:1000});
 await page.goto(pathToFileURL(path.join(process.cwd(),'docs/detector_metrics_review/detector_experiment_metrics_review.html')).href);
 report.narrowHorizontalOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
 if(report.experimentHeadings!==22||report.brokenAnchors.length||report.failedImages.length||report.horizontalOverflow||report.narrowHorizontalOverflow)throw new Error(JSON.stringify(report));
 await fs.writeFile(path.join(out,'verification.json'),JSON.stringify(report,null,2));
 console.log(JSON.stringify(report));
} finally {await browser.close();}
