import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const skill='C:/Users/tzhik/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const {importRuntimeModule}=await import(pathToFileURL(path.join(skill,'container_tools/runtime_helpers.mjs')).href);
const playwright=await importRuntimeModule('playwright');
const {chromium}=playwright.default??playwright;
const filename=process.argv[2]??'detector_presentation_speaker_script.html';
const out=path.join(process.cwd(),'artifacts_build',filename.includes('brief')?'brief_script_qa':'speaker_script_qa');await fs.mkdir(out,{recursive:true});
const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1440,height:1040},deviceScaleFactor:1});
 await page.goto(pathToFileURL(path.join(process.cwd(),'docs/detector_presentation',filename)).href);
 await page.screenshot({path:path.join(out,'intro.png')});
 await page.locator('#slide-24').scrollIntoViewIfNeeded();await page.screenshot({path:path.join(out,'ranking.png')});
 await page.locator('#slide-36').scrollIntoViewIfNeeded();await page.screenshot({path:path.join(out,'real_cases.png')});
 const report=await page.evaluate(()=>({sections:document.querySelectorAll('section').length,brokenLinks:[...document.querySelectorAll('a[href^="#"]')].filter(a=>!document.getElementById(a.getAttribute('href').slice(1))).map(a=>a.getAttribute('href')),horizontalOverflow:document.documentElement.scrollWidth>window.innerWidth}));
 await page.locator('#search').fill('ranking');
 report.searchVisible=await page.locator('section:visible').count();
 if(report.sections!==44||report.brokenLinks.length||report.horizontalOverflow||report.searchVisible<1)throw new Error(JSON.stringify(report));
 await fs.writeFile(path.join(out,'verification.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));
}finally{await browser.close()}
