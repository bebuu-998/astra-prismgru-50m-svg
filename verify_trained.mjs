// Run with node verify_trained.mjs. Uses the arena's default public API.
import assert from 'node:assert/strict';
import { readFile, writeFile, mkdir, stat } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createSvgGenerator } from './infer.mjs';

const local=p=>fileURLToPath(new URL(p,import.meta.url));
const prompts=[
  'a red rocket in space',
  'shark in open sea',
  'a yellow sun over blue ocean',
  'a castle on a hilltop',
  'a red sports car',
  'a lighthouse at sunset',
  'a green pine tree',
  'a sailboat on calm water',
  'a red rocket launching into a dark starry night sky with bright orange exhaust flames and a yellow moon',
  'a white sailboat with a blue sail floating on calm ocean water under a sunset sky with clouds',
  'a stone castle with twin towers on a green hill under a cloudy gray sky',
  'a white lighthouse with red stripes on a rocky island to the left of a tiny sailboat, beneath a yellow sun and white clouds',
  'a bright red sports car with two black wheels and shiny blue windows parked on a road with green trees behind it',
  'a gray shark with a white belly swimming to the right under blue ocean waves, with three small orange fish and bubbles',
  'a snow covered mountain behind a blue lake with dark green pine trees on the left and a yellow sun on the right',
  'a yellow crescent moon and white stars above a little brown house with a red roof, two glowing windows and a green lawn',
  'a tall brown tree with round green leaves and shiny red apples growing on a grassy hill under two white clouds',
  'a small red hot air balloon with yellow stripes and a brown basket flying above green hills in a clear blue sky'
];
assert.ok(prompts.filter(p=>p.split(' ').length>=20 && p.split(' ').length<=35).length>=6);
assert.ok(prompts.filter(p=>p.split(' ').length>=3 && p.split(' ').length<=5).length>=6);
assert.notEqual(process.env.PRISM_STAGE1,'1','Unset PRISM_STAGE1 before testing the trained model');
process.chdir(local('kaggle_kernel/'));
const output=local('verification/');
await mkdir(output,{recursive:true});
const metrics=JSON.parse(await readFile(local('artifacts/metrics.json'),'utf8'));
const loadStart=performance.now();
const gen=await createSvgGenerator(), meta=gen.getMeta();
const loadMs=performance.now()-loadStart;
assert.equal(meta.paramCount,50538240);
assert.equal(meta.synthetic,false);
assert.equal(meta.kaggleKernel,'kaiferen/svg50m-workspace-astra');
assert.ok(meta.trainMinutes>0 && meta.valLoss>0 && Number.isFinite(meta.valLoss));
assert.equal(meta.valLoss,metrics.valLoss);
assert.equal(meta.kaggleValidSvgRate,metrics.validSvgRate);
assert.equal((await stat(local('artifacts/weights.fp16.bin'))).size,meta.paramCount*2);
console.log(meta,'load ms',loadMs.toFixed(1));
const results=[];
for(const [i,prompt] of prompts.entries()){
  const start=performance.now();
  const res=await gen.generate(prompt);
  const wallMs=performance.now()-start;
  const elements=res.svg.match(/<(?:rect|ellipse|circle|polygon|line|path|polyline) [^>]*\/>/g)??[];
  const distinctShapes=new Set(elements.map(e=>e.split(' fill=')[0])).size;
  const palette=[...new Set(res.svg.match(/#[0-9a-f]{6}/ig)??[])];
  const file=String(i+1).padStart(2,'0')+'.svg';
  await writeFile(output+file,res.svg);
  results.push({file,prompt,words:prompt.split(' ').length,wallMs,shapes:elements.length,distinctShapes,palette,...res});
  console.log(file,res.tokensGenerated,'tokens',elements.length,'shapes',distinctShapes,'geometries',
              palette.length,'paints',wallMs.toFixed(1),'ms');
}
const times=results.map(r=>r.wallMs).sort((a,b)=>a-b);
const mid=times.length/2;
const summary={weightSHA256:metrics.weightSHA256,loadMs,prompts:results.length,
  meanMs:times.reduce((a,b)=>a+b,0)/times.length,medianMs:(times[mid-1]+times[mid])/2,
  maxMs:times.at(-1),under1000:times.filter(t=>t<1000).length,
  distinctOutputs:new Set(results.map(r=>r.svg)).size,
  atLeastEightShapes:results.filter(r=>r.shapes>=8).length,
  multicolor:results.filter(r=>r.palette.length>1).length,
  hitLimit:results.filter(r=>r.tokensGenerated===512).length};
console.log(summary);
await writeFile(output+'benchmark.json',JSON.stringify({summary,runs:results.map(({svg,...row})=>row)},null,2));
const render=spawnSync('python',[local('render_trained.py')],{
  input:JSON.stringify(results),encoding:'utf8',windowsHide:true});
console.log(render.stdout);
assert.equal(render.status,0,render.stderr);
for(const r of results){
  assert.ok(r.tokensGenerated>3 && r.tokensGenerated<=512);
  assert.ok(r.latencyMs<1000 && r.wallMs<1000);
  assert.ok(r.shapes>0);
  assert.doesNotMatch(r.svg,/<(?:script|style|use|image|foreignObject)|\bon\w+=|href=|url\((?!#g\d+\))/i);
}
const [a,b]=await Promise.all([gen.generate(prompts[0]),gen.generate(prompts[0])]);
assert.equal(a.svg,b.svg);
assert.equal(a.svg,results[0].svg);
console.log('Default checkpoint, XML, Chromium, latency and queued repeatability checks passed.');
