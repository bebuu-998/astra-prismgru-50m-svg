import assert from 'node:assert/strict';
import {readFile,stat,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {createSvgGenerator,lexicon,svgCodec} from './infer.mjs';

const local=p=>fileURLToPath(new URL(p, import.meta.url));
const json=async p=>JSON.parse(await readFile(local(p),'utf8'));
process.env.PRISM_STAGE1='1';
process.chdir(local('kaggle_kernel/'));
const m=await json('stage1/metrics.json'),v=await json('stage1/vocab.json');
const cfg=await json('kaggle_kernel/kernel-metadata.json');
assert.equal(cfg.id,'kaiferen/svg50m-workspace-astra');
assert.equal(cfg.title,'svg50m workspace astra');
for(const key of ['enable_gpu','enable_internet','is_private']) assert.equal(cfg[key],'true');
const count=m.layout.reduce((sum,[,shape])=>sum+shape.reduce((x,y)=>x*y,1),0);
assert.equal(count,50_538_240);
assert.ok(count>=45e6 && count<=55e6);
assert.equal((await stat(local('stage1/weights.fp16.bin'))).size,count*2);
assert.ok((await stat(local('stage1/vocab.json'))).size<2e6);
for(const path of ['kaggle_kernel/train_svg.py','infer.mjs','prism.c']) {
  const code=await readFile(local(path),'utf8');
  assert.doesNotMatch(code,/attention|transformer|scaled_dot_product|\bsdpa\b|\battn\b|\bq\s*@\s*k\b|from_pretrained/i);
}
const lexical=lexicon(v);
for(const [prompt,ids] of await json('stage1/prompts.json')) assert.deepEqual([...lexical(prompt)],ids);
assert.notDeepEqual(lexical('red rocket above a yellow moon'),lexical('yellow moon above a red rocket'));

const fixture=await json('stage1/fixture.json');
const replay=svgCodec(fixture.cfg);
const logits=new Float32Array(v.V);
let cursor=0;
const scripted={
  reset(){cursor=0;},
  async next(prev){
    assert.equal(prev,cursor===0?1:fixture.seq[cursor-1]);
    logits.fill(-Infinity);
    logits[fixture.seq[cursor++]]=1;
    return logits;
  }
};
const cuts=[];
for(let maxTokens=0;maxTokens<=fixture.seq.length;maxTokens++) {
  const r=await replay(scripted,[],{maxTokens});
  assert.ok(r.tokensGenerated<=maxTokens);
  cuts.push(r.svg);
}
const full=cuts.at(-1);
assert.equal(cursor,fixture.seq.length);
assert.equal(full.match(/<(?:rect|ellipse|circle|polygon|line|path|polyline) /g).length,11);
for(const part of ['<linearGradient','url(#g0)','stroke-width="1.75"','rx="5" ry="4"',
                   'opacity="0.55"','Q 210 162','C 302 162','A 11 11 0 0 1','fill-rule="evenodd"','#abcdef'])
  assert.ok(full.includes(part),part);
console.log('Training-to-JS round trip and',cuts.length,'grammar budgets passed.');

const gen=await createSvgGenerator(),meta=gen.getMeta();
const generate=(prompt,opts={})=>gen.generate(prompt,{scene:false,detail:'rich',...opts});
assert.equal(meta.paramCount,count);
assert.equal(meta.synthetic,true);
assert.equal(meta.valLoss,null);
assert.equal(meta.kaggleKernel,cfg.id);
console.log(meta);
const prompts=[
  'red rocket','shark','lighthouse',
  'a red rocket in a dark starry sky with a yellow crescent moon',
  'a red rocket launching into a dark starry night sky with orange flames and a yellow crescent moon',
  'a white lighthouse on the left, behind a small blue sailboat with a yellow flag. Orange sun on the right.',
  'a yellow moon above a red rocket','a red rocket above a yellow moon',
  'a lighthouse above a small red boat, with stars behind it. '.repeat(25),
  'a red sports car with two dark wheels and silver windows under trees',
  'a snow covered mountain peak reflected in a lake at sunset',
  'a castle over a hill with red towers and two clouds',
  'a red rocket in a dark starry sky with a yellow crescent moon'
];
const results=[];
for(const [i,prompt] of prompts.entries()) {
  const start=performance.now();
  const res=await generate(prompt,i<3?{}:{temperature:.8,seed:i===3||i===12?79:79+i});
  const wall=performance.now()-start;
  const shapes=res.svg.match(/<(?:rect|ellipse|circle|polygon|line|path|polyline) /g)?.length??0;
  console.log(i,res.tokensGenerated,'tokens',shapes,'elements',wall.toFixed(1),'ms');
  assert.ok(res.tokensGenerated>3 && res.tokensGenerated<=512 && shapes>0);
  assert.match(res.svg,/^<svg xmlns="http:\/\/www.w3.org\/2000\/svg" viewBox="0 0 \d+ \d+">.+<\/svg>$/);
  assert.doesNotMatch(res.svg,/<(?:script|style|use|image|foreignObject)|\bon\w+=|href=|url\((?!#g\d+\))/i);
  results.push({...res,prompt,wall,shapes});
}
assert.equal(results[3].svg,results.at(-1).svg);
assert.ok(results.some(r=>r.tokensGenerated===512 && r.shapes>=8));
assert.ok(results.every(r=>r.shapes>=8 || r.tokensGenerated===512));
const fullLength=results.slice(0,3).filter(r=>r.tokensGenerated===512);
assert.ok(fullLength.length>0);
const stress=[];
for(let i=0;i<8;i++){
  const start=performance.now();
  const sample=fullLength[i%fullLength.length];
  const r=await generate(sample.prompt);
  stress.push(performance.now()-start);
  assert.equal(r.svg,sample.svg);
  assert.equal(r.tokensGenerated,512);
}
console.log('Eight additional 512-token requests in ms',stress.map(n=>n.toFixed(1)));
assert.ok(stress.every(ms=>ms<1000));
const options={temperature:.7,seed:520,maxTokens:128};
const [a,b]=await Promise.all([gen.generate(prompts[2],options),gen.generate(prompts[2],options)]);
assert.equal(a.svg,b.svg);
const xml=spawnSync('python',['-c',[
  'import json,sys,xml.etree.ElementTree as ET,re',
  'for svg in json.load(sys.stdin):',
  ' root=ET.fromstring(svg)',
  ' assert root.tag=="{http://www.w3.org/2000/svg}svg"',
  ' assert set(re.findall(r"url\\(#(g\\d+)\\)",svg))==set(re.findall(r"id=\\"(g\\d+)\\"",svg))',
].join('\n')],{input:JSON.stringify([...cuts,...results.map(r=>r.svg),a.svg]),encoding:'utf8'});
assert.equal(xml.status,0,xml.stderr);
const times=results.map(r=>r.wall).sort((a,b)=>a-b);
const stats={samples:times.length,full512:results.filter(r=>r.tokensGenerated===512).length,
   medianMs:times[Math.floor(times.length/2)],maxMs:times.at(-1),meanMs:times.reduce((a,b)=>a+b)/times.length};
console.log('Warm worker, end-to-end wall time',stats);
assert.ok(results.every(r=>r.wall<1000 && r.latencyMs<1000),'Latency exceeds 1000 ms');
if(process.argv.includes('--render')){
  const render=spawnSync('python',[local('verify_render.py')],{
    input:JSON.stringify([{prompt:'Codec round trip',svg:full},...results.map(r=>({...r,prompt:r.prompt.slice(0,64)}))]),
    encoding:'utf8',windowsHide:true});
  console.log(render.stdout);
  assert.equal(render.status,0,render.stderr);
}
await writeFile(local('stage1/benchmark.json'),JSON.stringify({stats,stress,weightSHA256:m.weightSHA256,
  runs:results.map(({wall,tokensGenerated,shapes})=>({wall,tokensGenerated,shapes}))},null,2));
console.log('XML, gradient references, prompt parity, repeatability and concurrent requests passed.');
