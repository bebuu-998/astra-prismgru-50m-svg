import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const original = process.cwd();
// Switch to a child directory so this test never has to visit the parent.
process.chdir(here('kaggle_kernel/'));
try {
  const { createSvgGenerator } = await import('./infer.mjs');
  const gen = await createSvgGenerator();
  const meta = gen.getMeta();
  console.log(meta);
  const manifest = JSON.parse(await readFile(here('artifacts/metrics.json'), 'utf8'));
  const count = manifest.layout.reduce((s, [,shape]) => s + shape.reduce((x,y) => x*y), 0);
  assert.equal(count, meta.paramCount);
  assert.ok(count >= 13_500_000 && count <= 16_500_000);
  assert.equal((await stat(here('artifacts/weights.fp16.bin'))).size, 2*count);
  assert.ok((await stat(here('artifacts/vocab.json'))).size < 2_000_000);
  assert.equal(manifest.validationStart, 735000);
  assert.equal(manifest.validationRows, 5161);
  assert.equal(meta.kaggleKernel, 'kaiferen/svg15m-workspace-astra');
  assert.ok(Number.isFinite(meta.valLoss) && meta.valLoss > 0);
  assert.equal(meta.kaggleValidSvgRate, manifest.validSvgRate);
  assert.ok(meta.validSvgRate >= .95 && meta.validSvgRate <= 1);
  assert.equal(meta.validationDecoder, 'Constrained local CPU');
  for (const file of ['kaggle_kernel/train_svg.py','infer.mjs','prism.c']) {
    const code = await readFile(here(file), 'utf8');
    assert.doesNotMatch(code, /attention|transformer|scaled_dot_product|\bsdpa\b|\battn\b|\bq\s*@\s*k\b/i);
  }
  const training = await readFile(here('kaggle_kernel/train_svg.py'), 'utf8');
  const layers = new Set([...training.matchAll(/nn\.(\w+)\(/g)].map(m => m[1]));
  assert.deepEqual(layers, new Set(['Embedding', 'Linear', 'LayerNorm', 'GRU']));
  console.log('Trainable module types', [...layers]);
  const prompts = [
    'a red rocket in space', 'a castle on a hilltop', 'shark in open sea',
    'a yellow sun over blue ocean', 'a green forest at sunset', 'black panther',
    'a red sports car', 'a lighthouse by the sea', 'a snowy mountain peak',
    'a sailboat on calm water'
  ];
  const results = [];
  for (const prompt of prompts) {
    const start = performance.now();
    const {svg, tokensGenerated, latencyMs} = await gen.generate(prompt);
    const wall = performance.now()-start;
    assert.ok(wall < 3000 && latencyMs < 3000, prompt + ' exceeded 3000 ms');
    assert.match(svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" viewBox="0 0 \d+ \d+">.+<\/svg>$/);
    assert.match(svg, /<(?:rect|ellipse|circle|polygon|line|path|polyline) /);
    assert.doesNotMatch(svg, /<(?:script|image|use|foreignObject|style)|\bon\w+=|href=|url\(/i);
    assert.ok(Number.isInteger(tokensGenerated) && tokensGenerated > 3);
    const palette = [...new Set([...svg.matchAll(/ (?:fill|stroke)="([^"]+)"/g)].map(m=>m[1]).filter(c=>c!=='none'))];
    for (const word of prompt.split(' ')) {
      if (['red','yellow','blue','green','black'].includes(word)) {
        assert.ok(palette.includes(word), 'Missing requested paint ' + word + ' in ' + prompt);
      }
    }
    results.push({ prompt, svg, tokensGenerated, latencyMs, wall, palette });
    console.log(prompt, tokensGenerated + ' tokens', wall.toFixed(1)+'ms', palette.join(', '));
    if (process.argv.includes('--verbose')) console.log(svg);
  }
  assert.equal(new Set(results.map(r=>r.svg)).size, prompts.length);
  const small = await Promise.all([1,3,7,13,25,42].map(maxTokens =>
    gen.generate(prompts[0], { maxTokens, seed: 29, temperature: .7 }).then(r => {
      assert.ok(r.tokensGenerated <= maxTokens);
      return r.svg;
    })));
  const options = {temperature: .65, seed: 444, maxTokens: 130};
  const [a,b] = await Promise.all([gen.generate(prompts[2], options), gen.generate(prompts[2], options)]);
  assert.equal(a.svg,b.svg);
  const xml = spawnSync('python', ['-c', [
    'import json,sys,xml.etree.ElementTree as ET',
    'for s in json.load(sys.stdin):',
    ' root=ET.fromstring(s)',
    ' assert root.tag=="{http://www.w3.org/2000/svg}svg"'
  ].join('\n')], { input: JSON.stringify([...results.map(r=>r.svg), ...small, a.svg,b.svg]), encoding:'utf8' });
  assert.equal(xml.status,0,xml.stderr);
  const times = results.map(r=>r.wall).sort((a,b)=>a-b);
  console.log('Valid XML, distinct SVGs, capped decoding and seeded concurrent requests passed.');
  console.log('Wall time in ms', { mean: times.reduce((x,y)=>x+y)/times.length,
    median: (times[4]+times[5])/2, min: times[0], max: times.at(-1) });
  if (process.argv.includes('--render')) {
    const check = spawnSync('python', [here('verify_render.py')], {
      input: JSON.stringify(results), encoding:'utf8', windowsHide:true
    });
    console.log(check.stdout);
    assert.equal(check.status,0,check.stderr);
  }
} finally {
  process.chdir(original);
}
