import { spawn, execFile } from 'node:child_process';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { createHash } from 'node:crypto';

const local = path => fileURLToPath(new URL(path, import.meta.url));
const loadJson = async path => JSON.parse(await readFile(local(path), 'utf8'));
const COUNT = 15_337_536;

// Use explicit SIMD for dot products. Compile once per source revision.
async function build() {
  const source = local('prism.c');
  const flags = ['-O3', '-std=c11', '-mavx2', '-mf16c', '-mfma', '-fno-tree-vectorize'];
  if (process.platform === 'win32') flags.push('-static');
  const hash = createHash('sha256').update(await readFile(source)).update(flags.join(' ')).digest('hex');
  const exe = local('prism-' + hash.slice(0, 12) + (process.platform === 'win32' ? '.exe' : ''));
  if (!(await stat(exe).catch(() => null))?.size) {
    await promisify(execFile)('gcc', [...flags, source, '-o', exe, '-lm'], { windowsHide: true });
  }
  return exe;
}

// Frame replies by byte count. In particular, Windows pipes may split a
// single vector of logits across several reads.
async function startWorker(exe, weights, vocab) {
  const proc = spawn(exe, [weights], { stdio: ['pipe', 'pipe', 'inherit'], windowsHide: true });
  let pending, error;
  function fail(err) {
    error ??= err;
    pending?.reject(error);
    pending = null;
  }
  proc.on('error', fail);
  proc.once('exit', (code, signal) => fail(new Error('Prism worker exited with ' + (signal ?? code))));
  proc.stdin.on('error', fail);
  proc.stdout.on('error', fail);
  proc.stdout.on('data', data => {
    if (!pending || pending.offset + data.length > pending.buffer.length) {
      fail(new Error('Unexpected worker response'));
      proc.kill();
      return;
    }
    const p = pending;
    p.buffer.set(data, p.offset);
    p.offset += data.length;
    if (p.offset === p.buffer.length) {
      pending = null;
      p.resolve();
    }
  });
  function receive(buffer) {
    return new Promise((resolve, reject) => {
      if (error) return reject(error);
      pending = { buffer, offset: 0, resolve, reject };
    });
  }
  function active(on) {
    for (const handle of [proc, proc.stdin, proc.stdout]) {
      if (on) handle.ref();
      else handle.unref();
    }
  }
  const header = Buffer.alloc(4);
  await receive(header);
  if (header.readInt32LE() !== COUNT) {
    proc.kill();
    throw new Error('Incompatible parameter layout');
  }
  active(false);
  const bytes = new Uint8Array(4 * vocab.V);
  const logits = new Float32Array(bytes.buffer);
  return {
    active,
    reset(ids) {
      if (error) throw error;
      proc.stdin.write(Buffer.from(Int32Array.of(-1, ...ids).buffer));
    },
    async next(id) {
      if (error) throw error;
      const ready = receive(bytes);
      proc.stdin.write(Buffer.from(Int32Array.of(id).buffer));
      await ready;
      return logits;
    }
  };
}

function lexicon(v) {
  const stop = new Set(v.stop);
  const index = new Map(v.text.map((w, i) => [w, i]));
  const known = new Set([...v.sceneWords, ...v.colors]);
  return prompt => {
    const raw = String(prompt).toLowerCase().match(/[a-z0-9]+/g) ?? [];
    const words = raw.filter(w => !stop.has(w)).map(w => {
      if (known.has(w)) return w;
      const stems = [w.replace(/ies$/, 'y'), w.replace(/es$/, ''), w.replace(/s$/, ''), w + 's'];
      return stems.find(s => known.has(s)) ?? w;
    });
    const familiar = words.filter(w => known.has(w));
    const content = familiar.length ? familiar : words;
    const ids = new Int32Array(v.N);
    ids[0] = 1;
    content.slice(0, v.N - 1).forEach((w, i) => { ids[i+1] = index.get(w) ?? 3; });
    return { ids, colors: words.filter(w => v.colors.includes(w)) };
  };
}

function sampler(seed, temperature) {
  let state = seed >>> 0;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  return (logits, allowed) => {
    let max = -Infinity, best;
    for (const id of allowed) {
      if (logits[id] > max) { max = logits[id]; best = id; }
    }
    if (best === undefined) throw new Error('No finite SVG continuation');
    if (!temperature || allowed.length === 1) return best;
    let total = 0;
    for (const id of allowed) {
      const d = logits[id] - max;
      if (d >= -8 && d >= -9 * temperature) total += Math.exp(d / temperature);
    }
    let r = random() * total;
    for (const id of allowed) {
      const d = logits[id] - max;
      if (d >= -8 && d >= -9 * temperature && (r -= Math.exp(d / temperature)) <= 0) return id;
    }
    return best;
  };
}

// The vocabulary names individual XML productions. The grammar constrains
// syntax only. The network chooses the elements, geometry, paint and length.
function svgCodec(v) {
  const t = v.tokens;
  const byToken = new Map(t.map((s, i) => [s, i]));
  const id = s => byToken.get(s);
  const select = test => t.flatMap((s, i) => test(s) ? [i] : []);
  const numeric = select(s => /^-?\d+$/.test(s));
  const positive = numeric.filter(i => +t[i] > 0);
  const nonnegative = numeric.filter(i => +t[i] >= 0);
  const flags = [id('0'), id('1')];
  const elements = Object.keys(v.fields).map(k => id('<' + k));
  const attributes = select(s => /^(?:(?:fill|stroke)=(?:[a-z]+|#[0-9a-f]{6})|(?:rx|ry|opacity|stroke-width)=\d*\.?\d+)$/.test(s));
  const arity = { M:2, L:2, H:1, V:1, C:6, S:4, Q:4, T:2, A:7, Z:0 };
  const commands = select(s => s.length === 1 && Object.hasOwn(arity, s.toUpperCase()));
  const close = id('/>'), end = id('</svg>');

  return async function decode(worker, input, options) {
    const begin = performance.now();
    const temp = Number.isFinite(options.temperature) ? Math.max(0, options.temperature) : 0;
    const limit = Number.isFinite(options.maxTokens) ? Math.max(0, Math.floor(options.maxTokens)) : 256;
    const sample = sampler(options.seed ?? 801, temp);
    let prev = id('BOS'), count = 0;
    let root = '<svg xmlns="http://www.w3.org/2000/svg"';
    const shapes = [], requested = new Set(input.colors);
    const paint = [...requested].map(c => [id('fill=' + c), id('stroke=' + c)]);
    worker.reset(input.ids);
    const step = async allowed => {
      const logits = await worker.next(prev);
      // Soft preference for the user's color words. Geometry and paint
      // still come from the predicted distribution at every position.
      if (requested.size) for (const [fill, stroke] of paint) {
        if (requested.has(t[fill].slice(5))) {
          logits[fill] += 2.0;
          logits[stroke] += 0.5;
        }
      }
      if (prev === close && shapes.length > 1) {
        const copies = shapes.filter(s => s === shapes.at(-1)).length;
        logits[end] += Math.max(0, shapes.length - 9) * 1.5 + (copies - 1) * 6;
      }
      prev = sample(logits, allowed);
      count++;
      return t[prev];
    };
    if (limit >= 3) {
      await step([id('<svg')]);
      const width = await step(positive), height = await step(positive);
      root += ' viewBox="0 0 ' + width + ' ' + height + '"';
    }
    while (count < limit && limit >= 3) {
      const open = await step(shapes.length ? [...elements, end] : elements);
      if (prev === end) break;
      const name = open.slice(1);
      const keys = v.fields[name].split(' ');
      const attrs = new Map();
      const coords = [];
      const path = name === 'path', points = keys[0] === 'points';
      let command = '', remaining = 0, drawn = false;
      const complete = () => {
        if (points) return coords.length >= (name === 'polygon' ? 6 : 4) && coords.length % 2 === 0;
        if (path) return drawn && !remaining;
        return coords.length === keys.length;
      };
      while (count < limit) {
        let candidates = [];
        if (attrs.size === 0) {
          if (path) {
            if (!command) candidates = [id('M'), id('m')];
            else if (remaining) {
              const n = arity[command] - remaining;
              candidates = command === 'A' ? (n < 2 ? nonnegative : n === 3 || n === 4 ? flags : numeric) : numeric;
            } else {
              candidates = command === 'Z' ? commands : [...numeric, ...commands];
            }
          } else if (points) candidates = numeric;
          else if (coords.length < keys.length) {
            candidates = ['width','height','rx','ry','r'].includes(keys[coords.length]) ? positive : numeric;
          }
        }
        if (complete()) {
          const valid = attributes.filter(i => {
            const key = t[i].split('=')[0];
            return !attrs.has(key) && (name === 'rect' || (key !== 'rx' && key !== 'ry'));
          });
          candidates = [...candidates, ...valid, close];
        }
        const token = await step(candidates);
        if (prev === close) break;
        if (token.includes('=')) {
          const [key, value] = token.split('=');
          attrs.set(key, value);
          requested.delete(value);
        } else {
          coords.push(token);
          if (path) {
            if (/^[a-z]$/i.test(token)) {
              command = token.toUpperCase();
              remaining = arity[command];
            } else {
              if (!remaining) remaining = arity[command];
              if (!--remaining) {
                if (command !== 'M') drawn = true;
                else command = 'L';
              }
            }
          }
        }
      }
      // A budget cutoff can leave an incomplete coordinate group. Only
      // serialize geometry for which every required value was predicted.
      if (!complete()) break;
      const geometry = keys.map((key, i) => [key, keys.length === 1 ? coords.join(' ') : coords[i]]);
      const encoded = [...geometry, ...attrs].map(([k, val]) => ' ' + k + '="' + val + '"').join('');
      shapes.push(open + encoded + '/>');
    }
    return { svg: root + '>' + shapes.join('') + '</svg>', tokensGenerated: count,
             latencyMs: Math.round((performance.now() - begin) * 100) / 100 };
  };
}

let singleton;
async function initialize() {
  const weights = local('artifacts/weights.fp16.bin');
  const [v, m, info, exe] = await Promise.all([loadJson('artifacts/vocab.json'),
    loadJson('artifacts/metrics.json'), stat(weights), build()]);
  const params = m.layout.reduce((n, [, shape]) => n + shape.reduce((a,b) => a*b, 1), 0);
  if (params !== COUNT || m.paramCount !== params || info.size !== 2 * params ||
      v.tokens.length !== v.V || v.V !== 1536 || v.N !== 20) throw new Error('Invalid PrismGRU export');
  // Keep the raw Kaggle score available alongside the deployed decoder's
  // full-split score. Never reuse a local score after replacing the weights.
  const evaluation = await loadJson('artifacts/local-validation.json').catch(err => {
    if (err.code !== 'ENOENT') throw err;
    return null;
  });
  const evaluated = evaluation?.rows === m.validationRows &&
    evaluation.weightSHA256 === createHash('sha256').update(await readFile(weights)).digest('hex');
  const worker = await startWorker(exe, weights, v);
  const tokenize = lexicon(v), decode = svgCodec(v);
  const meta = {
    name: 'PrismGRU',
    architecture: 'Position-decayed word pool, dual 640-wide GRUs with prompt-initialized states, persistent text stream, interlayer FiLM and residual SiLU readout',
    tokenizer: v.text.length + ' word IDs, ' + v.V + ' SVG tokens for primitives, scalar coordinates, path commands and attributes',
    paramCount: params, valLoss: m.valLoss,
    validSvgRate: evaluated ? evaluation.validSvgRate : m.validSvgRate,
    kaggleValidSvgRate: m.validSvgRate,
    validationDecoder: evaluated ? 'Constrained local CPU' : 'Greedy Kaggle GPU',
    trainMinutes: m.trainMinutes, kaggleKernel: m.kaggleKernel
  };
  let queue = Promise.resolve();
  return {
    getMeta() { return { ...meta }; },
    async generate(prompt, options = {}) {
      const run = queue.then(async () => {
        worker.active(true);
        try { return await decode(worker, tokenize(prompt), options); }
        finally { worker.active(false); }
      });
      queue = run.catch(() => {});
      return run;
    }
  };
}

export async function createSvgGenerator() {
  return singleton ??= initialize().catch(err => { singleton = undefined; throw err; });
}

