import { spawn, execFile } from 'node:child_process';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { createHash } from 'node:crypto';

const local = path => fileURLToPath(new URL(path, import.meta.url));
const loadJson = async path => JSON.parse(await readFile(local(path), 'utf8'));
const COUNT = 50_538_240;

// Use explicit SIMD for dot products. Compile once per source revision.
async function build() {
  const source = local('prism.c');
  const flags = ['-O3', '-std=c11', '-mavx2', '-mf16c', '-mfma', '-fopenmp', '-fno-tree-vectorize', '-mprefer-vector-width=128'];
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

export function lexicon(v) {
  const roles = Object.fromEntries(Object.entries(v.roles).map(([k,w])=>[k,new Set(w)]));
  const index = new Map(v.text.map((s,i)=>[s,i]));
  return prompt => {
    const words = String(prompt).toLowerCase().match(/[a-z0-9]+|[.,;]/g) ?? ['UNK'];
    const data = new Int32Array(v.N*2);
    let secondary = false;
    data[0]=index.get('RICH'); data[v.N]=1;
    words.slice(0,v.N-1).forEach((w,i) => {
      if (i>=2 && roles.breaks.has(w)) secondary=true;
      data[i+1] = index.get(w) ?? 1;
      data[v.N+i+1] = (secondary ? 5 : 3) | (roles.setting.has(w)?8:0) |
                    (roles.color.has(w)?16:0) | (roles.layout.has(w)?32:0);
    });
    return data;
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

// A production yields the legal next IDs. Nothing is committed to the XML
// until its geometry, paint and closing symbol have all been generated.
export function svgCodec(v) {
  const t = v.tokens;
  const ids = new Map(t.map((s,i)=>[s,i]));
  const id = s => ids.get(s);
  const select = pattern => t.flatMap((s,i)=>pattern.test(s) ? [i] : []);
  const nums = select(/^-?\d+$/), pos = nums.filter(i=>+t[i]>0), nn = nums.filter(i=>+t[i]>=0);
  const canvas = pos.filter(i=>+t[i]>=51 && +t[i]<=512);
  const flags = [id('0'),id('1')];
  const elements = Object.keys(v.fields).map(k=>id('<'+k));
  const commands = Object.keys(v.arity).map(id);
  const draw = commands.filter(i=>!['M','Z'].includes(t[i]));
  const colors = [...select(/^#[a-f0-9]{6}$/),id('rgb')];
  const gradients = select(/^g\d$/);
  const fill = [...colors,...gradients,id('none')];
  const widths = select(/^w\d+$/), opacity = select(/^o\d+$/), bytes = select(/^b\d+$/);
  const tail = [...opacity,id('/>')];
  const axes = ['0% 0% 100% 0%','0% 0% 100% 100%','0% 0% 0% 100%','100% 0% 0% 100%',
                '100% 0% 0% 0%','100% 100% 0% 0%','0% 100% 0% 0%','0% 100% 100% 0%'];
  function* color(c) {
    if(c!=='rgb') return c;
    let hex='#';
    for(let j=0;j<3;j++) hex+=(+(yield bytes).slice(1)).toString(16).padStart(2,'0');
    return hex;
  }
  function* shape(tag, n) {
    let attrs='', def='', paint;
    const add = (key,value) => { attrs+=' '+key+'="'+value+'"'; };
    if(tag==='path') {
      const a=[];
      const segments=new Set();
      let drawn=false, cmd=yield [id('M')];
      while(true) {
        a.push(cmd);
        for(let j=0;j<v.arity[cmd];j++) {
          const choices=cmd!=='A'?nums:j<2?pos:j===3||j===4?flags:nums;
          a.push(yield choices);
        }
        if(cmd!=='M' && cmd!=='Z') drawn=true;
        // A second move must be followed by another drawing command.
        const choices=cmd==='M'?draw:cmd==='Z'?commands.filter(i=>t[i]!=='Z'):commands;
        const segment=a.slice(-1-v.arity[cmd]).join(' ');
        const loop=segments.has(segment) && !['H','V','Z','M'].includes(cmd);
        segments.add(segment);
        const next=yield drawn && cmd!=='M' ?
          (loop || a.length>=72 ? fill : [...choices,...fill]) : choices;
        if(!Object.hasOwn(v.arity,next)) { paint=next; break; }
        cmd=next;
      }
      add('d',a.join(' '));
    } else if(tag==='polygon' || tag==='polyline') {
      const a=[];
      const min=tag==='polygon'?6:4;
      const points=new Set();
      let loop=false;
      while(true) {
        const x=yield a.length>=min ? (loop || a.length>=48 ? fill : [...nums,...fill]) : nums;
        if(!/^-?\d+$/.test(x)) {paint=x;break;}
        a.push(x,yield nums);
        const point=a.slice(-2).join(' ');
        loop=points.has(point);
        points.add(point);
      }
      add('points',a.join(' '));
    } else {
      for(const k of v.fields[tag].split(' ')) {
        const radius=['rx','ry'].includes(k);
        add(k,yield radius && tag==='rect'?nn:radius||['width','height','r'].includes(k)?pos:nums);
      }
      paint=yield tag==='line'?[id('none')]:fill;
    }
    if(paint.startsWith('g')) {
      const [x1,y1,x2,y2]=axes[+paint.slice(1)].split(' ');
      const c1=yield* color(yield colors), c2=yield* color(yield colors);
      def='<linearGradient id="g'+n+'" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'">'+
          '<stop offset="0" stop-color="'+c1+'"/><stop offset="1" stop-color="'+c2+'"/></linearGradient>';
      add('fill','url(#g'+n+')');
    } else add('fill',yield* color(paint));
    let next=yield paint==='none'?[id('stroke')]:[id('stroke'),id('even'),...tail];
    if(next==='even') {
      add('fill-rule','evenodd');
      next=yield [id('stroke'),...tail];
    }
    if(next==='stroke') {
      add('stroke',yield* color(yield colors));
      add('stroke-width',+(yield widths).slice(1)/4);
      next=yield tail;
    }
    if(next!=='/>') {
      add('opacity',+(next.slice(1))/20);
      yield [id('/>')];
    }
    return [def,'<'+tag+attrs+'/>'];
  }

  return async function decode(worker,input,options={}) {
    const begin=performance.now();
    const limit=Number.isFinite(options.maxTokens)?Math.min(v.L,Math.max(0,Math.floor(options.maxTokens))):v.L;
    const sample=sampler(options.seed??801,Number.isFinite(options.temperature)?Math.max(0,options.temperature):.45);
    let prev=id('BOS'), count=0, w=512, h=512;
    const shapes=[],defs=[];
    worker.reset(input);
    const history=[];
    let production=[];
    async function step(allowed) {
      const logits=await worker.next(prev);
      // Discourage exact copies without penalizing the first repeated motif.
      if(production.length && allowed.length>1) {
        const repeated=history.filter(row=>row.length>production.length &&
          production.every((val,i)=>row[i]===val));
        if(repeated.length>=2) {
          for(const row of repeated) logits[row[production.length]]-=.35;
        }
      }
      prev=sample(logits,allowed);
      production.push(prev);
      count++;
      return t[prev];
    }
    if(limit>=3) {
      await step([id('<svg')]);
      w=await step(options.scene?[id('512')]:canvas);
      h=await step(options.scene?[id('307')]:w==='512'?canvas:[id('512')]);
    }
    while(count<limit && limit>=3) {
      production=[];
      // The RICH control was trained on eight or more completed elements.
      // A long path can still exhaust the caller's budget before that point.
      const open=await step(shapes.length>=8 ? [...elements,id('</svg>')] : elements);
      if(open==='</svg>') break;
      const rule=shape(open.slice(1),shapes.length);
      let r=rule.next();
      while(!r.done && count<limit) r=rule.next(await step(r.value));
      if(!r.done) break;
      const [def,element]=r.value;
      if(def) defs.push(def);
      shapes.push(element);
      history.push(production);
    }
    const svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+w+' '+h+'">'+
      (defs.length?'<defs>'+defs.join('')+'</defs>':'')+shapes.join('')+'</svg>';
    return {svg,tokensGenerated:count,latencyMs:Math.round((performance.now()-begin)*100)/100};
  };
}


let singleton;
async function initialize() {
  const dir=process.env.PRISM_STAGE1==='1'?'stage1/':'artifacts/';
  const m=await loadJson(dir+'metrics.json');
  const weights=local(dir+'weights.fp16.bin');
  const [v,info,exe]=await Promise.all([loadJson(dir+'vocab.json'),stat(weights),build()]);
  const params=m.layout.reduce((n,[,shape])=>n+shape.reduce((a,b)=>a*b,1),0);
  if (params!==COUNT || m.paramCount!==params || info.size!==params*2 ||
      v.tokens.length!==v.V || v.V!==2048 || v.N!==160 || v.H!==320 || v.P!==2688 ||
      v.version!==2 || v.L!==512 || v.W!==32768 || v.text.length>v.W ||
      Boolean(m.synthetic)!==(dir==='stage1/') ||
      createHash('sha256').update(await readFile(weights)).digest('hex')!==m.weightSHA256)
    throw new Error('Invalid Prism 50M export');
  const evaluation=await loadJson(dir+'local-validation.json').catch(err=>{
    if(err.code!=='ENOENT') throw err;
    return null;
  });
  const evaluated=evaluation?.rows===m.validationRows && evaluation.weightSHA256===m.weightSHA256;
  const worker=await startWorker(exe,weights,v);
  const tokenize=lexicon(v), decode=svgCodec(v);
  const meta={
    name:'PrismGRU 50M'+(m.synthetic?' (synthetic test)':''),
    architecture:'Three bidirectional GRU layers, six contextual pools, residual 2688-wide planner, three FiLM-conditioned 320-wide GRUs and SiLU readout',
    tokenizer:v.text.length+' word IDs, 2048 SVG symbols, 512-step budget',
    paramCount:params, valLoss:m.valLoss, synthetic:!!m.synthetic,
    validSvgRate:evaluated?evaluation.validSvgRate:m.validSvgRate, kaggleValidSvgRate:m.validSvgRate,
    validationDecoder:m.synthetic?'Unevaluated':evaluated?'Constrained local CPU':'Greedy Kaggle GPU',
    trainMinutes:m.trainMinutes,kaggleKernel:m.kaggleKernel
  };
  let queue = Promise.resolve();
  return {
    getMeta() { return { ...meta }; },
    async generate(prompt, options = {}) {
      const run = queue.then(async () => {
        worker.active(true);
        try {
          const ids=tokenize(prompt);
          const words=String(prompt).toLowerCase().match(/[a-z0-9]+/g)??[];
          const simple=options.detail==='simple' ||
            (options.detail===undefined && words.length<=5 && options.scene!==false);
          if(simple) ids[0]=v.text.indexOf('SIMPLE');
          return await decode(worker,ids,{scene:true,temperature:simple ? .25 : .45,...options});
        }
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



