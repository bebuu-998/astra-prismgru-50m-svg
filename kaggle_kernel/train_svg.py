"""Prism 50M. Self-contained Kaggle script. Importing it is offline and CPU-safe."""
import collections
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist

START = time.monotonic()
ROOT = Path('/kaggle/working')
SLUG = 'kaiferen/svg50m-workspace-astra'
W, V, D, H, P, N, L = 32768, 2048, 384, 320, 2688, 160, 512
SPLIT, TOTAL = 735000, 740161
SEED = 801
MINUTES = 56
ROLE = {
    'breaks': 'and with beside plus featuring against while behind under above below near on in over between , . ;',
    'setting': 'background ground floor horizon distant landscape night sky sea ocean grass water road sunset sunrise forest beach clouds cloud space field starry stars backdrop mountain mountains',
    'color': 'red orange yellow green blue violet purple indigo pink white black grey gray brown gold golden silver navy cyan lime turquoise coral teal beige maroon colorful dark bright light pale shadow shadows glowing highlights gradient sunset sun sunny lighting',
    'layout': 'left right top above bottom below behind by under beside next over near center centre front between around across along in out on through underneath into towards from at upper lower large small tiny tall wide two three four five'
}
ROLE = {k: set(v.split()) for k, v in ROLE.items()}

def log(*args):
    print('%6.1fs' % (time.monotonic()-START), *args, flush=True)

def words(text):
    return re.findall(r'[a-z0-9]+|[.,;]', str(text or '').lower())[:N]

def features(ws, index, detailed=True):
    # Bit 0 covers the whole prompt. The other pools overlap by design.
    a = np.zeros((2, N), dtype=np.int32)
    secondary = False
    a[:,0] = index['RICH' if detailed else 'SIMPLE'], 1
    for i, w in enumerate(ws[:N-1] or ['UNK']):
        if i >= 2 and w in ROLE['breaks']:
            secondary = True
        mask = 1 | (4 if secondary else 2)
        for j, role in enumerate(('setting','color','layout'), 3):
            if w in ROLE[role]:
                mask |= 1 << j
        a[:,i+1] = index.get(w, 1), mask
    return a

class Prism(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(W, D, padding_idx=0)
        self.encoder = nn.GRU(D, D, 3, batch_first=True, bidirectional=True)
        self.mix = nn.Linear(6*2*D, P)
        self.norm = nn.LayerNorm(P)
        self.refine = nn.Linear(P, P)
        self.final = nn.LayerNorm(P)
        self.film = nn.Linear(P, 9*H)
        self.symbol = nn.Embedding(V, H)
        self.cells = nn.ModuleList(nn.GRU(H, H, batch_first=True) for _ in range(3))
        self.pre = nn.LayerNorm(H)
        self.expand = nn.Linear(H, 512)
        self.shrink = nn.Linear(512, H)
        self.post = nn.LayerNorm(H)
        self.head = nn.Linear(H, V)

    def plan(self, x):
        # Use the same fixed padding horizon in cuDNN and the native BiGRU.
        enc, _ = self.encoder(self.word(x[:,0].long()))
        bits = x[:,1].long()
        slots = []
        for j in range(6):
            mask = ((bits >> j) & 1).unsqueeze(-1).to(enc.dtype)
            slots.append((mask*enc).sum(1)/mask.sum(1).clamp_min(1))
        p = self.norm(self.mix(torch.cat(slots, -1)))
        p = self.final(p + F.silu(self.refine(p)))
        coeff = self.film(p).reshape(-1,3,3,H)
        return [(a.tanh()[None].contiguous(), 1+.5*g[:,None].tanh(), b[:,None])
                for a,g,b in (coeff[:,i].unbind(1) for i in range(3))]

    def decode(self, y, plan):
        z = self.symbol(y).to(plan[0][1].dtype)
        updated = []
        for i,(cell,(h,g,b)) in enumerate(zip(self.cells, plan)):
            out, h = cell(z*g+b, h)
            z = out if i == 0 else out + .5*z
            updated.append((h,g,b))
        z = self.pre(z)
        return self.head(self.post(z + self.shrink(F.silu(self.expand(z))))), updated

    def forward(self, x, y):
        return self.decode(y, self.plan(x))[0]

def export(net, cfg, metrics, dest):
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert 45_000_000 <= count <= 55_000_000
    dest.mkdir(exist_ok=True, parents=True)
    layout = []
    digest = hashlib.sha256()
    with (dest/'weights.fp16.bin').open('wb') as f:
        for name,p in net.named_parameters():
            layout.append([name,list(p.shape)])
            arr = p.detach().half().cpu().numpy()
            assert np.isfinite(arr).all(), name
            digest.update(arr.tobytes())
            arr.tofile(f)
        assert f.tell() == count*2
    info = dict(metrics, layout=layout, paramCount=count, kaggleKernel=SLUG,
                weightSHA256=digest.hexdigest(), validationStart=SPLIT, validationRows=TOTAL-SPLIT)
    vocab = json.dumps(cfg, separators=(',',':'))
    assert len(vocab) < 2_000_000
    (dest/'vocab.json').write_text(vocab)
    (dest/'metrics.json').write_text(json.dumps(info,indent=2))


FIELDS = dict(rect='x y width height rx ry',circle='cx cy r',ellipse='cx cy rx ry',
              line='x1 y1 x2 y2',polygon='points',polyline='points',path='d')
ARITY = dict(M=2,L=2,H=1,V=1,Q=4,T=2,C=6,S=4,A=7,Z=0)
def config(vocab, palette):
    from PIL import ImageColor
    text = ['PAD','UNK','RICH','SIMPLE']+list(dict.fromkeys(w for w in vocab if len(w)<=32 and w not in ('PAD','UNK','RICH','SIMPLE')))[:W-4]
    t = ['PAD','BOS','<svg','</svg>','/>','none','stroke','rgb','even']
    t += ['<'+k for k in FIELDS]+list(ARITY)
    t += [str(i) for i in range(-192,832)]
    t += ['b'+str(i) for i in range(256)]+['g'+str(i) for i in range(8)]
    t += ['w'+str(i) for i in range(1,129)]+['o'+str(i) for i in range(1,20)]
    t += list(dict.fromkeys([ImageColor.getrgb(k) for k in ImageColor.colormap]))
    t = ['#%02x%02x%02x'%s if isinstance(s,tuple) else s for s in t]
    t = list(dict.fromkeys(t+list(palette)))[:V]
    t += ['unused'+str(i) for i in range(V-len(t))]
    assert len(set(t))==V
    return dict(text=text,tokens=t,fields=FIELDS,roles={k:sorted(v) for k,v in ROLE.items()},
                arity=ARITY,H=H,D=D,P=P,N=N,L=L,W=W,V=V,version=2)


# Geometry is canonicalized to absolute coordinates with longest side 512.
# Keep complete paths only, expanding implicit segments and preserving arc flags.
NUM = r'[-+]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][-+]?\d+)?'
NUMBER = re.compile(NUM)
SEG = re.compile(r'[MmLlHhVvCcSsQqTtAaZz]|'+NUM)
def number(s, default=0.):
    m = NUMBER.match(str(s).strip())
    return float(m[0]) if m else default

def quant(x, low=-192, high=831):
    return str(max(low,min(high,round(x))))

def path_tokens(d, transform):
    sx,sy,tx,ty = transform
    seq = SEG.findall(d)
    if not seq or seq[0] not in ('M','m') or len(seq)>1200:
        raise ValueError('path')
    i = 0
    cmd = ''
    x=y=x0=y0=0.
    out = []
    while i<len(seq):
        if seq[i].isalpha():
            cmd = seq[i]
            i += 1
        upper = cmd.upper()
        k = ARITY[upper]
        if upper=='Z':
            x,y=x0,y0
            if out[-1]!='Z':
                out.append('Z')
            cmd=''
            continue
        vals = []
        for j in range(k):
            # Compact SVG arc syntax can concatenate flags and x coordinates.
            if upper=='A' and j in (3,4):
                if seq[i][0] not in '01':
                    raise ValueError('flag')
                vals.append(float(seq[i][0]))
                seq[i]=seq[i][1:]
                if not seq[i]:
                    i+=1
            else:
                vals.append(float(seq[i]))
                i+=1
        if upper=='M' and out and out[-3:-2]==['M']:
            del out[-3:]
        out.append(upper)
        if upper=='A':
            out.extend([quant(abs(vals[0])*sx,1),quant(abs(vals[1])*sy,1),quant(vals[2]%360),
                        str(int(vals[3])),str(int(vals[4]))])
            vals=vals[5:]
        for j,v in enumerate(vals):
            vertical = upper=='V' or j%2==1
            if cmd.islower():
                v += y if vertical else x
            if vertical:
                out.append(quant(sy*v+ty))
                if j>=len(vals)-2: y=v
            else:
                out.append(quant(sx*v+tx))
                if j>=len(vals)-2: x=v
        if upper=='M':
            x0,y0=x,y
            cmd='l' if cmd=='m' else 'L'
    if len(out)<5 or out[-3]=='M' or any(a=='M' and out[i+3]=='Z' for i,a in enumerate(out[:-3])):
        raise ValueError('empty subpath')
    return out

def transform(parent, value):
    sx,sy,tx,ty=parent
    for name,body in re.findall(r'(\w+)\s*\(([^)]*)\)',value):
        a=list(map(float,NUMBER.findall(body)))
        if name=='translate':
            tx+=a[0]*sx
            ty+=(a[1] if len(a)>1 else 0)*sy
        elif name=='scale':
            sx*=a[0]
            sy*=a[-1]
        elif name=='matrix' and len(a)==6 and a[1]==a[2]==0:
            tx+=a[4]*sx
            ty+=a[5]*sy
            sx*=a[0]
            sy*=a[3]
        else:
            raise ValueError('unsupported transform')
    if min(sx,sy)<=0:
        raise ValueError('reflection')
    return sx,sy,tx,ty

def color(value):
    from PIL import ImageColor
    s=value.lower().strip()
    if s in ('none','transparent',''):
        return 'none'
    if s=='currentcolor':
        return '#000000'
    if re.fullmatch('#[a-f0-9]{6}',s):
        return s
    c=ImageColor.getrgb(s)
    # Pillow accepts some out-of-range CSS channels. The byte codec cannot.
    if any(not isinstance(channel,int) or not 0<=channel<=255 for channel in c):
        raise ValueError('invalid RGB channel')
    return 'none' if len(c)==4 and not c[3] else '#%02x%02x%02x'%c[:3]

def tag(el):
    return el.tag.split('}')[-1]

def style(el):
    a=dict(el.attrib)
    for pair in a.get('style','').split(';'):
        k,sep,v=pair.partition(':')
        if sep: a[k.strip()]=v.strip()
    return a

def encode(svg):
    if not svg or len(svg)>50000 or '<!ENTITY' in svg:
        raise ValueError('size')
    root=ET.fromstring(svg)
    if tag(root)!='svg': raise ValueError('root')
    box=NUMBER.findall(root.get('viewBox',''))
    if len(box)==4: x,y,w,h=map(float,box)
    else: x,y,w,h=0,0,number(root.get('width'),500),number(root.get('height'),300)
    if min(w,h)<=0 or max(w,h)>10*min(w,h):
        raise ValueError('aspect')
    scale=512/max(w,h)
    out=['<svg',quant(w*scale,1),quant(h*scale,1)]
    grads={}
    for el in root.iter():
        if tag(el) not in ('linearGradient','radialGradient'): continue
        stops=[style(z).get('stop-color','black') for z in el if tag(z)=='stop']
        if len(stops)<2: continue
        dx=number(el.get('x2'),100)-number(el.get('x1'))
        dy=number(el.get('y2'))-number(el.get('y1'))
        pair=[color(stops[0]),color(stops[-1])]
        if 'none' not in pair:
            grads['url(#'+el.get('id','')+')']=['g'+str(round(math.atan2(dy,dx)*4/math.pi)%8),*pair]
    def visit(el, inherited, tr, alpha, depth):
        key=tag(el)
        if depth>24: raise ValueError('nesting')
        if key not in FIELDS and key not in ('g','svg','a'):
            if key in ('use','image','text','style'): raise ValueError('unsupported')
            return
        a=style(el)
        if a.get('display')=='none' or a.get('visibility')=='hidden': return
        tr=transform(tr,a.get('transform',''))
        alpha*=number(a.get('opacity'),1)
        if alpha<=0: return
        prop={k:a.get(k,v) for k,v in inherited.items()}
        if key not in FIELDS:
            for child in el: visit(child,prop,tr,alpha,depth+1)
            return
        fill=prop['fill'] if key!='line' else 'none'
        paint=grads[fill] if fill in grads else [color(fill)]
        stroke=color(prop['stroke'])
        sw=number(prop['stroke-width'],1)
        if sw<=0 or number(prop['stroke-opacity'],1)<=0: stroke='none'
        if number(prop['fill-opacity'],1)<=0: paint=['none']
        if paint==['none'] and stroke=='none': return
        alpha*=number(prop['stroke-opacity' if paint==['none'] else 'fill-opacity'],1)
        sx,sy,tx,ty=tr
        if key=='path':
            geo=path_tokens(a.get('d',''),tr)
        elif key in ('polygon','polyline'):
            points=NUMBER.findall(a.get('points',''))
            if len(points)%2 or len(points)<(6 if key=='polygon' else 4):
                raise ValueError('points')
            geo=[quant(float(v)*(sy if i%2 else sx)+(ty if i%2 else tx)) for i,v in enumerate(points)]
        else:
            geo=[]
            for field in FIELDS[key].split():
                raw=a.get(field)
                if key=='rect' and raw is None and field in ('rx','ry'):
                    raw=a.get('ry' if field=='rx' else 'rx')
                vert=field in ('y','y1','y2','cy','height','ry')
                length=field in ('width','height','rx','ry','r')
                val=number(raw)
                if str(raw).endswith('%'): val*=.01*(h if vert else w)
                v=val*(sy if vert else sx)
                if length:
                    optional=key=='rect' and field in ('rx','ry')
                    if not optional and v<=0: return
                    geo.append(quant(v,0 if optional else 1))
                else:
                    geo.append(quant(v+(ty if vert else tx)))
            if key=='line' and geo[:2]==geo[2:]: return
        out.extend(['<'+key,*geo,*paint])
        if prop['fill-rule']=='evenodd' and paint!=['none']: out.append('even')
        if stroke!='none': out.extend(['stroke',stroke,'w'+quant(4*sw*(sx+sy)/2,1,128)])
        if alpha<.975: out.append('o'+quant(20*alpha,1,19))
        out.append('/>')
    visit(root,dict(fill='black',stroke='none',**{'stroke-width':'1','fill-opacity':'1',
          'stroke-opacity':'1','fill-rule':root.get('fill-rule','nonzero')}),(scale,scale,-x*scale,-y*scale),1,0)
    if len(out)==3: raise ValueError('no geometry')
    if any(s.startswith('#') and not re.fullmatch(r'#[0-9a-f]{6}',s) for s in out):
        raise ValueError('invalid paint')
    return out+['</svg>']

def pack_tokens(seq, ids):
    result=[]
    for s in seq:
        if s in ids: result.append(ids[s])
        elif s.startswith('#'):
            result.append(ids['rgb'])
            result.extend(ids['b'+str(c)] for c in bytes.fromhex(s[1:]))
        else: raise ValueError(s)
    return result


SOURCES = [
    ('wexhi/text-to-svg',['caption','description','svg'],None),
    ('xingxm/SVGX-Core-250k',['name','blip_caption','qwen_caption','svg_code'],6),
    ('starvector/text2svg-stack',['caption_blip2','caption_llava','caption_cogvlm','Svg'],1)
]
def fetch(job):
    """Bound concurrent transfers and project columns at the Parquet decoder."""
    import requests
    import pyarrow.parquet as pq
    source,i,url,directory=job
    name,columns,_=SOURCES[source]
    path=directory/f'{source}-{i}.parquet'
    for attempt in range(5):
        try:
            fallback=f'https://huggingface.co/datasets/{name}/resolve/refs%2Fconvert%2Fparquet/default/train/{i:04}.parquet'
            with requests.get(url if attempt%2==0 else fallback,stream=True,timeout=(20,120)) as r:
                r.raise_for_status()
                with path.open('wb') as f:
                    for chunk in r.iter_content(1<<20):
                        f.write(chunk)
            with pq.ParquetFile(path) as pf:
                assert set(columns)<=set(pf.schema.names)
                log(name,i,pf.metadata.num_rows,'rows')
            return path
        except Exception as exc:
            log('download retry',name,i,type(exc).__name__)
            if attempt==4: raise
            time.sleep(2**attempt)

def batches(directory):
    import requests
    import pyarrow.parquet as pq
    jobs=[]
    for source,(name,cols,limit) in enumerate(SOURCES):
        for attempt in range(4):
            try:
                r=requests.get('https://huggingface.co/api/datasets/'+name+'/parquet',timeout=30)
                r.raise_for_status()
                urls=r.json()['default']['train']
                break
            except Exception:
                if attempt==3: raise
                time.sleep(2**attempt)
        urls=sorted(urls,key=lambda u:int(u.rsplit('/',1)[1].split('.')[0]))
        jobs.extend((source,i,url,directory) for i,url in enumerate(urls[:limit]))
    offsets=[0]*len(SOURCES)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        # Ordered consumption makes the validation boundary independent of network timing.
        for (source,_,_,_),file in zip(jobs,pool.map(fetch,jobs)):
            with pq.ParquetFile(file) as pf:
                for batch in pf.iter_batches(batch_size=2048,columns=SOURCES[source][1]):
                    yield source,offsets[source],batch.to_pydict()
                    offsets[source]+=batch.num_rows
            file.unlink()
    assert offsets[0]==TOTAL,offsets
    log('projected source sizes',offsets)

def example(source, data, i):
    def get(k):
        return str(data[k][i] or '').strip()
    if source==0:
        return get('caption'),get('description'),get('svg')
    if source==1:
        name=get('name').replace('_',' ').replace('-',' ')
        short=get('blip_caption')
        return name or short,get('qwen_caption'),get('svg_code')
    return get('caption_blip2'),get('caption_llava') or get('caption_cogvlm'),get('Svg')

BAD=(ValueError,IndexError,KeyError,ET.ParseError,OverflowError,TypeError,RecursionError)
def fingerprint(s):
    return hashlib.blake2b(s.encode(),digest_size=16).digest()

def curate(source,offset,data):
    from PIL import ImageColor
    val=[]
    rows=[]
    for i in range(len(next(iter(data.values())))):
        j=offset+i
        scene=source==0 and j<1738
        held=source==0 and j>=SPLIT
        if source==0 and not scene and not held and (j*2654435761%2**32)>2**32*.22:
            continue
        short,long,svg=example(source,data,i)
        if held:
            try: seq=encode(svg)
            except BAD: seq=[]
            val.append((words(short),seq,fingerprint(svg)))
            continue
        if not short or not long or len(svg)>24000: continue
        if source and (svg.count('<')<6 or len(svg)>16000): continue
        try: seq=encode(svg)
        except BAD: continue
        shapes=seq.count('/>')
        palette={s for s in seq if s.startswith('#')}
        if not (2<=shapes<=40 and len(seq)<=L) or len(palette)<2: continue
        if not scene and shapes<5: continue
        if len({p.strip() for p in ' '.join(seq[3:-1]).split('/>')[:-1]})<2: continue
        captions=[words(short),words(long)]
        if source==1:
            captions.append(words(data['blip_caption'][i]))
        elif source==2:
            captions.append(words(data['caption_cogvlm'][i]))
        if not all(captions[:2]): continue
        if len(captions)==2 or not captions[-1]:
            captions=captions[:2]+[(captions[0]+['.']+captions[1])[:N]]
        mentioned=set(captions[0]+captions[1])
        matches=0
        for name in mentioned.intersection(ImageColor.colormap):
            rgb=ImageColor.getrgb(name)
            matches+=any(sum((a-b)**2 for a,b in zip(rgb,bytes.fromhex(c[1:])))<=90**2 for c in palette)
        weight=1+2*(shapes>=5)+2*(shapes>=8)+2*(len(palette)>=4)+min(3,matches)
        weight+=int(any(s in seq for s in ('C','Q','A','g0','g2')))
        if scene: weight*=4
        raw=fingerprint(svg)
        rows.append((source,scene,captions,seq,weight,raw))
        # Vary only colors that are named in the prompt and matched exactly
        # in the target. Recolor the same paint throughout each illustration.
        if scene:
            hues='red orange yellow green blue purple pink brown gold cyan violet teal navy coral'.split()
            named={w:color(w) for w in hues}
            matches=[w for w in hues if w in mentioned and named[w] in palette]
            choices=[w for w in hues if w not in mentioned and named[w] not in palette]
            if matches and choices:
                old=matches[0]
                new=random.Random(SEED+j).choice(choices)
                alt=[[new if w==old else w for w in c] for c in captions]
                paint=[named[new] if s==named[old] else s for s in seq]
                rows.append((source,scene,alt,paint,weight//2,raw))
    return rows,val

def prepared_batches(stream):
    # Start CPU workers before CUDA and before the download thread pool.
    import multiprocessing as mp
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 2),
            mp_context=mp.get_context('spawn' if os.name=='nt' else 'fork')) as pool:
        pool.submit(fingerprint, 'ready').result()
        pending=collections.deque()
        for job in stream:
            pending.append(pool.submit(curate,*job))
            if len(pending)>=10: yield pending.popleft().result()
        while pending: yield pending.popleft().result()

def pack(rows,held):
    # Remove cross-source target duplicates before either vocabulary is fitted.
    banned={h for _,_,h in held}
    excluded={fingerprint(' '.join(s)) for _,s,_ in held if s}
    kept=[]
    counts=collections.Counter()
    palette=collections.Counter()
    for source,scene,caps,seq,weight,raw in rows:
        if raw in banned: continue
        signature=fingerprint(' '.join(seq))
        if signature in excluded: continue
        excluded.add(signature)
        kept.append((source,scene,caps,seq,weight))
        for cap in caps: counts.update(cap)
        palette.update(s for s in seq if s.startswith('#'))
    cfg=config([w for w,_ in counts.most_common()],[c for c,_ in palette.most_common()])
    index={w:i for i,w in enumerate(cfg['text'])}
    ids={s:i for i,s in enumerate(cfg['tokens'])}
    x=np.zeros((len(kept),3,2,N),dtype=np.int32)
    y=np.zeros((len(kept),L+1),dtype=np.int16)
    stats=collections.Counter()
    groups=collections.defaultdict(list)
    n=0
    for src,scene,caps,seq,weight in kept:
        target=pack_tokens(seq,ids)
        if len(target)>L: continue
        for j,ws in enumerate(caps): x[n,j]=features(ws,index,seq.count('/>')>=8)
        y[n,0]=1
        y[n,1:len(target)+1]=target
        bucket=next(k for k in (96,192,320,512) if k>=len(target))
        groups[(src,scene,bucket)].extend([n]*weight)
        stats[SOURCES[src][0]]+=1
        stats['scenes']+=int(scene)
        stats['eightOrMore']+=int(seq.count('/>')>=8)
        stats['longTargets']+=int(len(target)>320)
        n+=1
    vx=np.stack([features(ws,index) for ws,_,_ in held])
    vy=np.zeros((len(held),L+1),dtype=np.int16)
    for j,(_,s,_) in enumerate(held):
        target=pack_tokens(s,ids)[:L]
        vy[j,0]=1
        vy[j,1:len(target)+1]=target
    stats['validationWithTargets']=int(np.count_nonzero(vy[:,1]))
    stats['trainingRows']=n
    log('curation',dict(stats),'words',len(index))
    return (x[:n],y[:n],vx,vy,dict(groups),cfg,dict(stats))

def prepare():
    rows=[]
    held=[]
    with tempfile.TemporaryDirectory() as tmp:
        for batch,val in prepared_batches(batches(Path(tmp))):
            rows.extend(batch)
            held.extend(val)
    assert len(held)==TOTAL-SPLIT
    data=pack(rows,held)
    assert all(data[-1][name]>0 for name,_,_ in SOURCES)
    return data


def valid_sequence(row, tokens):
    """Strict structural score for unmasked Kaggle generations, without repairs."""
    it=iter(tokens[i] for i in row)
    def coordinate(lo=-192,hi=831):
        x=int(next(it))
        if not lo<=x<=hi: raise ValueError
    def solid(x):
        if x=='rgb':
            for _ in range(3):
                if not next(it).startswith('b'): raise ValueError
        elif not x.startswith('#'): raise ValueError
    try:
        if next(it)!='<svg': return False
        coordinate(1,512)
        coordinate(1,512)
        n=0
        while True:
            key=next(it)
            if key=='</svg>': return n>0
            if not key.startswith('<') or key[1:] not in FIELDS: return False
            key=key[1:]
            if key=='path':
                cmd=next(it)
                if cmd!='M': return False
                prev=''
                while cmd in ARITY:
                    if prev=='M' and cmd in ('M','Z') or prev==cmd=='Z': return False
                    for j in range(ARITY[cmd]):
                        if cmd=='A' and j in (3,4): coordinate(0,1)
                        else: coordinate(1 if cmd=='A' and j<2 else -192)
                    prev,cmd=cmd,next(it)
                if prev=='M': return False
                paint=cmd
            elif key in ('polygon','polyline'):
                k=0
                paint=next(it)
                while paint.lstrip('-').isdigit():
                    coordinate()
                    k+=1
                    paint=next(it)
                if k<(3 if key=='polygon' else 2): return False
            else:
                for field in FIELDS[key].split():
                    if field in ('rx','ry') and key=='rect': coordinate(0)
                    else: coordinate(1 if field in ('width','height','rx','ry','r') else -192)
                paint=next(it)
            if key=='line' and paint!='none': return False
            if paint.startswith('g'):
                solid(next(it))
                solid(next(it))
            elif paint!='none': solid(paint)
            a=next(it)
            if paint=='none' and a!='stroke': return False
            if a=='even': a=next(it)
            if a=='stroke':
                solid(next(it))
                if not next(it).startswith('w'): return False
                a=next(it)
            if a.startswith('o'): a=next(it)
            if a!='/>': return False
            n+=1
    except (ValueError,StopIteration,IndexError):
        return False

@torch.no_grad()
def validate(net,x,y,tokens):
    net.eval()
    totals=torch.zeros(4,device=x.device,dtype=torch.float64)
    totals[3]=len(x)
    with torch.autocast('cuda',dtype=torch.float16,enabled=x.is_cuda):
        for a,b in zip(x.split(48),y.split(48)):
            logits=net(a,b[:,:-1].long())
            gold=b[:,1:].long()
            totals[0]+=F.cross_entropy(logits.flatten(0,1),gold.flatten(),ignore_index=0,reduction='sum')
            totals[1]+=gold.count_nonzero()
        good=0
        for a in x.split(384):
            state=net.plan(a)
            prev=torch.ones((len(a),1),dtype=torch.long,device=x.device)
            seq=[]
            for _ in range(L):
                z,state=net.decode(prev,state)
                prev=z[:,0].argmax(1,keepdim=True)
                seq.append(prev)
            good+=sum(valid_sequence(row,tokens) for row in torch.cat(seq,1).tolist())
        totals[2]=good
    if dist.is_initialized(): dist.all_reduce(totals)
    loss,den,ok,rows=totals.tolist()
    return loss/den,ok/rows

@torch.no_grad()
def gpu_reference(net,cfg,device):
    # Match the on-disk FP16 rounding and native FP32 accumulation.
    net.eval().half().float()
    prompts=['a red rocket in space','shark in open sea',
             'a red rocket launching into a dark starry night sky with bright orange exhaust flames and a yellow moon',
             'a white sailboat with a blue sail floating on calm ocean water under a sunset sky with clouds']
    ix={w:i for i,w in enumerate(cfg['text'])}
    x=np.stack([features(words(p),ix) for p in prompts])
    y=np.random.default_rng(801).integers(0,V,(len(x),128),dtype=np.int32)
    prefix=['BOS','<svg','512','512','<circle','256','256','128','#ff0000','/>']
    y[:,:len(prefix)]=[cfg['tokens'].index(s) for s in prefix]
    logits=net(torch.tensor(x,device=device),torch.tensor(y,device=device,dtype=torch.long))
    np.savez(ROOT/'gpu_reference.npz',x=x,y=y,logits=logits.float().cpu().numpy())

class Sampler:
    """Source mass, then length bucket, then quality-weighted row and caption."""
    def __init__(self,groups,device,seed):
        self.rng=random.Random(seed)
        self.keys=list(groups)
        self.tables=[torch.tensor(groups[k],device=device,dtype=torch.long) for k in self.keys]
        self.device=device
        mass={(0,True):.30,(0,False):.15,(1,False):.45,(2,False):.10}
        sums=collections.Counter()
        for k in self.keys: sums[k[:2]]+=len(groups[k])
        self.weights=[mass[k[:2]]*len(groups[k])/sums[k[:2]] for k in self.keys]

    def sample(self,x,y):
        i=self.rng.choices(range(len(self.keys)),weights=self.weights)[0]
        length=self.keys[i][2]
        n={96:192,192:112,320:72,512:48}[length]
        table=self.tables[i]
        rows=table[torch.randint(len(table),(n,),device=self.device)]
        u=torch.rand(n,device=self.device)
        variant=(u>=.4).long()+(u>=.85).long()
        return x[rows,variant],y[rows,:length+1].long()

def train(rank,world,rendezvous,data):
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    torch.manual_seed(SEED)
    dist.init_process_group('nccl',init_method=rendezvous,rank=rank,world_size=world)
    try:
        x,y,vx,vy,groups,cfg,stats=data
        x,y=[torch.from_numpy(a).to(device) for a in (x,y)]
        vx,vy=[torch.from_numpy(a[rank::world].copy()).to(device) for a in (vx,vy)]
        sampler=Sampler(groups,device,SEED+rank)
        net=Prism().to(device)
        count=sum(p.numel() for p in net.parameters() if p.requires_grad)
        assert count==50_538_240
        log('rank',rank,torch.cuda.get_device_name(rank),'parameters',count)
        ddp=nn.parallel.DistributedDataParallel(net,device_ids=[rank],gradient_as_bucket_view=True)
        torch.manual_seed(SEED+rank)
        opt=torch.optim.AdamW(ddp.parameters(),lr=.0008,betas=(.9,.98),weight_decay=.015,fused=True)
        scaler=torch.amp.GradScaler('cuda',init_scale=1024)
        curve=[]
        validation_curve=[]
        step=elapsed=0
        budget=MINUTES*60
        accum=torch.zeros(3,device=device,dtype=torch.float64)
        dist.barrier()
        start=time.monotonic()
        while elapsed<budget:
            lr=.001*min(1,(step+10)/350)*(.07+.93*math.cos(elapsed/budget*math.pi/2)**2)
            opt.param_groups[0]['lr']=lr
            a,b=sampler.sample(x,y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                z=ddp(a,b[:,:-1])
                loss=F.cross_entropy(z.flatten(0,1),b[:,1:].flatten(),ignore_index=0)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            step+=1
            accum[0]+=loss.detach()
            accum[1]+=b[:,1:].count_nonzero()
            accum[2]+=b[:,1:].numel()
            if step==1 or step%25==0:
                clock=torch.tensor([time.monotonic()-start],device=device,dtype=torch.float64)
                dist.broadcast(clock,0)
                elapsed=clock.item()
                if step==1 or step%500==0 or elapsed>=budget:
                    agg=accum.clone()
                    dist.all_reduce(agg)
                    mean,trained,positions=agg.tolist()
                    assert math.isfinite(mean)
                    if rank==0:
                        curve.append([step,elapsed,mean/(world*step),int(trained)])
                        log('step / seconds / mean loss / target tokens',curve[-1])
                if len(validation_curve)<4 and (len(validation_curve)+1)*budget/5<=elapsed<budget:
                    vl,rate=validate(net,vx[:256],vy[:256],cfg['tokens'])
                    net.train()
                    seen=accum[1].clone()
                    dist.all_reduce(seen)
                    validation_curve.append([step,elapsed,int(seen.item()),vl,rate,512])
                    if rank==0: log('validation',validation_curve[-1])
        vl,rate=validate(net,vx,vy,cfg['tokens'])
        if rank==0:
            assert math.isfinite(vl)
            validation_curve.append([step,elapsed,int(trained),vl,rate,TOTAL-SPLIT])
            metrics=dict(synthetic=False,trainMinutes=elapsed/60,wallSeconds=time.monotonic()-START,
                         device=torch.cuda.get_device_name(rank),worldSize=world,valLoss=vl,
                         validSvgRate=rate,validationDecoder='Greedy full token grammar, no repair',
                         steps=step,curve=curve,trainedTokens=int(trained),tokenPositions=int(positions),
                         curation=stats,validationCurve=validation_curve)
            export(net,cfg,metrics,ROOT)
            gpu_reference(net,cfg,device)
            log('exported',count,vl,rate,stats)
    finally:
        dist.destroy_process_group()

def main():
    # Do not initialize CUDA in the parent. Fork after CPU preprocessing ends
    # so a notebook-converted script can share its immutable examples by COW.
    torch.set_num_threads(1)
    data=prepare()
    with tempfile.TemporaryDirectory() as tmp:
        url=(Path(tmp)/'rendezvous').as_uri()
        torch.multiprocessing.start_processes(train,args=(2,url,data),nprocs=2,join=True,start_method='fork')

if __name__=='__main__':
    main()

