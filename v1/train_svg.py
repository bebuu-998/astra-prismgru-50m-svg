"""PrismGRU. Train only on the ordered prefix of wexhi/text-to-svg."""
import collections, concurrent.futures, io, json, math, random, re, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import requests, pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

START=time.monotonic()
def log(*args):
    print('%6.1fs' % (time.monotonic()-START),*args,flush=True)
random.seed(801)
np.random.seed(801)
torch.manual_seed(801)
V,W,D,H=1536,16384,320,640
L=160
N=20
ROOT=Path('/kaggle/working')
SLUG='kaiferen/svg15m-workspace-astra'
def download(i):
    for trial in range(4):
        try:
            url=f'https://huggingface.co/api/datasets/wexhi/text-to-svg/parquet/default/train/{i}.parquet'
            if trial%2: url=f'https://huggingface.co/datasets/wexhi/text-to-svg/resolve/refs%2Fconvert%2Fparquet/default/train/{i:04}.parquet'
            r=requests.get(url,timeout=90)
            r.raise_for_status()
            tab=pq.read_table(io.BytesIO(r.content),columns=['caption','svg'])
            log('parquet',i,len(tab))
            return tab
        except Exception as err: log('retry',trial,type(err).__name__)
    raise RuntimeError('parquet download failed')

STOP=set('a an the in at by for and with from of on is to as into over its it that this there has are some his her under up out against through across above near around next down two between along front back behind showing looks'.split())
def words(s):
    return [w for w in re.findall('[a-z0-9]+',s.lower()) if w not in STOP][:N-1]
# Each geometric primitive is an XML production. No multi-shape tokens.
fields={'rect':'x y width height','ellipse':'cx cy rx ry','circle':'cx cy r',
        'line':'x1 y1 x2 y2','polygon':'points','polyline':'points','path':'d'}
tagre=re.compile(r'<(svg|rect|path|circle|ellipse|polygon|polyline|line)\b([^>]*)>')
attrre=re.compile(r'([\w:-]+)\s*=\s*["\']([^"\']*)["\']')
number=re.compile(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?')
cmdre=re.compile(r'[MmLlHhVvCcSsQqTtAaZz]|'+number.pattern)
def quant(x):
    try: return str(max(-512,min(1023,round(float(x)))))
    except Exception: return '0'
def dim(x,default):
    n=number.search(x)
    return quant(n[0]) if n else default
def col(s):
    s=s.strip().lower().replace('grey','gray')
    if re.fullmatch('#[0-9a-f]{3}',s): s='#'+''.join(c+c for c in s[1:])
    if s in hexmap: return hexmap[s]
    if re.fullmatch('#[0-9a-f]{6}|[a-z]{2,22}',s): return s
    return 'gray'
colors='red orange yellow green blue purple pink brown white black gray gold cyan lime violet teal navy silver coral turquoise indigo maroon'.split()
hexmap=dict(zip(('#'+s for s in 'ff0000 ffa500 ffff00 008000 0000ff 800080 ffc0cb a52a2a ffffff 000000 808080 ffd700 00ffff 00ff00 ee82ee 008080 000080 c0c0c0 ff7f50 40e0d0 4b0082 800000'.split()),colors))
hexmap.update(currentcolor='black',transparent='none')
def encode(s,limit=L+1):
    out=['<svg']
    for m in tagre.finditer(s):
        key,body=m.groups()
        a=dict(attrre.findall(body))
        if key=='svg':
            if len(out)>1: continue
            box=number.findall(a.get('viewBox',''))
            out.extend([quant(v) for v in box[2:4]] if len(box)==4 else [dim(a.get('width',''),'500'),dim(a.get('height',''),'300')])
            continue
        if len(out)<3: out.extend(['500','300'])
        names=fields[key].split()
        if len(names)==1:
            vals=cmdre.findall(a.get(names[0],''))
            if not vals: continue
            geo=[v if v.isalpha() else quant(v) for v in vals[:limit]]
        else: geo=[dim(a.get(n,''),'0') for n in names]
        out.append('<'+key)
        out.extend(geo)
        if len(out)>=limit: break
        for name in ('fill','stroke'):
            if name in a: out.append(name+'='+col(a[name]))
        for name in ('stroke-width','opacity','rx','ry'):
            if name in a and (name not in ('rx','ry') or key=='rect'):
                val=a[name]
                if re.fullmatch(r'\d*\.?\d{1,4}',val): out.append(name+'='+val)
        out.append('/>')
        if len(out)>=limit: break
    if len(out)==1: out.extend(['500','300'])
    out.append('</svg>')
    return out[:limit]

def prepare():
    from collections import Counter
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        tables=list(pool.map(download,[0,1]))
    import pyarrow as pa
    table=pa.concat_tables(tables)
    assert len(table)==740161
    train=table.slice(0,735000)
    held=table.slice(735000,5161)
    counts=Counter()
    for batch in train.select(['caption']).to_batches(max_chunksize=50000):
        for c in batch.column(0).to_pylist(): counts.update(words(c))
    # Uniform subsample of the icon collection, plus all the scene examples.
    raw=train.slice(0,1738).to_pydict()
    idx=np.random.choice(len(train)-1738,105000,replace=False)+1738
    aux=train.take(np.sort(idx)).to_pydict()
    examples=[[],[]]
    tokcounts=Counter()
    focus=Counter()
    for domain,data in enumerate([raw,aux]):
        for c,s in zip(data['caption'],data['svg']):
            if len(s)>4500: continue
            t=encode(s)
            if len(t)<7 or (domain==0 and t[-1]!='</svg>'): continue
            w=words(c)
            if not domain: focus.update(w)
            examples[domain].append((w,t))
            tokcounts.update(t)
    text=['PAD','scene','icon','UNK']+list(dict.fromkeys(colors+list(focus)+[w for w,_ in counts.most_common(W)]))[:W-4]
    tokens=['PAD','BOS','<svg','</svg>','/>']+['<'+k for k in fields]+list('MmLlHhVvCcSsQqTtAaZz')
    tokens+=[str(i) for i in range(-100,513)]
    tokens+=[k+'='+v for k in ('fill','stroke') for v in colors+['none']]
    tokens=list(dict.fromkeys(tokens+[s for s,_ in tokcounts.most_common()]))[:V]
    ids={v:i for i,v in enumerate(tokens)}
    ix={v:i for i,v in enumerate(text)}
    assert len(tokens)==V
    def tok(t):
        if t in ids: return ids[t]
        if t.startswith('fill='): return ids['fill=gray']
        if t.startswith('stroke='): return ids['stroke=black']
        if t[0] in '-0123456789': return ids[str(min(max(int(t),-100),512))]
        return ids['stroke-width=1']
    def pack(rows,domain):
        x=np.zeros((len(rows),N),np.int64)
        y=np.zeros((len(rows),L+2),np.int64)
        y[:,0]=1
        for i,(w,t) in enumerate(rows):
            x[i,0]=domain
            x[i,1:len(w)+1]=[ix.get(z,3) for z in w]
            y[i,1:len(t)+1]=[tok(z) for z in t]
        return torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda()
    scene,icon=examples
    # Attach a color adjective to the dominant foreground paint and vary it.
    aug=[]
    for w,t in scene:
        palette=[z for z in t if z.startswith('fill=') and z!='fill=none']
        if not palette: continue
        if t[3:8]==['<rect','0','0',t[1],t[2]] and len(palette)>1: palette=palette[1:]
        paint=palette[0]
        if len(set(palette))>1 and paint in ['fill=black','fill=white'] and paint[5:] not in w:
            paint=next((p for p in palette if p not in ['fill=black','fill=white']),paint)
        for cc in random.sample(colors,6):
            aug.append((([cc]+[u for u in w if u not in colors])[:N-1],['fill='+cc if z==paint else z for z in t]))
    val=held.to_pydict()
    vrows=[(words(c),encode(s)) for c,s in zip(val['caption'],val['svg'])]
    log('training only',len(scene),len(aug),len(icon),'val',len(vrows),'word count',len(text))
    config=dict(text=text,tokens=tokens,stop=sorted(STOP),fields=fields,colors=colors,
                sceneWords=sorted(focus),H=H,D=D,N=N,L=L,W=W,V=V)
    (ROOT/'vocab.json').write_text(json.dumps(config,separators=(',',':')))
    return pack(scene,1),pack(aug,1),pack(icon,2),pack(vrows,2),config

class Prism(nn.Module):
    def __init__(self):
        super().__init__()
        self.word=nn.Embedding(W,D,padding_idx=0)
        self.mix=nn.Linear(D,H)
        self.ln=nn.LayerNorm(H)
        self.start=nn.Linear(H,2*H)
        self.stream=nn.Linear(H,D)
        self.tint=nn.Linear(H,2*H)
        self.symbol=nn.Embedding(V,D)
        self.base=nn.GRU(2*D,H,batch_first=True)
        self.detail=nn.GRU(H,H,batch_first=True)
        self.pre=nn.LayerNorm(H)
        self.expand=nn.Linear(H,H*2)
        self.shrink=nn.Linear(H*2,H)
        self.post=nn.LayerNorm(H)
        self.readout=nn.Linear(H,V)
    def plan(self,x):
        e=self.word(x)
        # Fixed positional decay, with a dedicated style channel.
        weight=(1+torch.arange(N,device=x.device).float()*.16).reciprocal()
        weight[0]=.45
        pooled=(e*weight[None,:,None]).sum(1)
        p=self.ln(F.silu(self.mix(pooled)))
        one,two=self.start(p).tanh().chunk(2,-1)
        scale,bias=self.tint(p).chunk(2,-1)
        return self.stream(p)[:,None],1+.5*scale[:,None].tanh(),bias[:,None],one[None].contiguous(),two[None].contiguous()
    def decode(self,y,plan):
        stream,g,b,s1,s2=plan
        first,s1=self.base(torch.cat((self.symbol(y),stream.expand(-1,y.size(1),-1)),2),s1)
        second,s2=self.detail(first*g+b,s2)
        z=self.pre(second+.5*first)
        z=self.post(z+self.shrink(F.silu(self.expand(z))))
        return self.readout(z),(stream,g,b,s1,s2)
    def forward(self,x,y):
        return self.decode(y,self.plan(x))[0]

@torch.no_grad()
def validate(net,val):
    net.eval()
    total=den=0
    with torch.autocast('cuda',dtype=torch.float16):
        for x,y in zip(val[0].split(128),val[1].split(128)):
            gold=y[:,1:L+1]
            logits=net(x,y[:,:L])
            total+=F.cross_entropy(logits.float().flatten(0,1),gold.flatten(),ignore_index=0,reduction='sum')
            den+=gold.count_nonzero()
    net.train()
    return (total/den).item()

def render(seq,config):
    tokens=config['tokens']
    t=[tokens[i] for i in seq]
    assert t[0]=='<svg'
    w,h=map(int,t[1:3])
    assert w>0 and h>0
    out=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">'
    i=3
    n=0
    while t[i]!='</svg>':
        tag=t[i][1:]
        names=fields[tag].split()
        i+=1
        attrs={}
        if len(names)>1:
            for key in names:
                attrs[key]=str(int(t[i]))
                i+=1
        else:
            j=i
            while '=' not in t[i] and t[i]!='/>' : i+=1
            assert i>j
            attrs[names[0]]=' '.join(t[j:i])
        while t[i]!='/>':
            k,v=t[i].split('=')
            attrs[k]=v
            i+=1
        i+=1
        out+='<'+tag+''.join(f' {k}="{v}"' for k,v in attrs.items())+'/>'
        n+=1
    assert n>0
    ET.fromstring(out+'</svg>')

@torch.no_grad()
def validity(net,val,config):
    net.eval()
    good=0
    for x in val[0].split(512):
        x=x.clone()
        x[:,0]=1
        with torch.autocast('cuda',dtype=torch.float16):
            p=net.plan(x)
            seq=[]
            y=torch.ones((len(x),1),device='cuda',dtype=torch.long)
            for _ in range(L):
                out,p=net.decode(y,p)
                y=out[:,0].argmax(1,keepdim=True)
                seq.append(y)
        for row in torch.cat(seq,1).tolist():
            try: render(row,config)
            except Exception: continue
            good+=1
    return good/len(val[0])

def main():
    log(torch.__version__,torch.cuda.get_device_name(0))
    net=Prism().cuda()
    count=sum(p.numel() for p in net.parameters() if p.requires_grad)
    log('trainable parameters',count)
    assert 13500000<=count<=16500000
    scene,aug,icon,val,config=prepare()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,betas=(.9,.98),weight_decay=.015,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    def draw(src,n):
        x,y=src
        i=torch.randint(len(x),(n,),device='cuda')
        return x[i],y[i]
    curve=[]
    start=time.monotonic()
    duration=max(910,min(1160,1340-(start-START)))
    log('train budget',duration)
    step=0
    lossacc=0
    elapsed=0
    while elapsed<duration:
        progress=elapsed/duration
        lr=.0015*min(1,(step+10)/250)*(.075+.925*math.cos(progress*math.pi/2)**2)
        opt.param_groups[0]['lr']=lr
        ns,na=(36,16) if progress<.65 else (44,24)
        batches=[draw(scene,ns),draw(aug,na),draw(icon,128-ns-na)]
        x,y=[torch.cat(v) for v in zip(*batches)]
        # Drop context words while preserving the first content word.
        x[:ns+na,2:].masked_fill_(torch.rand((ns+na,N-2),device='cuda')<.20,0)
        length=L if step%4==0 else 96
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            z=net(x,y[:,:length])
            loss=F.cross_entropy(z.flatten(0,1),y[:,1:length+1].flatten(),ignore_index=0)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        step+=1
        lossacc+=loss.detach()
        if step%100==0 or step==1:
            mean=lossacc.item()/(1 if step==1 else 99 if step==100 else 100)
            lossacc=0
            elapsed=time.monotonic()-start
            if step%500==0 or step<=100: log(step,'loss',mean,'lr',lr,'s/step',elapsed/step)
            if len(curve)<4 and elapsed>=duration*(len(curve)+1)/5:
                vl=validate(net,val)
                curve.append([step,elapsed,vl])
                log('held out',curve[-1])
    elapsed=time.monotonic()-start
    vl=validate(net,val)
    curve.append([step,elapsed,vl])
    assert math.isfinite(vl)
    log('final validation loss',vl)
    manifest=[]
    with (ROOT/'weights.fp16.bin').open('wb') as f:
        for k,p in net.named_parameters():
            manifest.append([k,list(p.shape)])
            p.detach().half().cpu().numpy().tofile(f)
    rate=validity(net,val,config)
    metrics=dict(paramCount=count,valLoss=vl,validSvgRate=rate,trainMinutes=elapsed/60,kaggleKernel=SLUG,
                 curve=curve,validationRows=5161,validationStart=735000,steps=step,device=torch.cuda.get_device_name(0),
                 wallSeconds=time.monotonic()-START)
    log(metrics)
    metrics['layout']=manifest
    (ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
