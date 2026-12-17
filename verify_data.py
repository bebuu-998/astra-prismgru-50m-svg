"""Local curation and codec integration. --public additionally tests real HF previews."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from kaggle_kernel import train_svg as t
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
SCENE='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 384">
<defs><linearGradient id="night" x2="0%" y2="100%"><stop stop-color="#123456"/>
<stop style="stop-color:#012345" offset="1"/></linearGradient></defs>
<rect width="512" height="384" fill="url(#night)"/>
<circle cx="390" cy="80" r="34" fill="gold"/>
<ellipse cx="250" cy="352" rx="108" ry="14" fill="navy" opacity=".55"/>
<path d="M220 282 q-10 -120 36 -205 c46 85 39 151 36 205 Z" fill="red" stroke="#840a0a" stroke-width="1.75"/>
<rect x="220" y="272" width="72" height="18" rx="5" ry="4" fill="#abcdef"/>
<g transform="translate(256,170)" fill="cyan" stroke="white" stroke-width="3">
  <circle r="22"/><path d="M-11 0 a11 11 0 0111 -11" fill="none"/>
</g>
<polygon points="230 292 256 352 282 292" fill="orange"/>
<polyline points="240 292 256 325 272 292" fill="yellow"/>
<line x1="35" y1="40" x2="78" y2="90" stroke="white" opacity=".5"/>
<path d="M100 100h12v20l-12 0z M102 102 L110 102 110 118 102 118 Z" fill-rule="evenodd" fill="#ff00aa"/>
</svg>'''

def preview(source):
    import requests
    name,columns,_=t.SOURCES[source]
    r=requests.get('https://datasets-server.huggingface.co/first-rows',
                   params=dict(dataset=name,config='default',split='train'),timeout=45)
    r.raise_for_status()
    records=r.json()['rows']
    data={key:[v['row'][key] for v in records] for key in columns}
    rows,val=t.curate(source,0,data)
    assert rows and not val
    print(name,'curated',len(rows),'of',len(records))
    return rows

def checks(public):
    for bad in ('rgb(999,999,999)','rgb(300,240,12)','rgb(110%,10%,5%)'):
        try: t.color(bad)
        except ValueError: pass
        else: raise AssertionError('invalid channels were accepted')
    torch.manual_seed(8)
    torch.set_num_threads(4)
    target=t.encode(SCENE)
    assert target.count('/>')==11
    assert 'M 220 282 Q 210 162 256 77 C 302 162 295 228 292 282 Z' in ' '.join(target)
    assert 'M 245 170 A 11 11 0 0 1 256 159' in ' '.join(target)
    assert 'g2 #123456 #012345' in ' '.join(target)
    assert t.path_tokens('m1 2 3 4 1 2 h3 v4 s1 2 3 4 t2 1z',(1,1,0,0))==(
        'M 1 2 L 4 6 L 5 8 H 8 V 12 S 9 14 11 16 T 13 17 Z'.split())
    held_svg=SCENE.replace('red','green')
    data=dict(svg=[SCENE,held_svg],caption=['red rocket','heldoutmarker'],
              description=['a red rocket with a cyan window and orange flames. A yellow moon in the background.',
                           'heldoutdescription'])
    rows,val=t.curate(0,t.SPLIT-1,data)
    # The production subsample may omit the final prefix row.
    assert len(val)==1 and val[0][0]==['heldoutmarker']
    rows,_=t.curate(0,0,data)
    assert len(rows)>=3 and rows[0][2]!=rows[1][2] and rows[0][3]!=rows[1][3]
    if public:
        with ThreadPoolExecutor(3) as pool:
            for extra in pool.map(preview,range(3)): rows.extend(extra)
    x,y,vx,vy,groups,cfg,stats=t.pack(rows,val)
    assert 'heldoutmarker' not in cfg['text'] and 'heldoutdescription' not in cfg['text']
    assert 1<=len(x)<=len(rows)-1 and not np.any(np.all(y==vy[0],axis=1))
    assert all(t.valid_sequence(r[1:],cfg['tokens']) for r in y)
    assert not t.valid_sequence([2,3],cfg['tokens'])
    assert not t.valid_sequence(y[0,1:8],cfg['tokens'])
    assert x[0,0,0].tolist()!=x[0,1,0].tolist()
    assert x[0,1,0].tolist()!=x[0,2,0].tolist()
    assert np.bitwise_or.reduce(x[0,1,1])==63
    sampler=t.Sampler(groups,'cpu',87)
    a,b=sampler.sample(torch.tensor(x),torch.tensor(y))
    assert b.shape[1] in (97,193,321,513)
    net=t.Prism()
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4)
    logits=net(a[:2],b[:2,:-1])
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),b[:2,1:].flatten(),ignore_index=0)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    assert torch.isfinite(loss) and all(torch.isfinite(p).all() for p in net.parameters())
    vl,rate=t.validate(net,torch.tensor(vx),torch.tensor(vy),cfg['tokens'])
    assert np.isfinite(vl) and 0<=rate<=1
    print('CPU batch, optimizer, validation smoke OK',float(loss.detach()),vl)
    # Save only the hand-written offline grammar fixture, never public examples.
    cfg=t.config(['rocket','test'],[])
    ids={s:i for i,s in enumerate(cfg['tokens'])}
    seq=t.pack_tokens(target,ids)
    assert t.valid_sequence(seq,cfg['tokens'])
    (ROOT/'stage1').mkdir(exist_ok=True)
    (ROOT/'stage1/fixture.json').write_text(json.dumps(dict(cfg=cfg,seq=seq)))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--public',action='store_true')
    checks(cli.parse_args().public)

