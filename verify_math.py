"""Verify the deployed checkpoint. Use --synthetic for isolated random weights."""
from pathlib import Path
import subprocess
import sys
import json
import numpy as np
import torch
from kaggle_kernel import train_svg as t

ROOT = Path(__file__).resolve().parent
DIR = ROOT/'stage1'
PROMPTS = ['a red rocket launching into a dark starry night sky with orange flames and a yellow crescent moon',
           'a lighthouse above a small red boat, with stars behind it. '*25, 'shark', '']
def run():
    torch.set_num_threads(4)
    torch.manual_seed(385)
    net = t.Prism()
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert count == 50538240 and 45000000 <= count <= 55000000
    print('Trainable parameters',count)
    leaves = {type(m).__name__ for m in net.modules() if not list(m.children())}
    assert leaves == {'GRU','Linear','LayerNorm','Embedding'}, leaves
    print('Leaf types', sorted(leaves))
    ws = [t.words(p) for p in PROMPTS]
    cfg = t.config([w for row in ws for w in row], [])
    idx = {v:i for i,v in enumerate(cfg['text'])}
    x = np.stack([t.features(s,idx) for s in ws])
    # A small autograd exercise on a separate graph, with no parameter update.
    loss = torch.nn.functional.cross_entropy(
        net(torch.tensor(x[:2]),torch.ones((2,11),dtype=torch.long)).flatten(0,1),
        torch.arange(22))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in net.parameters())
    net.zero_grad(set_to_none=True)
    print('CPU backward OK, finite gradients for every parameter tensor')
    t.export(net,cfg,dict(synthetic=True,trainMinutes=0,valLoss=None,validSvgRate=None),DIR)
    meta = json.loads((DIR/'metrics.json').read_text())
    assert meta['layout'] == [[k,list(p.shape)] for k,p in net.named_parameters()]
    # Compare identical rounded weights with float accumulators in both implementations.
    net.eval().half().float()
    rng = np.random.default_rng(48)
    y = rng.integers(t.V,size=(len(ws),t.L),dtype=np.int32)
    y[:,0]=1
    y[0,-1]=t.V-1
    with torch.no_grad():
        ref=net(torch.tensor(x),torch.tensor(y)).numpy()
    exe = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else DIR/('check.exe' if sys.platform=='win32' else 'check')
    if len(sys.argv)==1:
        subprocess.run(['gcc','-O3','-std=c11','-mavx2','-mf16c','-mfma','-fopenmp','-fno-tree-vectorize','-mprefer-vector-width=128',
                        *(['-static'] if sys.platform=='win32' else []),'-Wall','-Wextra','-Werror',
                        ROOT/'prism.c','-o',exe,'-lm'],check=True)
    frame = np.concatenate([np.array([-1,*a.ravel(),*b],dtype='<i4') for a,b in zip(x,y)])
    buf = subprocess.run([exe,DIR/'weights.fp16.bin'],input=frame.tobytes(),stdout=subprocess.PIPE,check=True,timeout=60).stdout
    assert int.from_bytes(buf[:4],'little')==count
    got = np.frombuffer(buf, '<f4',offset=4).reshape(ref.shape)
    err = np.abs(got-ref)
    print('logits',err.size,'max',err.max(),'mean',err.mean(),'top1 matches',np.mean(got.argmax(-1)==ref.argmax(-1)))
    np.testing.assert_allclose(got,ref,atol=2e-5,rtol=1e-5)
    np.testing.assert_array_equal(got.argmax(-1),ref.argmax(-1))
    (DIR/'prompts.json').write_text(json.dumps(list(zip(PROMPTS,x.reshape(len(ws),-1).tolist()))))
def trained():
    import re
    from verify_gpu import compare
    torch.set_num_threads(4)
    model=t.Prism().eval()
    folder=ROOT/'artifacts'
    manifest=json.loads((folder/'metrics.json').read_text())
    assert manifest['layout']==[[k,list(p.shape)] for k,p in model.named_parameters()]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==50_538_240
    leaves={type(m).__name__ for m in model.modules() if not list(m.children())}
    assert leaves=={'GRU','Embedding','Linear','LayerNorm'}
    for f in ('kaggle_kernel/train_svg.py','infer.mjs','prism.c'):
        assert not re.search(r'attention|transformer|scaled_dot_product|\bsdpa\b|\battn\b|\bq\s*@\s*k\b|from_pretrained',
                             (ROOT/f).read_text(),re.I), f
    print('Trainable parameters 50,538,240. Zero attention layers. Leaf types:',sorted(leaves))
    stats=compare(folder)
    with torch.no_grad(),(folder/'weights.fp16.bin').open('rb') as f:
        for p in model.parameters():
            a=np.fromfile(f,dtype='<f2',count=p.numel()).reshape(tuple(p.shape))
            assert np.isfinite(a).all()
            p.copy_(torch.from_numpy(a))
        assert not f.read(1)
        with np.load(folder/'gpu_reference.npz',allow_pickle=False) as ref:
            out=model(torch.from_numpy(ref['x']),torch.from_numpy(ref['y']).long()).numpy()
            np.testing.assert_allclose(out,ref['logits'],atol=.001,rtol=.00005)
            np.testing.assert_array_equal(out.argmax(-1),ref['logits'].argmax(-1))
            stats.update(cpuTorchMaxAbs=float(np.max(np.abs(out-ref['logits']))),leafTypes=sorted(leaves))
    (ROOT/'verification').mkdir(exist_ok=True)
    (ROOT/'verification/gpu-parity.json').write_text(json.dumps(stats,indent=2))
    print('CPU PyTorch reference also passed, max abs error',stats['cpuTorchMaxAbs'])

if __name__=='__main__':
    if '--synthetic' in sys.argv:
        sys.argv.remove('--synthetic')
        run()
    else:
        trained()

