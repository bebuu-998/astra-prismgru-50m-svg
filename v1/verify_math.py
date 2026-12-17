"""Numerical test of the native worker against NumPy, no PyTorch required."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import time, subprocess, sys
from tempfile import TemporaryDirectory
import json
ROOT=Path(__file__).resolve().parent
H,D,V,W,N=640,320,1536,16384,20
size=15337536
def shapes():
    def lin(key,a,b):
        return [(key+'.weight',(b,a)),(key+'.bias',(b,))]
    def norm(key):
        return [(key+'.weight',(H,)),(key+'.bias',(H,))]
    def recurrent(key):
        return [(key+'.'+t+'_l0',(3*H,H) if 'weight' in t else (3*H,))
                for t in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    return ([('word.weight',(W,D))]+lin('mix',D,H)+norm('ln')+lin('start',H,H*2)+lin('stream',H,D)+
            lin('tint',H,H*2)+[('symbol.weight',(V,D))]+recurrent('base')+recurrent('detail')+
            norm('pre')+lin('expand',H,2*H)+lin('shrink',2*H,H)+norm('post')+lin('readout',H,V))
def sigmoid(x): return 1/(1+np.exp(-x))
def silu(x): return x*sigmoid(x)
def reference(params,ids,tokens):
    def linear(name,x):
        return params[name+'.weight']@x+params[name+'.bias']
    def normalize(name,x):
        return (x-x.mean())/np.sqrt(x.var()+1.e-5)*params[name+'.weight']+params[name+'.bias']
    def gru(name,x,h):
        def part(key,z):
            return np.split(params[name+'.weight_'+key+'_l0']@z+params[name+'.bias_'+key+'_l0'],3)
        r,z,n=part('ih',x)
        rh,zh,nh=part('hh',h)
        update=sigmoid(z+zh)
        state=np.tanh(n+sigmoid(r+rh)*nh)
        return update*h+(1-update)*state
    weights=1/(1+np.arange(N,dtype='f')*.16)
    weights[0]=.45
    weights[ids==0]=0
    p=normalize('ln',silu(linear('mix',weights@params['word.weight'][ids])))
    base,detail=np.split(np.tanh(linear('start',p)),2)
    ctx=linear('stream',p)
    gain,bias=np.split(linear('tint',p),2)
    for token in tokens:
        base=gru('base',np.concatenate([params['symbol.weight'][token],ctx]),base)
        detail=gru('detail',base*(1+.5*np.tanh(gain))+bias,detail)
        x=normalize('pre',detail+.5*base)
        x=normalize('post',x+linear('shrink',silu(linear('expand',x))))
        yield linear('readout',x)
def test(fname,binary):
    p={}
    with open(fname,'rb') as f:
        for key,shape in shapes(): p[key]=np.fromfile(f,'<f2',np.prod(shape)).reshape(shape).astype('f')
        assert f.tell()==size*2 and not f.read(1)
    metadata=ROOT/'artifacts/metrics.json'
    if metadata.exists():
        assert json.loads(metadata.read_text())['layout']==json.loads(json.dumps(shapes()))
    ids=np.array([1,54,203,24,91,70,620]+[0]*13,dtype='i')
    tokens=[1,2,35,50,5,6,7,0,100,120,510,1204,702,1503,113,3]
    with subprocess.Popen([binary,fname],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        assert int.from_bytes(proc.stdout.read(4),'little')==size
        begin=time.perf_counter()
        data=np.array([-1,*ids,*tokens*10],dtype='<i4')
        buf,_=proc.communicate(data.tobytes())
        assert proc.returncode==0, (proc.returncode,len(buf))
        print('160 recurrent steps in %.1f ms'%((time.perf_counter()-begin)*1000))
        got=np.frombuffer(buf,'<f4').reshape(-1,V)[:len(tokens)]
        ref=np.stack(list(reference(p,ids,tokens)))
        print('logit error max %.7g mean %.7g'%(np.abs(got-ref).max(),np.abs(got-ref).mean()))
        np.testing.assert_allclose(got,ref,atol=.0004,rtol=2e-5)
if __name__=='__main__':
    binary=Path(sys.argv[1]).resolve()
    checkpoint=ROOT/'artifacts/weights.fp16.bin'
    if checkpoint.exists(): test(checkpoint,binary)
    else:
        with TemporaryDirectory(dir=ROOT) as path:
            fn=Path(path)/'random.bin'
            with open(fn,'wb') as f:
                rng=np.random.default_rng(497)
                for key,shape in shapes():
                    norm=key in ('pre.weight','post.weight','ln.weight')
                    emb=key in ('word.weight','symbol.weight')
                    rng.normal(int(norm),.9 if emb else .04,shape).astype('<f2').tofile(f)
            test(fn,binary)
