"""Check the deployed worker against the GPU reference recorded at export."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def compare(folder):
    m=json.loads((folder/'metrics.json').read_text())
    assert not m['synthetic'] and m['worldSize']==2 and m['kaggleKernel']=='kaiferen/svg50m-workspace-astra'
    assert m['validationStart']==735000 and m['validationRows']==5161
    count=sum(int(np.prod(dims)) for _,dims in m['layout'])
    assert count==m['paramCount']==50538240
    weights=folder/'weights.fp16.bin'
    assert weights.stat().st_size==2*count
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==m['weightSHA256']
    assert (folder/'vocab.json').stat().st_size<2_000_000
    with np.load(folder/'gpu_reference.npz',allow_pickle=False) as ref:
        x,y,logits=ref['x'],ref['y'],ref['logits']
    assert x.shape==(4,2,160) and y.shape==(4,128) and logits.shape==(4,128,2048)
    assert np.isfinite(logits).all()
    frames=np.concatenate([np.array([-1,*a.ravel(),*b],dtype='<i4') for a,b in zip(x,y)])
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        exe=Path(td)/('prism.exe' if sys.platform=='win32' else 'prism')
        subprocess.run(['gcc','-O3','-std=c11','-mavx2','-mf16c','-mfma','-fopenmp',
                        '-fno-tree-vectorize','-mprefer-vector-width=128','-Wall','-Wextra','-Werror',
                        *(['-static'] if sys.platform=='win32' else []),ROOT/'prism.c','-o',exe,'-lm'],check=True)
        p=subprocess.run([exe,weights],input=frames.tobytes(),stdout=subprocess.PIPE,timeout=60,check=True)
    assert int.from_bytes(p.stdout[:4],'little')==count
    native=np.frombuffer(p.stdout,'<f4',offset=4).reshape(logits.shape)
    assert np.isfinite(native).all()
    diff=np.abs(native-logits)
    matches=native.argmax(-1)==logits.argmax(-1)
    stats=dict(parameters=count,weightSHA256=m['weightSHA256'],device=m['device'],logits=diff.size,
               maxAbs=float(diff.max()),meanAbs=float(diff.mean()),rms=float(np.sqrt((diff**2).mean())),
               top1Matches=int(matches.sum()),steps=matches.size)
    print(json.dumps(stats,indent=2))
    np.testing.assert_allclose(native,logits,atol=.001,rtol=.00005)
    assert matches.all(),np.argwhere(~matches)
    return stats

if __name__=='__main__':
    stats=compare(ROOT/'artifacts')
    (ROOT/'verification').mkdir(exist_ok=True)
    (ROOT/'verification/gpu-parity.json').write_text(json.dumps(stats,indent=2))
