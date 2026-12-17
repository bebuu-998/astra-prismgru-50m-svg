"""Exercise distributed training on two local CPU processes without contacting Kaggle."""
from pathlib import Path
import tempfile
import torch
import torch.distributed as dist
from kaggle_kernel import train_svg as t

def worker(rank,url):
    torch.set_num_threads(2)
    torch.manual_seed(t.SEED+rank)
    dist.init_process_group('gloo',init_method=url,rank=rank,world_size=2)
    try:
        net=t.Prism()
        ddp=torch.nn.parallel.DistributedDataParallel(net,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(ddp.parameters(),lr=.001)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            x=torch.randint(1,t.W,(2,2,t.N))
            x[:,1]=torch.randint(1,64,(2,t.N))
            y=torch.randint(0,t.V,(2,12+rank*4))
            z=ddp(x,y[:,:-1])
            loss=torch.nn.functional.cross_entropy(z.flatten(0,1),y[:,1:].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.)
            opt.step()
            sums=torch.stack([p.detach().sum() for p in net.parameters()])
            assert torch.isfinite(sums).all()
            reference=sums.clone()
            dist.broadcast(reference,0)
            torch.testing.assert_close(sums,reference,rtol=0,atol=0)
        if rank==0: print('2 CPU ranks, two updates with different sequence lengths, all',len(sums),'tensor sums synchronized.')
    finally:
        dist.destroy_process_group()

if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent/'stage1') as tmp:
        url=(Path(tmp)/'rendezvous').as_uri()
        torch.multiprocessing.spawn(worker,args=(url,),nprocs=2,join=True)
