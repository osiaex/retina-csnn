"""Budget-matched experiments. Preserve the original four_main.py code digest."""
import torch,time,json,sys,hashlib
from pathlib import Path
from torch import nn
import four_main as m
from parameter_audit import residual, SmallViT

original=m.model
files=m.FILES+('followup.py','parameter_audit.py','competition.py')

class Baseline(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.net={'res':residual,'vit':SmallViT}[arm]()
        self.cnn=True
        self.front=nn.Identity()
    def forward(self,x):
        return self.net(x),x.new_zeros(2)

def make(arm,seed):
    arm=arm.removesuffix('long')
    if arm=='fixed':
        return original(arm,seed)
    torch.manual_seed(seed)
    return Baseline(arm)

def config(arm,seed,smoke):
    cfg=m.manifest(arm,seed,smoke)
    cfg['code']=hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes() for n in files)).hexdigest()
    if arm.endswith('long'):
        cfg['epochs']=45
    return cfg

def extend(parent,folder,cfg):
    arm=cfg['arm'].removesuffix('long')
    seed=cfg['seed']
    prior=m.manifest(arm,seed,False) if arm=='fixed' else config(arm,seed,False)
    last=m.load(parent/'last.pt')
    best=m.load(parent/'best.pt')
    assert last['config']==prior==best['config']
    assert len(last['history'])==15 and best['row']==max(last['history'],key=lambda r:r['val'])
    assert {int(v['step']) for v in last['optimizer']['state'].values()}=={5280}
    for obj,name in [(best,'best.pt'),(last,'last.pt')]:
        obj['config']=cfg
        m.save(obj,folder/name)

def train(data,folder,cfg,device):
    seed,arm=cfg['seed'],cfg['arm']
    folder.mkdir(exist_ok=True,parents=True)
    if arm.endswith('long') and not (folder/'last.pt').exists():
        extend(folder.parent/arm[:-4],folder,cfg)
    if arm=='fixedlong':
        return m.train(data,m.split(data[1]),folder,cfg,device)
    ids,val=m.split(data[1])
    ids,val=ids[:cfg['train']],val[:cfg['val']]
    net=make(arm,seed).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    history=[]
    if (folder/'last.pt').exists():
        last=m.load(folder/'last.pt')
        assert last['config']==cfg
        history=last['history']
        net.load_state_dict(last['model'])
        opt.load_state_dict(last['optimizer'])
    best=max((r['val'] for r in history),default=-1)
    bns=[l for l in net.modules() if isinstance(l,nn.BatchNorm2d)]
    for e in range(len(history),cfg['epochs']):
        start=time.monotonic()
        order=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed*1000+e))]
        net.train()
        total=0.
        for i,sub in enumerate(order.split(cfg['batch'])):
            for bn in bns:
                bn.momentum=max(.1,1/(i+1)) if e==0 else .1
            x,y=m.batch(data,sub,device)
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(net(x)[0],y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(sub)
            if i and i%100==0:print(arm,e+1,i,flush=True)
        acc=m.evaluate(net,data,val,cfg['batch'],device)[0]
        row=dict(epoch=e+1,val=acc,loss=total/len(order),rates=None,scales=None,seconds=time.monotonic()-start)
        print(arm,seed,row,flush=True)
        history.append(row)
        if acc>best:
            best=acc
            m.save(dict(model=net.state_dict(),config=cfg,row=row),folder/'best.pt')
        m.save(dict(model=net.state_dict(),config=cfg,history=history,optimizer=opt.state_dict()),folder/'last.pt')
        (folder/'history.json').write_text(json.dumps(history,indent=2))

if __name__=='__main__':
    arm,seed,mode=sys.argv[1:]
    seed=int(seed)
    assert arm in ('res','vit','fixedlong','reslong','vitlong') and mode in ('smoke','train','eval')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    m.model=make
    cfg=config(arm,seed,mode=='smoke')
    folder=Path('runs/four')/('smoke' if cfg['smoke'] else 'full')/str(seed)/arm
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'runtime.txt').write_text(str((torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),sys.version)))
    m.ensure(m.TRAIN,m.BIN,m.MD5,True)
    if mode=='eval':m.assess(folder,cfg,'cuda',True)
    else:train(m.dataset(),folder,cfg,'cuda')
