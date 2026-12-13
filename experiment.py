"""One resumable run. No network, no GPU selection by default."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from model_c import Net
from samples import split, tests, NOISE

ARMS = ['raw','fixed','free','scale','tau','joint','cnn','cnn_fixed','from_cnn','from_scale']
PROFILES = {'smoke': (64,32,16,2), 'pilot': (2048,512,64,3), 'full': (55000,5000,128,15)}


def save(obj, path):
    tmp = path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def emit(obj):
    print(json.dumps(obj,allow_nan=False),flush=True)


def batch(data, ids, device):
    x,y = data
    return x[ids].to(device).float()/255, y[ids].to(device)


@torch.no_grad()
def evaluate(net, data, ids, bs, device):
    net.eval()
    stats = torch.zeros(3,device=device)
    for idx in ids.split(bs):
        x,y = batch(data,idx,device)
        out,r = net(x)
        if not torch.isfinite(out).all():
            raise ValueError('nonfinite logits')
        stats[0] += (out.argmax(1)==y).sum()
        stats[1:] += r*len(idx)
    return (stats/len(ids)).tolist()


def run(arm, profile='smoke', seed=17, device='cpu', root='runs', test=False, limit=None, dataset='mnist'):
    if dataset=='fashion':
        import fashion as ds
        root=Path(root)/'fashion'
    elif dataset=='mnist':
        import samples as ds
    else:
        raise ValueError(dataset)
    n,m,bs,epochs = PROFILES[profile]
    if device=='cpu':
        torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    d = Path(root)/profile/str(seed)/arm
    d.mkdir(exist_ok=True,parents=True)
    data, train, val = ds.split()
    train,val=train[:n],val[:m]
    scales=(1.,2.)
    if arm.startswith('from_'):
        source=d.parent/arm[5:]
        if not (source/'done.json').exists():
            raise ValueError('complete source arm first')
        scales=load(source/'best.pt')['scales']
    net=Net(arm,scales=scales).to(device)
    # Fixed calibration batch, no test examples or test labels.
    if arm.startswith('from_'):
        with torch.no_grad():
            x,_=batch(data,train[:256],device)
            ref=Net('fixed').front.to(device)(x)
            net.front.gain.copy_(ref.square().mean().sqrt()/net.front(x).square().mean().sqrt().clamp_min(1e-8))
    opt=torch.optim.Adam([{'params':list(net.conv1.parameters())+list(net.conv2.parameters())+list(net.head.parameters())},
                         {'params':list(net.front.parameters())+[net.w],'lr':.005}],lr=.001)
    code=hashlib.sha256(b''.join(Path(__file__).with_name(s+'.py').read_bytes()
                                 for s in ['experiment','samples','model_c','fetch_data']+(['fashion'] if dataset=='fashion' else []))).hexdigest()
    config=dict(dataset=dataset,arm=arm,profile=profile,seed=seed,scales=list(scales),code=code,epochs=epochs,
                batch=bs,n=n,m=m,steps=net.steps,lr=.001,special_lr=.005)
    last=d/'last.pt'
    best=-1.
    start=0
    if last.exists():
        state=load(last)
        if state['config']!=config:
            raise ValueError('run configuration changed; select a new root')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        best,start=state['best'],state['epoch']
    if test and (start!=epochs or profile!='full'):
        raise ValueError('test requires a finished full run')
    for epoch in range(start,min(limit or epochs,epochs)):
        before=time.monotonic()
        net.train()
        order=train[torch.randperm(n,generator=torch.Generator().manual_seed(seed*1000+epoch))]
        total=0.
        for idx in order.split(bs):
            # Avoid an artificial unit-variance prior in short warmups.
            for bn in (net.conv1[1],net.conv2[1]):
                bn.momentum=max(.1,1/(1+bn.num_batches_tracked.item())) if epoch==0 else .1
            x,y=batch(data,idx,device)
            opt.zero_grad(set_to_none=True)
            out,_=net(x)
            loss=F.cross_entropy(out,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(idx)
        acc,*rates=evaluate(net,data,val,bs,device)
        scales=net.front.scales().detach().tolist()
        row=dict(epoch=epoch+1,arm=arm,seed=seed,val=acc,loss=total/n,
                 scales=None if arm in ('raw','free') else scales,
                 tau=None if net.cnn else net.w.detach().sigmoid().reciprocal().tolist(),
                 rates=None if net.cnn else rates,gain=net.front.gain.item(),seconds=time.monotonic()-before)
        if not net.cnn and min(rates)==0:
            raise ValueError('silent layer')
        emit(row)
        if acc>best:
            best=acc
            save(dict(model=net.state_dict(),scales=scales,row=row,config=config),d/'best.pt')
        (d/f'epoch-{epoch+1}.json').write_text(json.dumps(row))
        save(dict(model=net.state_dict(),opt=opt.state_dict(),epoch=epoch+1,best=best,config=config),last)
    if (limit is None or limit>=epochs) and not test:
        report=dict(config=config,best=best,torch=str(torch.__version__),device=str(device))
        (d/'done.json').write_text(json.dumps(report))
    if test:
        net.load_state_dict(load(d/'best.pt')['model'])
        scores={}
        for name, pair in ds.tests():
            scores[name]=evaluate(net,pair,torch.arange(len(pair[1])),bs,device)[0]
            emit({name:scores[name]})
        scores['mean']=sum(scores[k] for k in ds.NOISE)/len(ds.NOISE)
        (d/'scores.json').write_text(json.dumps(scores))
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=ARMS)
    p.add_argument('--profile',choices=PROFILES,default='smoke')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--root',default='runs')
    p.add_argument('--dataset',choices=['mnist','fashion'],default='mnist')
    p.add_argument('--test',action='store_true')
    run(**vars(p.parse_args()))
