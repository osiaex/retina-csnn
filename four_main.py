"""Four matched CIFAR models. CPU smoke by default. Explicit opt-in for network and evaluation."""
import argparse
import csv
import hashlib
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import requests
import torch
from torch import nn
from torch.nn import functional as F
from cv_trial import SharedBank
from model_c import Net
from fetch_cv import D, BIN, MD5, C, N
from experiment import save, load, batch, evaluate

ARMS=('cnn','raw','fixed','scale')
SEEDS=(17,42,73)
KINDS='gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast elastic_transform pixelate jpeg_compression'.split()
FILES=('four_main.py','cv_trial.py','experiment.py','samples.py','model_c.py','fetch_cv.py','fashion.py','fetch_data.py')
TRAIN=D/'cifar-10-binary.tar.gz'
CORRUPT=D/'CIFAR-10-C.tar'


def ensure(path,url,digest,download):
    if not path.exists() and download:
        D.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.partial')
        print('FOUR_DOWNLOAD_START',path.name,flush=True)
        with requests.get(url,stream=True,timeout=(15,55)) as res:
            res.raise_for_status()
            with tmp.open('wb') as f:
                for j,b in enumerate(res.iter_content(1024**2)):
                    f.write(b)
                    if j%16==0:
                        print('downloaded',f.tell(),flush=True)
        with tmp.open('rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest()!=digest:
                raise ValueError('bad download checksum')
        tmp.replace(path)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!=digest:
            raise ValueError('bad archive checksum')


def dataset(test=False):
    with tarfile.open(TRAIN,'r:gz') as archive:
        names=['test_batch'] if test else [f'data_batch_{j}' for j in range(1,6)]
        rows=[]
        for name in names:
            raw=archive.extractfile('cifar-10-batches-bin/'+name+'.bin').read()
            rows.append(torch.from_numpy(np.frombuffer(raw,np.uint8).copy()).view(10000,3073))
    a=torch.cat(rows)
    return a[:,1:].reshape(-1,3,32,32),a[:,0].long()


def split(y):
    gen=torch.Generator().manual_seed(20261212)
    ids=[torch.where(y==k)[0] for k in range(10)]
    groups=[x[torch.randperm(len(x),generator=gen)] for x in ids]
    def shuffle(parts):
        x=torch.cat(parts)
        return x[torch.randperm(len(x),generator=gen)]
    return shuffle([x[500:] for x in groups]),shuffle([x[:500] for x in groups])


def model(arm,seed):
    torch.manual_seed(seed)
    net=Net('fixed')
    net.cnn=arm=='cnn'
    net.front=SharedBank('raw' if net.cnn else arm)
    net.conv1[0]=nn.Conv2d(6,32,3,padding=1,bias=False)
    net.head=nn.Linear(64*8*8,10)
    return net


def manifest(arm,seed,smoke):
    digest=hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes() for n in FILES)).hexdigest()
    return dict(arm=arm,seed=seed,smoke=smoke,code=digest,epochs=2 if smoke else 15,
                batch=16 if smoke else 128,train=64 if smoke else 45000,val=32 if smoke else 5000)


def train(data,ids,folder,cfg,device,until=None):
    arm,seed=cfg['arm'],cfg['seed']
    train_ids,val=ids[0][:cfg['train']],ids[1][:cfg['val']]
    folder.mkdir(exist_ok=True,parents=True)
    net=model(arm,seed).to(device)
    backbone=[p for name,p in net.named_parameters() if p.requires_grad and not name.startswith('front.')]
    opt=torch.optim.Adam([{'params':backbone},{'params':net.front.parameters(),'lr':.005}],lr=.001)
    last=folder/'last.pt'
    history=[]
    best=-1
    if last.exists():
        state=load(last)
        if state['config']!=cfg:
            raise ValueError('incompatible checkpoint')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history=state['history']
        best=max(row['val'] for row in history)
    for e in range(len(history),min(until or cfg['epochs'],cfg['epochs'])):
        start=time.monotonic()
        order=train_ids[torch.randperm(len(train_ids),generator=torch.Generator().manual_seed(seed*1000+e))]
        net.train()
        total=0.
        for i,sub in enumerate(order.split(cfg['batch'])):
            for bn in (net.conv1[1],net.conv2[1]):
                bn.momentum=max(.1,1/(i+1)) if e==0 else .1
            x,y=batch(data,sub,device)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x)[0],y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(sub)
            if i and i%100==0:
                print(arm,e+1,i,flush=True)
        acc,*rates=evaluate(net,data,val,cfg['batch'],device)
        if not net.cnn and min(rates)<=0:
            raise RuntimeError('silent spiking layer')
        row=dict(epoch=e+1,val=acc,loss=total/len(order),rates=None if net.cnn else rates,
                 scales=net.front.filters[0].scales().detach().tolist() if arm in ('scale','fixed') else None,
                 seconds=time.monotonic()-start)
        print(arm,seed,row,flush=True)
        history.append(row)
        if acc>best:
            best=acc
            save(dict(model=net.state_dict(),config=cfg,row=row),folder/'best.pt')
        save(dict(model=net.state_dict(),config=cfg,history=history,optimizer=opt.state_dict()),last)
        (folder/'history.json').write_text(json.dumps(history,indent=2))


def conditions(clean):
    x,y=clean
    yield 'clean',0,x
    with tarfile.open(CORRUPT,'r:') as archive:
        def read(name):
            member=archive.getmember('CIFAR-10-C/'+name+'.npy')
            with archive.extractfile(member) as f:
                import io
                return np.load(io.BytesIO(f.read()),allow_pickle=False)
        labels=read('labels').reshape(-1,10000)
        if len(labels) not in (1,5) or not np.all(labels==y.numpy()):
            raise ValueError('CIFAR-10-C label order')
        for name in KINDS:
            a=read(name)
            if a.shape!=(50000,32,32,3) or a.dtype!=np.uint8:
                raise ValueError(name)
            for j,v in enumerate(a.reshape(5,10000,32,32,3)):
                yield name,j+1,torch.from_numpy(v).permute(0,3,1,2)


@torch.no_grad()
def score(net,images,y,device):
    preds=[]
    for x in images.split(128):
        out=net(x.to(device).float()/255)[0]
        if not torch.isfinite(out).all():
            raise ValueError('invalid predictions')
        preds.append(out.argmax(1).cpu())
    hits=torch.cat(preds)==y
    return dict(correct_all=int(hits.sum()),correct_unseen=int(hits[N:].sum()))


def assess(folder,cfg,device,download):
    state=load(folder/'best.pt')
    last=load(folder/'last.pt')
    if (state['config']!=cfg or last['config']!=cfg or len(last['history'])!=cfg['epochs']
            or state['row']!=max(last['history'],key=lambda r:r['val'])):
        raise ValueError('finish matched training before testing')
    ensure(CORRUPT,C,'56bf5dcef84df0e2308c6dcbcbbd8499',download)
    net=model(cfg['arm'],cfg['seed']).to(device)
    net.load_state_dict(state['model'])
    net.eval()
    clean=dataset(True)
    for kind,level,images in conditions(clean):
        dest=folder/f'{kind}-{level}.json'
        if dest.exists():
            continue
        row=dict(kind=kind,level=level,**score(net,images,clean[1],device))
        tmp=dest.with_suffix('.part')
        tmp.write_text(json.dumps(row))
        tmp.replace(dest)
        print(row,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=ARMS)
    p.add_argument('--seed',type=int,choices=SEEDS,default=17)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--mode',choices=['smoke','train','eval'],default='smoke')
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    ensure(TRAIN,BIN,MD5,a.download)
    cfg=manifest(a.arm,a.seed,a.mode=='smoke')
    folder=Path('runs/four')/('smoke' if cfg['smoke'] else 'full')/str(a.seed)/a.arm
    if a.mode=='eval':
        assess(folder,cfg,a.device,a.download)
    else:
        data=dataset()
        train(data,split(data[1]),folder,cfg,a.device)
