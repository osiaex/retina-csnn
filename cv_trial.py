"""Matched exploratory runs; original checkpoints remain unchanged."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import fashion
from model_c import Net, Retina
from experiment import batch, evaluate, save, load
from fetch_cv import D, N, MD5, KINDS, LEVEL

ARMS=('raw','fixed','scale','multi_fixed','multi')
OUT=Path('runs/cv-trial')


class SharedBank(nn.Module):
    """Shared spatial kernels per color. Average responses after ON/OFF rectification."""
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        scales=[(.65,1.3),(1.,2.),(1.45,2.75)] if arm.startswith('multi') else [(1.,2.)]
        self.filters=nn.ModuleList([Retina(arm in ('scale','multi'),ab) for ab in scales])

    def forward(self,x):
        if self.arm=='raw':
            return x.repeat(1,2,1,1)/2**.5
        c=x.shape[1]
        k=torch.cat([f.kernel() for f in self.filters]).repeat(c,1,1,1)
        z=F.conv2d(F.pad(x,(6,)*4,mode='reflect'),k,groups=c).unflatten(1,(c,len(self.filters)))
        return torch.cat([z.relu(),(-z).relu()],1).mean(2)


def make(arm,rgb):
    torch.manual_seed(17)
    net=Net('fixed')
    net.front=SharedBank(arm)
    if rgb:
        net.conv1[0]=nn.Conv2d(6,32,3,padding=1,bias=False)
        net.head=nn.Linear(64*8*8,10)
    return net


def cifar():
    archive=D/'cifar-10-binary.tar.gz'
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'md5').hexdigest()==MD5
    with tarfile.open(archive,'r:gz') as t:
        def get(name):
            buf=t.extractfile('cifar-10-batches-bin/'+name+'.bin').read()
            return torch.from_numpy(np.frombuffer(buf,dtype=np.uint8).copy()).view(10000,3073)
        train=torch.cat([get('data_batch_'+str(i)) for i in range(1,6)])
        test=get('test_batch')[:N]
    labels=np.load(D/'labels.bin',allow_pickle=False).reshape(-1)
    assert len(labels) in (10000,50000)
    assert np.array_equal(labels.reshape(-1,10000)[-1,:N],test[:,0].numpy())
    assert np.array_equal(labels.reshape(-1,10000)[(LEVEL-1)% (len(labels)//10000),:N],test[:,0].numpy())
    imgs={'clean':test[:,1:].reshape(N,3,32,32)}
    for key in KINDS:
        arr=np.fromfile(D/(key+'.bin'),dtype=np.uint8).reshape(N,32,32,3)
        imgs[key]=torch.from_numpy(arr).permute(0,3,1,2).contiguous()
    for k,v in list(imgs.items())[1:]:
        # Detect wrong image ordering, beyond checking class labels.
        assert (v.float()-imgs['clean']).abs().mean() < (v.float()-imgs['clean'].roll(1,0)).abs().mean()
    ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(20261212))[:2048]
    return (train[:,1:].reshape(-1,3,32,32),train[:,0].long()),ids,imgs,test[:,0].long()


def train(net, data, ids):
    opt=torch.optim.Adam([{'params':list(net.conv1.parameters())+list(net.conv2.parameters())+list(net.head.parameters())},
                          {'params':net.front.parameters(),'lr':.005}],lr=.001)
    losses=[]
    for e in range(3):
        net.train()
        total=0.
        order=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(17000+e))]
        for i,sub in enumerate(order.split(64)):
            for bn in (net.conv1[1],net.conv2[1]):
                bn.momentum=max(.1,1/(i+1)) if e==0 else .1
            x,y=batch(data,sub,'cpu')
            opt.zero_grad(set_to_none=True)
            logits,_=net(x)
            loss=F.cross_entropy(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(sub)
        losses.append(total/len(order))
        print(net.front.arm,e+1,losses[-1],flush=True)
    return losses


def run(dataset):
    torch.set_num_threads(2)
    rgb=dataset=='cifar'
    if rgb:
        data,ids,imgs,y=cifar()
    else:
        data,ids,val=fashion.split()
        ids,val=ids[:2048],val[:512]
        imgs=dict(fashion.conditions(data[0][val]))
        y=data[1][val]
    folder=OUT/dataset
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for arm in ARMS:
        net=make(arm,rgb)
        path=folder/(arm+'.pt')
        if not rgb and arm in ('fixed','scale','raw'):
            src=load(Path('runs/cpu/fashion/pilot/17')/arm/'last.pt')['model']
            net.load_state_dict({k.replace('front.','front.filters.0.'):v for k,v in src.items()})
        elif path.exists():
            net.load_state_dict(load(path)['model'])
        else:
            losses=train(net,data,ids)
            save(dict(losses=losses,model=net.state_dict(),ids=ids),path)
        row={'arm':arm}
        for name,images in imgs.items():
            acc,*rates=evaluate(net,(images,y),torch.arange(len(y)),64,'cpu')
            row[name]=acc
            if name=='clean':
                row['fr1'],row['fr2']=rates
        row['mean']=sum(row[k] for k in imgs if k!='clean')/(len(imgs)-1)
        row['scales']=json.dumps([f.scales().detach().tolist() for f in net.front.filters] if arm!='raw' else [])
        print(row,flush=True)
        rows.append(row)
        with open(dataset+'-trial.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['fashion','cifar'])
    run(p.parse_args().dataset)
