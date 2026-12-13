"""CPU parameter audit for proposed baselines. No training or data access."""
import torch
from torch import nn
from followup import make

def conv(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.BatchNorm2d(b))

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        stride=1 if a==b else 2
        self.body=nn.Sequential(conv(a,b,3,stride),nn.ReLU(),conv(b,b))
        self.skip=nn.Identity() if a==b else conv(a,b,1,2)
    def forward(self,x):
        return (self.body(x)+self.skip(x)).relu()

def residual():
    layers=[conv(3,8),nn.ReLU()]
    a=8
    for b in (8,15,30):
        for _ in range(3):
            layers.append(Block(a,b))
            a=b
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(a,10))

class SmallViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Conv2d(3,40,4,4)
        self.pos=nn.Parameter(torch.randn(1,65,40)*.02)
        self.cls=nn.Parameter(torch.zeros(1,1,40))
        self.blocks=nn.Sequential(*(nn.TransformerEncoderLayer(40,4,90,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(4)))
        self.head=nn.Sequential(nn.LayerNorm(40),nn.Linear(40,10))
    def forward(self,x):
        tokens=self.patch(x).flatten(2).transpose(1,2)
        h=self.blocks(torch.cat([self.cls.expand(x.size(0),-1,-1),tokens],1)+self.pos)
        return self.head(h[:,0])

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(17)
    nets={a:make(a,17) for a in ('fixed','scale','cnn','dogcnn','raw')}
    nets.update(residual=residual(),vit=SmallViT())
    with torch.inference_mode():
        for name,net in nets.items():
            n=sum(p.numel() for p in net.parameters() if p.requires_grad)
            y=net.eval()(torch.rand(2,3,32,32))
            if isinstance(y,tuple):y=y[0]
            assert y.shape==(2,10) and torch.isfinite(y).all()
            print(name,n,sum(p.numel() for p in net.parameters()),round(100*(n/61322-1),3))

