"""Grayscale DoG and matched CNN / recurrent spiking backbones."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class Retina(nn.Module):
    def __init__(self, learn=False, scales=(1., 2.), mode='dog'):
        super().__init__()
        self.mode = mode
        a, b = scales
        if not .45 < a < 1.8 or not a + .15 < b < 3.0:
            raise ValueError(scales)
        self.raw = nn.Parameter(torch.logit(torch.tensor(
            [(a-.45)/1.35, (b-a-.15)/(2.85-a)])), requires_grad=learn)
        self.register_buffer('r2', torch.arange(-6, 7).float().square())
        if mode == 'free':
            self.weight = nn.Parameter(self.kernel().detach().clone())
        self.register_buffer('gain', torch.ones(()))

    def scales(self):
        p, q = self.raw.sigmoid()
        a = .45 + 1.35*p
        return torch.stack((a, a+.15+(2.85-a)*q))

    def kernel(self):
        h = (-self.r2 / (2*self.scales()[:, None].square())).softmax(1)
        g = h[:, :, None] * h[:, None, :]
        return (g[0]-g[1])[None, None]

    def forward(self, x):
        if self.mode == 'raw':
            return x.repeat(1,2,1,1) / math.sqrt(2)
        k = self.weight if self.mode == 'free' else self.kernel()
        z = F.conv2d(F.pad(x, (6,)*4, mode='reflect'), k) * self.gain
        return torch.cat((z, -z), 1).relu()


class Net(nn.Module):
    def __init__(self, arm, steps=4, scales=(1., 2.)):
        super().__init__()
        self.steps = steps
        self.cnn = arm in ('cnn', 'cnn_fixed')
        self.front = Retina(arm in ('cnn','scale','joint'), scales, arm)
        self.conv1 = nn.Sequential(nn.Conv2d(2, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64))
        self.head = nn.Linear(64*7*7, 10)
        self.w = nn.Parameter(torch.zeros(2), requires_grad=arm in ('tau','joint'))

    def activate(self, x, layer):
        if self.cnn:
            return F.relu(x)
        v = torch.zeros_like(x[0])
        alpha = self.w[layer].sigmoid()
        spikes = []
        for current in x.unbind(0):
            v = v + alpha*(current-v)
            hard = (v >= 1).to(x.dtype)
            # Hard forward, arctan surrogate derivative; detach the reset gate.
            soft = torch.atan(math.pi*(v-1))/math.pi
            spikes.append(hard + (soft-soft.detach()))
            v = v*(1-hard)
        return torch.stack(spikes)

    def forward(self, images):
        x = self.conv1(self.front(images))
        if not self.cnn:
            x = x.unsqueeze(0).expand(self.steps,-1,-1,-1,-1)
        a = self.activate(x, 0)
        y = self.conv2(F.avg_pool2d(a if self.cnn else a.flatten(0,1), 2))
        b = self.activate(y if self.cnn else y.unflatten(0,(self.steps,-1)), 1)
        features = b if self.cnn else b.mean(0)
        logits = self.head(F.avg_pool2d(features,2).flatten(1))
        return logits, torch.stack((a.detach().mean(), b.detach().mean()))
