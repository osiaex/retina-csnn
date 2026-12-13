"""Fashion-MNIST, separate files and controlled corruptions."""
import time
import requests
from fetch_data import DATA, valid

ROOT = DATA/'fashion'
DIGESTS = {
    'train-images-idx3-ubyte.gz':'8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz':'25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz':'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz':'bb300cfdad3c16e7a12a480ee83cd310'
}
URLS = ['https://storage.googleapis.com/tensorflow/tf-keras-datasets/',
        'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']


def fetch(train_only=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    for name, md5 in DIGESTS.items():
        if train_only and name.startswith('t10k'):
            continue
        dest = ROOT/name
        if not valid(dest,md5):
            for i in range(8):
                try:
                    r = requests.get(URLS[i%2]+name, timeout=(10,45))
                    r.raise_for_status()
                    tmp = dest.with_suffix('.part')
                    tmp.write_bytes(r.content)
                    if not valid(tmp,md5):
                        raise ValueError(name)
                    tmp.replace(dest)
                    break
                except (requests.RequestException,ValueError):
                    if i==7:
                        raise
                    time.sleep(2)
        print('verified',name,flush=True)


NOISE = ['noise_08','noise_16','blur_08','blur_16','dark_70','dark_40']


def split():
    import samples
    return samples.split(ROOT,DIGESTS)


def conditions(x):
    """Paired perturbations on [0,1], then round to uint8."""
    import torch
    import torch.nn.functional as F
    u = x.float()/255
    eps = torch.randn(u.shape,generator=torch.Generator().manual_seed(1042))
    def quant(a):
        return (a.clamp(0,1)*255).round().byte()
    yield 'clean', x
    for sigma in (.08,.16):
        yield f'noise_{round(100*sigma):02d}',quant(u+sigma*eps)
    for sigma in (.8,1.6):
        k = (-torch.arange(-5,6).float().square()/(2*sigma**2)).softmax(0)
        v = F.conv2d(F.pad(u,(5,5,0,0),mode='reflect'),k.view(1,1,1,-1))
        v = F.conv2d(F.pad(v,(0,0,5,5),mode='reflect'),k.view(1,1,-1,1))
        yield f'blur_{round(10*sigma):02d}',quant(v)
    yield 'dark_70', quant(u*.7)
    yield 'dark_40', quant(u*.4)


def tests():
    import samples
    x,y = samples.clean('t10k',ROOT,DIGESTS)
    for name,images in conditions(x):
        yield name,(images,y)


if __name__=='__main__':
    fetch()
