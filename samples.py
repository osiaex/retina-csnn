import gzip
import io
import zipfile
import numpy as np
import torch
from fetch_data import DATA, FILES, valid

NOISE = "shot_noise impulse_noise glass_blur motion_blur shear scale rotate brightness translate stripe fog spatter dotted_line zigzag canny_edges".split()


def clean(prefix, directory=DATA, checksums=FILES):
    def read(suffix, offset):
        name = prefix + '-' + suffix + '-ubyte.gz'
        if not valid(directory/name, checksums[name]):
            raise ValueError('missing or corrupt ' + name)
        with gzip.open(directory/name) as f:
            return torch.from_numpy(np.frombuffer(f.read()[offset:], dtype=np.uint8).copy())
    n = 60000 if prefix == 'train' else 10000
    return read('images-idx3',16).reshape(n,1,28,28), read('labels-idx1',8).long().reshape(n)


def split(directory=DATA, checksums=FILES):
    x,y = clean('train',directory,checksums)
    g = torch.Generator().manual_seed(20261212)
    groups = []
    for c in range(10):
        ids = torch.where(y == c)[0]
        groups.append(ids[torch.randperm(len(ids),generator=g)])
    def mix(ids):
        flat = torch.cat(ids)
        return flat[torch.randperm(len(flat),generator=g)]
    return (x,y), mix([idx[500:] for idx in groups]), mix([idx[:500] for idx in groups])


def tests():
    x,y = clean('t10k')
    path = DATA/'mnist_c.zip'
    if not valid(path, FILES[path.name]):
        raise ValueError('missing or corrupt MNIST-C')
    yield 'clean', (x,y)
    with zipfile.ZipFile(path) as z:
        for name in ['identity'] + NOISE:
            def get(kind):
                key = f'mnist_c/{name}/test_{kind}.npy'
                return np.load(io.BytesIO(z.read(key)),allow_pickle=False)
            a,b = get('images'), get('labels')
            if a.dtype != np.uint8 or a.shape != (10000,28,28,1) or not np.array_equal(b.reshape(-1),y.numpy()):
                raise ValueError('shape or label mismatch: '+name)
            images = torch.from_numpy(a).permute(0,3,1,2)
            if name == 'identity':
                if not torch.equal(images,x):
                    raise ValueError('identity does not match MNIST')
            else:
                yield name, (images,y)
