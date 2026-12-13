"""Fetch the public MNIST archives; verify bytes before use."""
import hashlib
from pathlib import Path
import time
import requests

BASE = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
FILES = {
    'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
    'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
    't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
    't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c',
    'mnist_c.zip': '4b34b33045869ee6d424616cd3a65da3',
}
DATA = Path('data')


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'md5').hexdigest() == digest


def fetch():
    DATA.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = DATA / name
        if not valid(path, digest):
            part = path.with_suffix('.part')
            for attempt in range(8):
                url = ('https://zenodo.org/records/3239543/files/mnist_c.zip?download=1'
                       if name.endswith('zip') else
                       (BASE if attempt % 2 else 'https://storage.googleapis.com/cvdf-datasets/mnist/') + name)
                try:
                    with requests.get(url, stream=True, timeout=(15, 90)) as r:
                        r.raise_for_status()
                        with part.open('wb') as f:
                            for chunk in r.iter_content(262144):
                                f.write(chunk)
                    if not valid(part, digest):
                        raise ValueError('Invalid checksum for ' + name)
                    part.replace(path)
                    break
                except (requests.RequestException, ValueError):
                    if attempt == 7:
                        raise
                    time.sleep(min(8, 2 ** attempt))
        print('verified', name, flush=True)


if __name__ == '__main__':
    fetch()
