"""Range downloader for CIFAR-10 and a fixed exploratory CIFAR-10-C subset."""
import concurrent.futures as cf
import hashlib
import io
from pathlib import Path
import tarfile
import time
import requests

D=Path('data/cv')
BIN='https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz'
C='https://zenodo.org/api/records/2535967/files/CIFAR-10-C.tar/content'
SIZE=170052171
CTOTAL=2918471680
MD5='c32a1d4ab5d03f1284b67883e8d87530'
N=512
LEVEL=3
KINDS=('gaussian_noise','defocus_blur','brightness')


def block(url, start, size):
    total=SIZE if url==BIN else CTOTAL
    path=D/f'{total}-{start}-{size}.part'
    if path.exists() and path.stat().st_size==size:
        return path.read_bytes()
    end=start+size-1
    for i in range(10):
        try:
            uri=url
            if url==C and i%2:
                uri='https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1'
            r=requests.get(uri,headers={'Range':f'bytes={start}-{end}'},timeout=(10,45))
            if r.status_code==206 and r.headers.get('Content-Range')==f'bytes {start}-{end}/{total}' and len(r.content)==size:
                path.write_bytes(r.content)
                return r.content
        except requests.RequestException:
            pass
        time.sleep(min(i+1,6))
    raise IOError((start,size))


def binary():
    target=D/'cifar-10-binary.tar.gz'
    if not target.exists():
        step=4194304
        tmp=D/'binary.part'
        with cf.ThreadPoolExecutor(4) as pool, tmp.open('wb') as f:
            for part in pool.map(lambda k:block(BIN,k,min(SIZE-k,step)),range(0,SIZE,step)):
                f.write(part)
                print(f.tell(), flush=True)
        if hashlib.md5(tmp.read_bytes()).hexdigest()!=MD5:
            raise ValueError('bad CIFAR checksum')
        tmp.replace(target)
    if hashlib.md5(target.read_bytes()).hexdigest()!=MD5:
        raise ValueError('bad CIFAR checksum')
    print('verified CIFAR-10',flush=True)


def subset():
    offset=0
    todo=set(KINDS+('labels',))
    while todo and offset+512<CTOTAL:
        buf=block(C,offset,1024)
        member=tarfile.TarInfo.frombuf(buf[:512],'utf8','strict')
        key=Path(member.name).stem
        print(key,member.size,flush=True)
        if key in todo:
            if key=='labels':
                data=block(C,offset+512,member.size)
            else:
                header=buf[512:]
                if header[:8]!=b'\x93NUMPY\x01\x00':
                    raise ValueError(header[:8])
                length=10+int.from_bytes(header[8:10],'little')
                import ast
                spec=ast.literal_eval(header[10:length].decode('latin1').strip())
                if spec!={'descr':'|u1','fortran_order':False,'shape':(50000,32,32,3)}:
                    raise ValueError(spec)
                data=block(C,offset+512+length+3072*10000*(LEVEL-1),3072*N)
            (D/(key+'.bin')).write_bytes(data)
            todo.remove(key)
        offset+=512+512*((member.size+511)//512)
    if todo:
        raise ValueError(todo)
    print('verified range lengths and headers')


def main():
    D.mkdir(exist_ok=True,parents=True)
    with cf.ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(fn) for fn in (subset,binary)]
        for job in jobs:
            job.result()
