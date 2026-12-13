"""Offline, read only verified archives. Use the seed as the replication unit."""
import csv, hashlib, json, statistics, zipfile
from pathlib import Path
from four_main import KINDS,N

root=Path(__file__).resolve().parent/'runs/four/remote'
arms=('cnn','raw','fixed','scale','dogcnn')
seeds=(17,42,73,101,137)
metrics=[('clean',0)]+[(k,j) for k in KINDS for j in range(1,6)]

def archive(tag):
    p=root/f'four-{tag}.zip'
    if not p.with_suffix('.sha256').exists():
        return None
    if hashlib.sha256(p.read_bytes()).hexdigest()!=p.with_suffix('.sha256').read_text().strip():
        raise ValueError(tag)
    return zipfile.ZipFile(p)

def scores(seed,arm):
    tag=f'{seed}-{arm}'
    ev=archive(tag+'-eval')
    if ev is None:
        return None
    with ev,archive(tag+'-train') as tr:
        for name in ('history.json','best.pt'):
            if tr.read(name)!=ev.read(name):
                raise ValueError((tag,name))
        values=[]
        for k,j in metrics:
            r=json.loads(ev.read(f'{k}-{j}.json'))
            n=r['correct_unseen']
            if (k,j)!=(r['kind'],r['level']) or not 0<=n<=10000-N or not 0<=r['correct_all']-n<=N:
                raise ValueError((tag,k,j))
            values.append(100*n/(10000-N))
        return values

def summarize(v):
    return [v[0],statistics.mean(v[1:]),v[0]-statistics.mean(v[1:]),
            *(statistics.mean(v[j::5]) for j in range(1,6)),
            *(statistics.mean(v[i:i+5]) for i in range(1,76,5))]

def main():
    groups={}
    for s in seeds:
        for a in arms:
            v=scores(s,a)
            if v is not None:
                groups[s,a]=summarize(v)
    names=['clean','mean_corrupt','drop_clean_minus_corrupt',*(f'severity_{j}' for j in range(1,6)),*KINDS]
    with (root/'paired-seeds.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','model',*names])
        for (s,a),row in groups.items():
            w.writerow([s,a,*row])
    contrasts={'raw-cnn':{'raw':1,'cnn':-1},'fixed-raw':{'fixed':1,'raw':-1},
               'scale-fixed':{'scale':1,'fixed':-1},'dogcnn-cnn':{'dogcnn':1,'cnn':-1},
               'fixed-dogcnn':{'fixed':1,'dogcnn':-1},
               'interaction':{'fixed':1,'raw':-1,'dogcnn':-1,'cnn':1}}
    with (root/'paired-contrasts.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['panel','seeds','contrast','metric','mean_pp','sample_sd_pp'])
        for panel,ss in [('original',seeds[:3]),('additional',seeds[3:]),('combined',seeds)]:
            for label,weights in contrasts.items():
                if panel=='original' and 'dogcnn' in weights:
                    continue
                if not all((s,a) in groups for s in ss for a in weights):
                    continue
                for i,key in enumerate(names):
                    ds=[sum(c*groups[s,a][i] for a,c in weights.items()) for s in ss]
                    w.writerow([panel,'/'.join(map(str,ss)),label,key,statistics.mean(ds),statistics.stdev(ds)])
    print('Verified paired evaluation archives:',len(groups),'/ 25')

if __name__=='__main__':
    main()
