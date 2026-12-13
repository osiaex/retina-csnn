"""Recompute chapter 6 contrasts and figures from saved runs. No training."""
import csv, json
from pathlib import Path
from statistics import mean, stdev
root = Path(__file__).resolve().parent
remote = root.parent / 'runs/four/remote'
def load(path):
    with (root/path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
scores = load('comparison-scores.csv')
paired = load(remote/'paired-seeds.csv')
probe = load('../probe.csv')
seeds = [17,42,73,101,137]
def vals(rows, key, **filters):
    rows = sorted([r for r in rows if all(r[k]==str(v) for k,v in filters.items())],key=lambda r:int(r['seed']))
    assert [int(r['seed']) for r in rows] == seeds
    return [float(r[key]) for r in rows]
def sub(a,b):
    return [x-y for x,y in zip(a,b)]
def stats(v):
    return f'{mean(v):.2f} ± {stdev(v):.2f}'
def get(p,m,k):
    return vals(scores,k,phase=p,model=m)
models = ['fixed','res','vit']
kinds = list(scores[0])[-15:]
for p in (15,45):
    for m in models:
        print(p,m,*[stats(get(p,m,k)) for k in ('clean_pct','corrupt_pct')])
        assert all(abs(a-b)<1e-7 for a,b in zip(get(p,m,'corrupt_pct'),map(mean,zip(*(get(p,m,k) for k in kinds)))))
    for m in models[1:]:
        def diff(k):
            return sub(get(p,'fixed',k),get(p,m,k))
        a,b = map(mean,[diff('clean_pct'),diff('corrupt_pct')])
        print(m,stats(diff('corrupt_pct')),[round(x,2) for x in diff('corrupt_pct')],round(100*a/(a-b),3) if a*b<0 else 'no crossover',[round(mean(diff('level_'+str(i))),2) for i in range(1,6)])
        print('wins',sum(mean(diff(k))>0 for k in kinds),'without glass',(15*b-mean(diff('glass_blur')))/14)
        if p==15:
            print([(k,round(mean(diff(k)),2)) for k in kinds])
for metric in ['clean','mean_corrupt']:
    a,b,c,d,e = [vals(paired,metric,model=m) for m in ('cnn','raw','dogcnn','fixed','scale')]
    assert d == get(15,'fixed','clean_pct' if metric=='clean' else 'corrupt_pct')
    print(metric,*map(stats,[a,b,c,d,e]))
    for name,v in zip(['CA','DB','BA','DC','interaction','ED'],[sub(c,a),sub(d,b),sub(b,a),sub(d,c),sub(sub(d,b),sub(c,a)),sub(e,d)]):
        print(name,stats(v),[round(x,2) for x in v])
for seed in seeds:
    history=json.loads((remote/f'{seed}-scale.json').read_text())
    best=max(history,key=lambda r:r['val'])
    print(seed,best['epoch'],*best['scales'])
for m in ('fixed','scale'):
    for a in ('native','0.46','0.7','1.0'):
        v=[vals(probe,k,arm=m,sigma_center=a) for k in ('clean_pct','noisy_pct','flip_pct','first_layer_noisy_rate')]
        print(m,a,*[round(mean(x)*(100 if j==3 else 1),2) for j,x in enumerate(v)])
        if a=='native': native=v
        if m=='fixed' and a=='1.0': assert v==native

# All coordinates are in a common 1000-unit view box.
teal,blue,ink,grid='#007568','#39589b','#18374b','#d9e3e8'
def start(title,height):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}" role="img"><title>{title}</title>',
            '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>',
            '<rect width="100%" height="100%" fill="white"/>']
def label(x,y,t,color=ink,anchor='middle',size=19):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}">{t}</text>')
def line(x,y,X,Y,c=grid,w=1.4,dash=''):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{c}" stroke-width="{w}" {dash}/>')
def point(x,y,j):
    svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{teal}"/>' if not j else f'<rect x="{x-5}" y="{y-5}" width="10" height="10" fill="{blue}"/>')
def save(name):
    (root/name).write_text('\n'.join(svg+['</svg>']),encoding='utf-8')
def legend():
    for i,(name,c) in enumerate([('相对残差 CNN',teal),('相对小型 ViT',blue)]):
        x=610+i*195
        point(x,30,i)
        label(x+15,37,name,c,'start')
def delta(m,k):
    return mean(sub(get(15,'fixed',k),get(15,m,k)))
svg=start('各档干扰下 Retina-CSNN 与两个基线的准确率差',410)
legend()
label(38,37,'准确率差（百分点）',anchor='start')
for a in range(0,13,3):
    y=340-21*a
    line(92,y,955,y)
    label(75,y+6,a,anchor='end')
for j,m in enumerate(models[1:]):
    c=[teal,blue][j]
    for i in range(1,6):
        x=140+190*(i-1)
        d=delta(m,f'level_{i}')
        y=340-21*d
        if i>1: line(x-190,prev,x,y,c,3.5)
        point(x,y,j)
        label(x,y+(-15 if (j==0)==(i>=4) else 28),f'{d:.2f}',c)
        if not j: label(x,383,f'第 {i} 档')
        prev=y
save('severity-gap.svg')
svg=start('15 类干扰下 Retina-CSNN 的配对准确率差',678)
legend()
label(30,37,'准确率差（百分点）',anchor='start')
names='高斯噪声 散粒噪声 脉冲噪声 失焦模糊 毛玻璃模糊 运动模糊 缩放模糊 雪 霜 雾 亮度变化 对比度变化 弹性形变 像素化 JPEG压缩'.split()
for a in range(-10,31,5):
    x=325+15*a
    line(x,92,x,655,ink if not a else grid)
    label(x,79,a)
label(850,79,'CNN',teal)
label(944,79,'ViT',blue)
for i,(k,n) in enumerate(zip(kinds,names)):
    y=113+i*37
    label(142,y+6,n,anchor='end')
    line(175,y+18,978,y+18,grid,0.8)
    for j,m in enumerate(models[1:]):
        v=delta(m,k)
        c=[teal,blue][j]
        Y=y-6+12*j
        line(325,Y,325+15*v,Y,c,2.5)
        point(325+15*v,Y,j)
        label(850+94*j,y+6,f'{v:+.2f}',c)
save('category-gap.svg')
