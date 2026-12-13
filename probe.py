"""Exploratory intervention on frozen networks, CPU only. No BN recalibration."""
import csv,io
import torch
from four_main import model, dataset, manifest
from model_c import Retina
from paired_results import archive, seeds

@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    x,y=dataset(True)
    rng=torch.Generator().manual_seed(20261213)
    ids=512+torch.randperm(len(y)-512,generator=rng)[:1024]
    x,y=x[ids].float()/255,y[ids]
    noisy=(x+0.1*torch.randn(x.shape,generator=rng)).clamp(0,1)
    with open('probe-retrained.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','arm','sigma_center','sigma_surround','clean_pct','noisy_pct','flip_pct','first_layer_noisy_rate'])
        for s in seeds:
            for arm in ('fixed','scale'):
                state=torch.load(f'runs/four/full/{s}/{arm}/best.pt',map_location='cpu',weights_only=True)
                assert state['config']==manifest(arm,s,False)
                net=model(arm,s).eval()
                net.load_state_dict(state['model'])
                layer=net.front.filters[0]
                original=layer.raw.clone()
                a,b=layer.scales().tolist()
                for center in [None,.46,.7,1.]:
                    layer.raw.copy_(original if center is None else Retina(scales=(center,b)).raw)
                    assert abs(layer.scales()[1].item()-b)<1e-5
                    outputs=[net(t) for t in torch.cat((x,noisy)).split(64)]
                    pred=torch.cat([r[0] for r in outputs])
                    assert torch.isfinite(pred).all()
                    u,v=pred.argmax(1).chunk(2)
                    rate=torch.stack([r[1] for r in outputs[len(outputs)//2:]])[:,0].mean().item()
                    w.writerow([s,arm,center or 'native',b,*[100*r.float().mean().item() for r in (u==y,v==y,u!=v)],rate])
                    if center is None: baseline=pred
                    if center==1 and arm=='fixed': assert torch.equal(pred,baseline)
                f.flush()
                print('verified',s,arm,flush=True)

if __name__=='__main__':
    run()
