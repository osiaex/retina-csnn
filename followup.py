"""Additional paired replications and the fixed DoG + ReLU control."""
import sys
from pathlib import Path
import torch
import four_main as base

make_original = base.model

def make(arm, seed):
    if arm == 'dogcnn':
        net = make_original('fixed', seed)
        net.cnn = True
        return net
    return make_original(arm, seed)

if __name__ == '__main__':
    arm, seed, mode = sys.argv[1:]
    seed = int(seed)
    assert arm in (*base.ARMS,'dogcnn') and mode in ('train','eval')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    base.ensure(base.TRAIN,base.BIN,base.MD5,True)
    base.model = make
    if arm == 'dogcnn':
        base.FILES += ('followup.py',)
    cfg = base.manifest(arm,seed,False)
    folder = Path('runs/four/full')/str(seed)/arm
    if mode == 'eval':
        base.assess(folder,cfg,'cuda',True)
    else:
        data = base.dataset()
        base.train(data,base.split(data[1]),folder,cfg,'cuda')
