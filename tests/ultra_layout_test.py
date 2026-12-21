"""CPU verification of the fixed six-tile output layout and inactive diagonal tiles."""
from pathlib import Path
import sys,os,tempfile
from types import SimpleNamespace
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'workers'))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
assets=Path(sys.argv[1])
sys.path.append(str(assets.parent / 'python_embeded/Lib/site-packages'))
from studio_ultra import core
from ultra_neural import _decode
import torch
import numpy as np

class Stub:
    def decode(self,x):
        assert torch.std(x) < 1e-5
        return torch.ones((1,32,32,3))*x.mean()

library=core(assets)
contracts=library('contracts')
rt=library('runtime')
layout=library('geometry').GRID_ORDER
with tempfile.TemporaryDirectory(dir=here) as tmp:
    policy=contracts.RuntimePolicy(tmp)
    store=rt.Store(policy)
    masks=(store.put(np.ones((32,32),dtype=bool)),)*6
    bg=store.put(np.zeros((1,128,2,2),np.float32))
    indices=store.put(np.arange(24,dtype=np.int64))
    expected=np.arange(6,dtype=np.float32)/5
    grid=np.repeat(np.repeat(expected[np.asarray(layout)],2,axis=0),2,axis=1)
    packed=torch.from_numpy(grid.reshape(1,-1,1)).expand(1,-1,128)
    for active in [tuple(range(6)),(0,1,2,3)]:
        plan=contracts.ViewPlan('mesh',32,32,(),'rig',(),active_indices=active)
        gb=contracts.GBuffer(plan, (), (), masks)
        pack=SimpleNamespace(conditions=SimpleNamespace(gbuffer=gb,background=bg),foreground_indices=indices)
        views=_decode(library,Stub(),pack,packed,policy,len(active)==4).sets[0]
        assert views.guided==(len(active)==4)
        for i in range(6):
            assert np.all(views.images[i].read()==(51*i if i in active else 255))
            assert np.all(views.masks[i].read()==(i in active))
from ultra_flux import Klein


class Weights:
    reads = 0

    def get(self, name, rows):
        assert name.endswith(".weight")
        self.reads += 1
        tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        return tensor if rows is None else tensor[rows].clone()


# Simulate a GPU cache with room for exactly two partial projections.
# A repeated projection must not evict a latched one or use a different slice.
model = Klein.__new__(Klein)
model.base, model.pairs, model.cached, model.cache_bytes = Weights(), {}, {}, 64
first = model._weight("linear1", slice(0, 2))
second = model._weight("linear1", slice(2, 4))
assert not torch.equal(first, second) and model.cache_bytes == 0 and model.base.reads == 2
assert model._weight("linear1", slice(0, 2)) is first
assert model._weight("linear1", slice(2, 4)) is second
assert model._weight("linear1") is not model._weight("linear1")
assert model.base.reads == 4 and len(model.cached) == 2
assert 'comfy' not in sys.modules and not torch.cuda.is_initialized()
print('PASS bounded weight cache, distinct slices and streaming when full')
print('PASS: six canonical cameras, four active guided cameras, blank tiles, mask indexing and colors')
