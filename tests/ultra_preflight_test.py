import sys,tempfile,os
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'workers'))
import ultra_neural
from types import SimpleNamespace
assert 'torch' not in sys.modules and 'comfy' not in sys.modules
with tempfile.TemporaryDirectory(dir=here) as d:
    try:
        ultra_neural.check_weights(Path(d))
    except FileNotFoundError as ex:
        msg=str(ex)
        for key in ('Qwen3-8B','flux-2-klein','ultratex_flux2.safetensors','ultratex_flux2_decoder.pt','flux2-vae'):
            assert key in msg
        assert 'Reference' in msg
    else:
        raise AssertionError('Expected missing-files error')
root=Path(sys.argv[1])
paths=ultra_neural.check_weights(root)
assert len(paths)==5
gb=SimpleNamespace(plan=SimpleNamespace(sample_size=512))
for bad in (dict(seed=-1),dict(seed=2**63),dict(seed=True),dict(steps=True),dict(steps=0),dict(steps=101),dict(denoise=0),dict(denoise=0.55),dict(keep_masks=True)):
    try:
        ultra_neural.generate_views(root,gb,None,None,**bad)
    except ValueError:
        continue
    raise AssertionError(bad)
assert 'torch' not in sys.modules and 'comfy' not in sys.modules
print('Offline missing-files diagnostics and 9 invalid settings passed before GPU/model imports.')
