"""Architecture check only. Does NOT load any pretrained parameters."""
import resource,sys,time,platform
import numpy as np, torch
from video import VideoMAE,attribute,predict,normalize,decode
from prepare import dump
from core import masks
torch.manual_seed(2026)
model=VideoMAE().requires_grad_(False).eval()
x=normalize(decode(sys.argv[1]))
t=time.perf_counter()
y,w,_=attribute(model,x)
g=time.perf_counter()-t
ms=np.concatenate([masks(w,k,[10]) for k in 'ABCD']+[masks(w,'D',[20])])
t=time.perf_counter()
p=predict(model,x,ms)
f=(time.perf_counter()-t)/len(ms)
assert y==p[-1] and np.isfinite(w).all() and w.sum()>0
info=dict(mode='Random initialization. Architecture, timing and gradient check only. No SSv2 inference.',
          params=sum(p.numel() for p in model.parameters()),threads=torch.get_num_threads(),device='cpu',
          arch=platform.machine(),torch=torch.__version__,input=list(x.shape),weights_shape=list(w.shape),
          peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
          attribution_s=g,forward_s=f,masked_forwards=len(ms),full_input_matches=True)
print(info)
dump(sys.argv[2],info)
