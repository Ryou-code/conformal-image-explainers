"""Optional numerical comparison with the original Transformers implementation."""
import argparse
from pathlib import Path
import torch
from transformers import VideoMAEConfig,VideoMAEForVideoClassification
from video import pretrained,normalize,decode
p=argparse.ArgumentParser()
p.add_argument('clip',type=Path)
p.add_argument('--config',type=Path,default=Path('config.json'))
p.add_argument('--weights',type=Path,default=Path('pytorch_model.bin'))
a=p.parse_args()
net=pretrained(a.weights,'cpu')
ref=VideoMAEForVideoClassification(VideoMAEConfig.from_json_file(str(a.config))).requires_grad_(False).eval()
ref.load_state_dict(net.state_dict(),strict=True)
x=normalize(decode(a.clip))[None].requires_grad_(True)
ours=net(x)
official=ref(pixel_values=x).logits
idx=official.argmax().item()
if ours.argmax().item()!=idx: raise ValueError('Predicted class differs')
torch.testing.assert_close(ours,official,atol=3e-4,rtol=3e-4)
grad1,=torch.autograd.grad(ours[0,idx],x)
grad2,=torch.autograd.grad(official[0,idx],x)
cos=float(torch.nn.functional.cosine_similarity(grad1.flatten(),grad2.flatten(),dim=0))
if not cos>.999: raise ValueError(f'Gradient check failed {cos}')
print('Class',idx,'max absolute logit error',float((ours-official).detach().abs().max()),'gradient cosine',cos)
