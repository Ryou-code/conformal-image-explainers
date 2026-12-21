"""PyTorch inference for the fixed MCG-NJU VideoMAE-Base SSv2 configuration.
Implements the parameter layout documented in Hugging Face Transformers v4.40.0.
"""
from pathlib import Path
import json, os, shutil, subprocess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prepare import WEIGHT_SHA, sha
from core import DEFAULT_SPATIAL_BLOCK_SIZE, FRAME_SIZE, GRID_SIDES, SPATIAL_BLOCK_SIZES, TIME_BINS

def ffmpeg_executable():
    configured = os.getenv('FFMPEG')
    if configured:
        resolved = shutil.which(configured)
        if resolved is None:
            raise FileNotFoundError(f'FFMPEG does not point to an executable: {configured}')
        return resolved
    system_ffmpeg = shutil.which('ffmpeg')
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise FileNotFoundError('Install FFmpeg or imageio-ffmpeg, or set FFMPEG') from error

def decode(path):
    exe=ffmpeg_executable()
    args=[exe,'-nostdin','-loglevel','error','-xerror','-i',str(Path(path).resolve()),
          '-map','0:v:0','-an','-sn','-vf','scale=224:224:force_original_aspect_ratio=increase:flags=bilinear,crop=224:224',
          '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    raw=subprocess.check_output(args)
    frames=np.frombuffer(raw,np.uint8).reshape(-1,224,224,3)
    if len(frames)<2: raise ValueError('No usable video frames')
    return frames[np.linspace(0,len(frames)-1,16).round().astype(int)]

def normalize(rgb):
    x=torch.from_numpy(rgb.copy()).permute(0,3,1,2).float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layernorm_before=nn.LayerNorm(768,eps=1e-12)
        self.layernorm_after=nn.LayerNorm(768,eps=1e-12)
        self.attention=nn.Module()
        att=self.attention.attention=nn.Module()
        for k in ['query','key','value']: setattr(att,k,nn.Linear(768,768,bias=False))
        att.q_bias=nn.Parameter(torch.zeros(768))
        att.v_bias=nn.Parameter(torch.zeros(768))
        self.attention.output=nn.Module()
        self.attention.output.dense=nn.Linear(768,768)
        self.intermediate=nn.Module()
        self.intermediate.dense=nn.Linear(768,3072)
        self.output=nn.Module()
        self.output.dense=nn.Linear(3072,768)

    def forward(self,x):
        b,n,_=x.shape
        h=self.layernorm_before(x)
        a=self.attention.attention
        def heads(layer,bias=None):
            return F.linear(h,layer.weight,bias).reshape(b,n,12,64).transpose(1,2)
        z=F.scaled_dot_product_attention(heads(a.query,a.q_bias),heads(a.key),heads(a.value,a.v_bias))
        x=x+self.attention.output.dense(z.transpose(1,2).reshape(b,n,768))
        return x+self.output.dense(F.gelu(self.intermediate.dense(self.layernorm_after(x))))

class VideoMAE(nn.Module):
    def __init__(self):
        super().__init__()
        v=self.videomae=nn.Module()
        v.embeddings=nn.Module()
        v.embeddings.patch_embeddings=nn.Module()
        v.embeddings.patch_embeddings.projection=nn.Conv3d(3,768,(2,16,16),stride=(2,16,16))
        v.encoder=nn.Module()
        v.encoder.layer=nn.ModuleList([Block() for _ in range(12)])
        self.fc_norm=nn.LayerNorm(768)
        self.classifier=nn.Linear(768,174)
        phase=np.arange(1568)[:,None]/10000.**(np.arange(384)/384.)
        pos=np.stack([np.sin(phase),np.cos(phase)],-1).reshape(1,1568,768)
        self.register_buffer('pos',torch.tensor(pos,dtype=torch.float),persistent=False)

    def forward(self,x):
        if x.shape[1:]!=(16,3,224,224): raise ValueError('Expected B x 16 x 3 x 224 x 224')
        v=self.videomae
        h=v.embeddings.patch_embeddings.projection(x.transpose(1,2)).flatten(2).transpose(1,2)
        h=h+self.pos
        for layer in v.encoder.layer: h=layer(h)
        return self.classifier(self.fc_norm(h.mean(1)))

def pretrained(path,device):
    if sha(path)!=WEIGHT_SHA: raise ValueError('Expected official MCG-NJU SSv2 weights. Check download SHA256.')
    model=VideoMAE()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.requires_grad_(False).eval().to(device)

def attribute(model,x,spatial_block_size=DEFAULT_SPATIAL_BLOCK_SIZE):
    if spatial_block_size not in (1, *SPATIAL_BLOCK_SIZES):
        raise ValueError('Spatial blocks must be 1, 16, or 32 pixels wide')
    side=FRAME_SIZE//spatial_block_size
    x=x.detach().requires_grad_(True)
    logits=model(x[None])[0]
    y=int(logits.argmax())
    grad,=torch.autograd.grad(logits[y],x)
    a=(grad*x).detach().abs().reshape(TIME_BINS,2,3,side,spatial_block_size,side,spatial_block_size).sum((1,2,4,6))
    if not torch.isfinite(a).all() or not torch.isfinite(logits).all(): raise ValueError('Invalid gradient or prediction')
    return y,a.cpu().numpy(),float(logits.detach().softmax(-1)[y])

def expand(m,device):
    mask=torch.as_tensor(m,device=device)
    if (mask.ndim!=4 or mask.shape[1]!=TIME_BINS or mask.shape[2]!=mask.shape[3]
            or mask.shape[2] not in (*GRID_SIDES, FRAME_SIZE)):
        raise ValueError('Expected 8 x 7 x 7, 8 x 14 x 14, or 8 x 224 x 224 masks')
    block_size=FRAME_SIZE//mask.shape[2]
    mask=mask.repeat_interleave(2,1)
    if block_size>1:
        mask=mask.repeat_interleave(block_size,2).repeat_interleave(block_size,3)
    return mask.unsqueeze(2)

@torch.no_grad()
def predict(model,x,ms,batch=1,reverse=False):
    out=[]
    for i in range(0,len(ms),batch):
        y=x[None]*expand(ms[i:i+batch],x.device)
        logits=model(y.flip(1) if reverse else y)
        if not torch.isfinite(logits).all(): raise ValueError('Invalid logits')
        out.extend(logits.argmax(-1).tolist())
    return out
