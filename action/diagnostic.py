"""No SSv2 data or learned weights. Deterministic direction fixture for integration tests."""
import argparse,subprocess
from pathlib import Path
import numpy as np
import torch
from experiment import observe,summarize
from video import decode,ffmpeg_executable,normalize,VideoMAE
from prepare import dump

class Direction(torch.nn.Module):
    # Difference of early and late horizontal red intensity moments.
    def forward(self,x):
        red=torch.relu(x[:,:,0]-.25)
        pos=torch.linspace(-1,1,x.size(-1),device=x.device)
        t=torch.linspace(-1,1,x.size(1),device=x.device)
        moments=(red*pos).mean((-1,-2))
        direction=((moments[:,8:]-moments[:,:8].flip(1))*t[8:]).sum(1)
        return torch.stack([-direction,direction],1)

def sequence(i):
    rng=np.random.default_rng(142+i)
    frames=np.full((24,224,256,3),[28,40,58],dtype=np.uint8)
    row=rng.integers(40,178)
    width=rng.integers(12,22)
    shift=rng.integers(-24,24)
    for j,x in enumerate(np.linspace(47,208,24).astype(int)):
        y=int(row+shift*(j/23-.5))
        frames[j,y-width:y+width,x-width:x+width]=[236,154,52]
    return np.ascontiguousarray(frames if i%2 else frames[::-1])

def run(folder,stress=False):
    folder.mkdir(parents=True,exist_ok=True)
    exe=ffmpeg_executable()
    torch.manual_seed(2026)
    rows=[]
    model=VideoMAE().eval().requires_grad_(False) if stress else Direction().eval()
    tag='random_architecture' if stress else 'known_motion'
    loc=folder/tag
    loc.mkdir(exist_ok=True)
    for i in range(12):
        file=folder/f'fixture{i:02}.webm'
        if not file.exists():
            subprocess.run([exe,'-loglevel','error','-f','rawvideo','-s','256x224','-pix_fmt','rgb24','-r','12','-i','-',
                            '-vcodec','libvpx-vp9','-pix_fmt','yuv420p','-deadline','realtime','-cpu-used','6',str(file)],
                            input=sequence(i).tobytes(),check=True)
        rgb=decode(file)
        x=normalize(rgb)
        row={'id':str(i),'label':i%2,'reverse':1-i%2}
        rec,w,choices=observe(model,x,row,'pilot',batch=1)
        if not stress:
            assert rec['both_correct']
            still=x[7:8].expand_as(x)
            assert torch.equal(model(still[None]),model(still.flip(0)[None]))
        if not stress:
            np.savez_compressed(loc/f'{i}.npz',weights=w,**choices)
            dump(loc/f'{i}.json',rec)
        rows.append(rec)
        print(tag,i+1,round(rec['elapsed_s'],3),flush=True)
    info=dict(kind=tag,n=len(rows),description='12 synthetic moving squares. Timing and logic checks only. No SSv2 samples.',
              seconds=sum(r['elapsed_s'] for r in rows),torch_seed=2026)
    if not stress:
        info['checks']=summarize(rows,'pilot')
    else:
        info['masked_forwards']=12*14
        info['elapsed_per_clip']=[r['elapsed_s'] for r in rows]
    dump(loc/'info.json',info)
    print(info)
if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--stress', action='store_true', help='Run the randomly initialized VideoMAE instead')
    args = parser.parse_args()
    run(args.folder, args.stress)
