"""Shared inference and calibration routines. Every model gets a B,T,C,H,W tensor."""
import argparse,csv,json,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from prepare import sha,dump,table,PAIRS,WEIGHT_SHA
from video import decode,ffmpeg_executable,normalize,pretrained,predict,attribute
from core import masks,score,geometry,calibrate,evaluate,GROUPS,DEFAULT_SPATIAL_BLOCK_SIZE,SPATIAL_BLOCK_SIZES

def load_csv(path):
    with open(path,newline='') as f: return list(csv.DictReader(f))

def rows_at(folder,stage):
    protocol=json.loads((folder/'protocol.json').read_text())
    if sha(folder/'split.csv')!=protocol['split_sha256']: raise ValueError('Changed split')
    rows=load_csv(folder/'split.csv')
    if Counter(r['split'] for r in rows)!=dict(dev=60,cal=200,test=240): raise ValueError('Bad split')
    for name in ('id','source'):
        if len(set(r[name] for r in rows))!=500: raise ValueError('Duplicate '+name)
    for r in rows:
        if not r['id'].isdigit() or PAIRS[int(r['label'])]!=int(r['reverse']): raise ValueError(r)
    if stage=='pilot':
        pilot=load_csv(folder/'dev12.csv')
        if len(set(r['id'] for r in pilot))!=12 or not all(r in rows and r['split']=='dev' for r in pilot):
            raise ValueError('Pilot must be part of development')
        return pilot
    return [r for r in rows if r['split']==stage]

def observe(model,x,row,stage,qs=None,batch=1,natural=False,spatial_block_size=DEFAULT_SPATIAL_BLOCK_SIZE):
    start=time.perf_counter()
    y,w,conf=attribute(model,x,spatial_block_size)
    label=int(row['label'])
    rec=dict(id=row['id'],label=label,y=y,correct=y==label,confidence=conf,attr_s=time.perf_counter()-start)
    def infer(ms,rev=False,src=x): return predict(model,src,ms,batch,rev)
    full=np.ones((1,*w.shape),bool)
    if stage in ('dev','pilot','test'):
        rec['reverse_y']=infer(full,True)[0]
        rec['both_correct']=bool(rec['correct'] and rec['reverse_y']==int(row['reverse']))
        rec['natural']=natural
    choices={}
    for g in GROUPS:
        t=time.perf_counter()
        if stage=='cal':
            bank=masks(w,g)
            path=infer(bank[:-1])+[y]
            rec[g]=dict(**score(path,y),sizes=bank.sum((1,2,3)).tolist(),trajectory=path)
            continue
        level=qs[g]['q'] if stage=='test' else 10
        m=masks(w,g,[level])
        choices[g]=m[0]
        h=infer(m)[0]
        rec[g]=dict(**geometry(m[0]),q=level,pred=h,hit=h==y,compute_s=time.perf_counter()-t)
        if rec['both_correct'] and (natural or stage!='test'):
            rec[g]['reverse_hit']=bool(h==y and infer(m,True)[0]==rec['reverse_y'])
            still=x[7:8].expand_as(x)
            rec[g]['static_hit']=bool(infer(m,False,still)[0]==y and infer(m,True,still)[0]==rec['reverse_y'])
    if stage in ('dev','pilot'):
        rng=np.random.default_rng(2026+int(row['id']))
        perm=np.stack([choices['D'][rng.permutation(8)] for _ in range(10)])
        rec['shuffled_hits']=sum(int(v==y) for v in infer(perm))
        if stage=='dev':
            path=[]
            for j,m in enumerate(masks(w,'D'),1):
                path.append(y if j==20 else rec['D']['pred'] if j==10 else infer(m[None])[0])
                if path[-1]==y: break
            rec['search']=dict(first=j,queries=min(j,19),volume=float(m.mean()))
            if qs is not None:
                z=masks(w,'D',[qs['D']['q']])
                rec['fixed']=dict(q=qs['D']['q'],hit=infer(z)[0]==y,volume=float(z.mean()))
    rec['elapsed_s']=time.perf_counter()-start
    return rec,w,choices

def summarize(rows,stage):
    if stage=='cal': return calibrate(rows)
    if stage=='test':
        result=evaluate(rows)
    else:
        result=dict(n=len(rows),level=10,development_only=True,
                    mean_shuffle_fidelity=sum(r['shuffled_hits'] for r in rows)/(len(rows)*10))
        for g in GROUPS:
            result[g]={k:float(np.mean([r[g][k] for r in rows])) for k in ('hit','volume','full','components','singletons')}
        if stage=='dev':
            result['search']={k:float(np.mean([r['search'][k] for r in rows])) for k in ('first','queries','volume')}
            if 'fixed' in rows[0]:
                result['fixed']={k:float(np.mean([r['fixed'][k] for r in rows])) for k in ('q','hit','volume')}
    eligible=[r for r in rows if r['natural'] or stage!='test']
    good=[r for r in eligible if r['both_correct']]
    result['direction']=dict(included=len(eligible),both_correct=len(good),case_only=len(good)<30,
        masked_both={g:sum(r[g]['reverse_hit'] for r in good) for g in GROUPS},
        static_both={g:sum(r[g]['static_hit'] for r in good) for g in GROUPS})
    return result

def index_files(folder,rows):
    required={r['id'] for r in rows}
    files={}
    for f in folder.rglob('*.webm'):
        if f.stem in required:
            if f.stem in files: raise ValueError('Duplicated ID '+f.stem)
            files[f.stem]=f
    return files

def audit(rows,files,out):
    # Identify exact file duplicates plus possible repeats by sampled appearance.
    from PIL import Image
    fingerprints=[]; seen={}; pairs=[]
    for row in rows:
        uid=row['id']; path=files[uid]; digest=sha(path)
        if digest in seen: raise ValueError('Duplicate media '+uid+' / '+seen[digest])
        seen[digest]=uid
        rgb=decode(path)
        thumb=np.stack([np.asarray(Image.fromarray(im).resize((12,12)).convert('L')) for im in rgb])
        fingerprints.append(thumb.astype(np.float32))
    x=np.stack(fingerprints)
    for i in range(1,len(x)):
        d=np.minimum(np.abs(x[:i]-x[i]).mean((1,2,3)),np.abs(x[:i]-x[i,::-1]).mean((1,2,3)))
        for j in np.flatnonzero(d<6.):
            pairs.append([rows[i]['id'],rows[j]['id'],float(d[j])])
    dump(out/'audit.json',dict(media=seen,review_pairs=pairs))
    print(len(pairs),'near-duplicate candidates. Review before calibration.')

def run(a):
    root,out=a.split,a.out
    items=rows_at(root,a.stage)
    if a.stage in ('audit','check'): items=rows_at(root,'dev')+rows_at(root,'cal')+rows_at(root,'test')
    else: items=items[:a.limit]
    files=index_files(a.videos,items)
    missing=[r['id'] for r in items if r['id'] not in files]
    if a.stage=='check':
        try:
            ffmpeg_executable()
            ffmpeg_available = True
        except FileNotFoundError:
            ffmpeg_available = False
        m=dict(expected=len(items),found=len(files),missing=len(missing),pilot_found=sum(r['id'] in files for r in rows_at(root,'pilot')),
            weight_verified=a.weights.is_file() and sha(a.weights)==WEIGHT_SHA,
            device=a.device,ffmpeg_available=ffmpeg_available)
        print(m);dump(out/'availability.json',m)
        return
    if missing: raise FileNotFoundError(f'{len(missing)} missing videos. First IDs {missing[:5]}')
    if a.stage=='audit': return audit(items,files,out)
    audit_id=None
    if a.stage in ('cal','test') or a.compare_search:
        check=json.loads((out/'audit.json').read_text())
        if len(check['media'])!=500 or set(check['media'].values())!={r['id'] for s in ['dev','cal','test'] for r in rows_at(root,s)}:
            raise ValueError('Audit belongs to another split')
        if check['review_pairs'] and not a.reviewed_distinct:
            raise ValueError('Review flagged pairs and regroup shared sources before using --reviewed-distinct')
        for uid,path in files.items():
            if check['media'].get(sha(path))!=uid: raise ValueError('Media changed after audit')
        audit_id=sha(out/'audit.json')
    qs=None
    protocol=dict(split=sha(root/'split.csv'),weights=WEIGHT_SHA,audit=audit_id,torch=torch.__version__,device=a.device,batch=a.batch,
                  spatial_block_size=a.spatial_block_size,limit=a.limit,
                  code={p:sha(Path(__file__).with_name(p+'.py')) for p in ('core','experiment','video','prepare')})
    if a.stage=='test' or a.compare_search:
        qs=json.loads((out/'cal/summary.json').read_text())
        if json.loads((out/'cal/lock.json').read_text())['protocol']!=protocol: raise ValueError('Changed calibration protocol')
        if qs!=calibrate([json.loads((out/'cal'/(r['id']+'.json')).read_text()) for r in rows_at(root,'cal')[:a.limit]]):
            raise ValueError('Invalid calibration thresholds')
    manual={}
    if a.review:
        if a.stage!='test': raise ValueError('Review file is only for test videos')
        manual=json.loads(a.review.read_text())
        if set(manual)!=set(files) or any(type(v)!=bool for v in manual.values()): raise ValueError('Review all test IDs with true/false')
    model=pretrained(a.weights,a.device)
    loc=out/('dev_comparison' if a.compare_search else a.stage)
    lock=dict(protocol=protocol,qs=qs,manual=manual)
    if (loc/'lock.json').exists() and json.loads((loc/'lock.json').read_text())!=lock: raise ValueError('Use a new output location')
    dump(loc/'lock.json',lock)
    done=[]
    for i,row in enumerate(items):
        uid=row['id']; dest=loc/(uid+'.json')
        digest=sha(files[uid])
        if dest.exists():
            res=json.loads(dest.read_text())
            if res['input_sha256']!=digest: raise ValueError('Clip changed')
        else:
            rgb=decode(files[uid])
            x=normalize(rgb).to(a.device)
            res,w,choices=observe(model,x,row,a.stage,qs,a.batch,manual.get(uid,False),a.spatial_block_size)
            res['input_sha256']=digest
            np.savez_compressed(loc/(uid+'.npz'),weights=w,**choices)
            dump(dest,res)
        done.append(res)
        print(a.stage,i+1,len(items),uid,flush=True)
    summary=summarize(done,a.stage)
    dump(loc/'summary.json',summary)
    print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['check','audit','pilot','dev','cal','test'])
    p.add_argument('--split',type=Path,default=Path('official'))
    p.add_argument('--videos',type=Path,default=Path('videos'))
    p.add_argument('--weights',type=Path,default=Path('pytorch_model.bin'))
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--review',type=Path,help='Test clip ID -> natural reverse boolean')
    p.add_argument('--reviewed-distinct',action='store_true')
    p.add_argument('--compare-search',action='store_true')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--spatial-block-size',type=int,choices=SPATIAL_BLOCK_SIZES,default=DEFAULT_SPATIAL_BLOCK_SIZE)
    p.add_argument('--limit',type=int,help='Use the first N videos of each stage for an engineering check')
    a=p.parse_args()
    if a.batch<1 or (a.compare_search and a.stage!='dev'): p.error('Invalid batch or search comparison')
    if a.limit is not None and (a.limit<1 or a.stage in ('audit','check')):
        p.error('--limit must be positive and is only used for inference stages')
    run(a)
