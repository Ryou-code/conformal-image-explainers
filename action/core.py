"""Clipwise, marginal split-conformal sufficiency. No trained model required here."""
import math
import numpy as np
from scipy import ndimage
from scipy.stats import norm

GROUPS='ABCD'
LEVELS=20
FRAME_SIZE=224
TIME_BINS=8
SPATIAL_BLOCK_SIZES=(16,32)
DEFAULT_SPATIAL_BLOCK_SIZE=32
GRID_SIDES=tuple(FRAME_SIZE//size for size in SPATIAL_BLOCK_SIZES)

def prefix(w, goals):
    w=np.asarray(w,dtype=np.float64)
    w=np.where(w.sum(-1,keepdims=True)==0,1.,w)
    order=np.argsort(-w,axis=-1,kind='stable')
    accum=np.take_along_axis(w,order,-1).cumsum(-1)
    frac=accum/accum[...,-1:]
    before=np.concatenate([np.zeros_like(frac[...,:1]),frac[...,:-1]],axis=-1)
    cuts=goals.reshape((-1,)+(1,)*w.ndim)
    return np.take_along_axis(before[None,...]<cuts,np.argsort(order,axis=-1)[None,...],axis=-1)

def masks(weights,method,levels=None):
    x=np.asarray(weights,dtype=np.float64)
    if (x.ndim!=3 or x.shape[0]!=TIME_BINS or x.shape[1]!=x.shape[2]
            or x.shape[1] not in GRID_SIDES or not np.isfinite(x).all() or (x<0).any()):
        raise ValueError('Expected finite nonnegative 8 x 7 x 7 or 8 x 14 x 14 attribution weights')
    levels=np.asarray(range(1,LEVELS+1) if levels is None else levels)
    if levels.ndim!=1 or levels.dtype.kind not in 'iu' or (levels<1).any() or (levels>20).any():
        raise ValueError('Invalid levels')
    b=levels/LEVELS
    blocks=x.reshape(TIME_BINS,-1)
    if method=='A':
        m=prefix(blocks,b)
    elif method=='B':
        m=np.repeat(prefix(blocks.sum(1),b)[:,:,None],blocks.shape[1],axis=2)
    elif method=='C':
        m=prefix(x.ravel(),b)
    elif method=='D':
        m=prefix(blocks.sum(1),np.sqrt(b))[:,:,None] & prefix(blocks,np.sqrt(b))
    else: raise ValueError(method)
    m=m.reshape(-1,*x.shape)
    m[levels==LEVELS]=True
    return m

def score(predictions,y):
    if len(predictions)!=20 or predictions[-1]!=y: raise ValueError('Full input must reproduce original top-1')
    hits=np.asarray(predictions)==y
    first=int(hits.argmax())+1
    last=int(np.max(np.flatnonzero(~hits),initial=-1))+2
    return dict(first=first,score=last,flip=last>first)

def quantile(scores,alpha=.05):
    s=np.asarray(scores)
    if not 0<alpha<1 or s.ndim!=1 or not s.size or s.dtype.kind not in 'iu' or (s<1).any() or (s>20).any():
        raise ValueError('Invalid calibration')
    k=math.ceil((len(s)+1)*(1-alpha))
    return int(np.sort(s)[k-1]) if k<=len(s) else 20

def geometry(m):
    parts=[]
    for layer in m:
        if not layer.any(): continue
        ids,num=ndimage.label(layer)
        parts.append(np.bincount(ids.ravel())[1:])
    sizes=np.concatenate(parts)
    return dict(volume=float(m.mean()),segments=len(parts),spatial=float(m.sum()/(m[0].size*len(parts))),
                components=float(len(sizes)/len(parts)),singletons=float((sizes==1).mean()),full=bool(m.all()))

def wilson(success,n):
    z=norm.ppf(.975)
    p=success/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(max(0,center-half)),float(min(1,center+half))]

def calibrate(rows):
    res={}
    for g in GROUPS:
        results=[r[g] for r in rows]
        totals={r['sizes'][-1] for r in results}
        if len(totals)!=1 or min(totals)<=0:
            raise ValueError('Calibration videos must share a nonempty full mask grid')
        total=totals.pop()
        q=quantile([r['score'] for r in results])
        q0=quantile([r['first'] for r in results])
        res[g]=dict(q=q,first_q=q0,flip_rate=float(np.mean([r['flip'] for r in results])),
                    extra_volume=float(np.mean([r['sizes'][q-1]-r['sizes'][q0-1] for r in results])/total))
    return res

def evaluate(rows):
    if not rows or len(set(r['id'] for r in rows))!=len(rows): raise ValueError('Expected unique test videos')
    agg={'n':len(rows),'accuracy':float(np.mean([r['correct'] for r in rows]))}
    for g in GROUPS:
        data=[r[g] for r in rows]
        agg[g]={k:float(np.mean([d[k] for d in data])) for k in
                ['hit','volume','segments','spatial','components','singletons','full']}
        agg[g]['wilson']=wilson(sum(d['hit'] for d in data),len(data))
        for correct in (True,False):
            hits=[r[g]['hit'] for r in rows if r['correct']==correct]
            agg[g]['correct' if correct else 'incorrect']=dict(n=len(hits),fidelity=sum(hits)/len(hits) if hits else None)
    for group in 'AC':
        delta=np.array([r[group]['volume']-r['D']['volume'] for r in rows])
        dist=np.random.default_rng(2026).choice(delta,(2000,len(delta))).mean(1)
        ci=np.quantile(dist,[.025,.975]).tolist()
        agg[group+'-D']=dict(saving=float(delta.mean()),ci=ci,passes=bool(
            agg[group]['hit']>=.95 and agg['D']['hit']>=.95 and delta.mean()>=.05 and ci[0]>0))
    return agg
