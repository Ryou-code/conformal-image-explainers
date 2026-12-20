"""Freeze the official SSv2 validation IDs independently of predictions."""
import argparse, csv, hashlib, json, random, zipfile
from collections import Counter
from pathlib import Path

PAIRS = {5:46,46:5,93:94,94:93,106:148,148:106}
EXPECTED = {5:'Closing something',46:'Opening something',93:'Pushing something from left to right',
            94:'Pushing something from right to left',106:'Putting something into something',
            148:'Taking something out of something'}
WEIGHT_SHA = 'b960dafd7b3051e8be4ce7ca1bcbc051012eee2a0767f22dd6b7ca77507b82fb'
SEED = 2026

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def dump(path,obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def table(path,rows):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def plain(s):
    return s.replace('[','').replace(']','')

def prepare(labels,config,out,groups=None):
    def load(name):
        if labels.is_dir():
            return json.loads((labels/name).read_bytes())
        with zipfile.ZipFile(labels) as z:
            return json.loads(z.read('labels/'+name))
    mapping=json.loads(config.read_text())['id2label']
    official=load('labels.json')
    if len(mapping)!=174 or any(plain(mapping[str(i)])!=s or int(official[s])!=i for i,s in EXPECTED.items()):
        raise ValueError('SSv2 model and label names do not agree')
    validation=load('validation.json')
    source=json.loads(groups.read_text()) if groups else {}
    names={v:k for k,v in EXPECTED.items()}
    seen=set()
    pool=[]
    for item in sorted(validation,key=lambda x:int(x['id'])):
        label=names.get(plain(item['template']))
        if label is None: continue
        uid=str(int(item['id']))
        if uid in seen: raise ValueError('Repeated video ID '+uid)
        seen.add(uid)
        pool.append(dict(id=uid,label=label,reverse=PAIRS[label],source=source.get(uid,uid)))
    random.Random(SEED).shuffle(pool)
    selected=[]
    chosen=set()
    for row in pool:
        if row['source'] in chosen: continue
        chosen.add(row['source'])
        selected.append(dict(split='dev' if len(selected)<60 else 'cal' if len(selected)<260 else 'test',**row))
        if len(selected)==500: break
    if len(selected)!=500: raise ValueError('Too few distinct sources')
    if (out/'split.csv').exists(): raise FileExistsError('Use a fresh split directory')
    table(out/'split.csv',selected)
    pilot=[r for label in EXPECTED for r in [v for v in selected[:60] if v['label']==label][:2]]
    pilot.extend([r for r in selected[:60] if r not in pilot][:12-len(pilot)])
    table(out/'dev12.csv',pilot)
    stats=[dict(label=i,action=s,pool=sum(r['label']==i for r in pool),
                **{k:sum(r['label']==i and r['split']==k for r in selected) for k in ['dev','cal','test']},
                pilot=sum(r['label']==i for r in pilot)) for i,s in EXPECTED.items()]
    table(out/'counts.csv',stats)
    dump(out/'protocol.json',dict(validation=len(validation),pool=len(pool),seed=SEED,
        grouping='provided source groups with ID fallback' if groups else 'ID only. Media review pending.',
        split_sha256=sha(out/'split.csv'),model_config_sha256=sha(config),
        validation_sha256=hashlib.sha256(json.dumps(validation,sort_keys=True).encode()).hexdigest(),
        groups_sha256=sha(groups) if groups else None))
    print((out/'counts.csv').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['labels','config','out']: p.add_argument(arg,type=Path)
    p.add_argument('--groups',type=Path,help='Optional JSON mapping from clip IDs to source IDs')
    prepare(**vars(p.parse_args()))
