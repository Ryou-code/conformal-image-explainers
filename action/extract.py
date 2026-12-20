"""Stream the two local Qualcomm archive pieces, extracting selected clips only."""
import argparse,contextlib,csv,io,shutil,tarfile,zipfile
from pathlib import Path

class Parts(io.RawIOBase):
    def __init__(self,parts):
        self.parts=iter(parts)
        self.part=None
    def readable(self): return True
    def readinto(self,b):
        while True:
            if self.part is None:
                self.part=next(self.parts,None)
                if self.part is None: return 0
            data=self.part.read(len(b))
            if data:
                b[:len(data)]=data
                return len(data)
            self.part=None

def streams(paths):
    for path in paths:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                members=[m for m in archive.infolist() if not m.is_dir() and not m.filename.startswith('__MACOSX') and not Path(m.filename).name.startswith('.')]
                if not members: raise ValueError('No payload in '+str(path))
                size=max(m.file_size for m in members)
                keep=[m for m in members if m.file_size>=size/100 or m.filename.endswith(tuple('part'+str(i) for i in range(10)))]
                for member in sorted(keep,key=lambda m:m.filename):
                    with archive.open(member) as data: yield data
        else:
            with path.open('rb') as data: yield data

def extract(paths,ids,out):
    wanted=set(ids)
    if not all(i.isdigit() for i in wanted): raise ValueError('Non-numeric ID')
    out.mkdir(exist_ok=True,parents=True)
    with contextlib.closing(streams(paths)) as gen, io.BufferedReader(Parts(gen)) as reader:
        with tarfile.open(fileobj=reader,mode='r|*') as archive:
            for member in archive:
                f=Path(member.name)
                if not member.isfile() or f.suffix!='.webm' or f.stem not in wanted: continue
                if not 0<member.size<128*1024**2: raise ValueError('Invalid clip size')
                target=out/f.name
                if target.exists():
                    if target.stat().st_size!=member.size: raise FileExistsError(target)
                else:
                    tmp=target.with_suffix('.partial')
                    with archive.extractfile(member) as source,tmp.open('wb') as dest:
                        shutil.copyfileobj(source,dest)
                    if tmp.stat().st_size!=member.size: raise IOError('Truncated clip')
                    tmp.replace(target)
                wanted.remove(f.stem)
                if not wanted: return
    if wanted: raise FileNotFoundError(f'Missing {len(wanted)} clips')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parts',nargs='+',type=Path,help='Zip files or decompressed TGZ pieces, in order')
    p.add_argument('--manifest',type=Path,default=Path('official/split.csv'))
    p.add_argument('--out',type=Path,default=Path('videos'))
    a=p.parse_args()
    with a.manifest.open() as f: ids=[r['id'] for r in csv.DictReader(f)]
    extract(a.parts,ids,a.out)
    print('Found',len(ids),'requested videos')
