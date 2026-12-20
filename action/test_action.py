"""Offline unit tests. No pretrained weights or real test videos are used."""
import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from core import GROUPS,calibrate,evaluate,masks,score,quantile,geometry,wilson
from video import expand,attribute,normalize,predict
from diagnostic import Direction,sequence
from experiment import observe,summarize
from prepare import PAIRS

class ActionTests(unittest.TestCase):
    def test_nested_and_budget(self):
        rng=np.random.default_rng(2026)
        for x in [np.ones((8,7,7)),np.zeros((8,7,7)),rng.random((8,7,7)),rng.integers(0,5,(8,7,7)),
                  rng.integers(0,5,(8,14,14))]:
            for g in GROUPS:
                m=masks(x,g)
                self.assertEqual(m.shape,(20,*x.shape))
                self.assertTrue(m[-1].all() and (m[:-1]<=m[1:]).all())
                self.assertTrue(((m*x).sum((1,2,3))+1.e-10>=np.arange(1,21)*x.sum()/20).all())
                for j in [1,10,20]:
                    np.testing.assert_array_equal(masks(x,g,[j])[0],m[j-1])
    def test_ties_and_tubes(self):
        x=np.ones((8,7,7))
        m=masks(x,'B',[5])[0]
        self.assertTrue(m[:2].all() and not m[2:].any())
        self.assertEqual(masks(x,'A',[5])[0].sum(),8*13)
        self.assertEqual(masks(x,'C',[5])[0].sum(),98)
        self.assertEqual(masks(x,'D',[5])[0].sum(),4*25)
    def test_proposal(self):
        x=np.zeros((8,49))
        for i,(v,n) in enumerate(zip([4,6,10,32,24,11,8,5],[1,1,1,16,24,1,1,1])): x[i,:n]=v/n
        self.assertEqual(masks(x.reshape(8,7,7),'D',[5]).sum(),20)
        self.assertEqual(score([0]*15+[1,0,1,1,1],1),dict(first=16,score=18,flip=True))
    def test_score_extremes(self):
        self.assertEqual(score([1]*20,1)['score'],1)
        self.assertEqual(score([0]*19+[1],1)['score'],20)
        with self.assertRaises(ValueError): score([1]*19+[0],1)
    def test_small_n(self):
        self.assertEqual(quantile([1]*12),20)
        self.assertEqual(quantile([1]*19),1)
        self.assertEqual(quantile([1]*190+[8]+[20]*9),8)
    def test_invalid(self):
        for v in [np.nan,np.inf,-1]:
            with self.assertRaises(ValueError): masks(np.full((8,7,7),v),'D')
        for a in [[],[0],[21]]:
            with self.assertRaises(ValueError): quantile(a)
    def test_geometry(self):
        for side in (7,14):
            m=np.zeros((8,side,side),bool);m[0,0,:2]=1;m[0,1,2]=1
            d=geometry(m)
            self.assertEqual(d['components'],2)
            self.assertEqual(d['singletons'],.5)
            self.assertEqual(d['volume'],3/m.size)
            self.assertEqual(d['spatial'],3/m[0].size)
    def test_expand(self):
        for block_size in (32,16):
            side=224//block_size
            m=np.zeros((1,8,side,side),bool);m[0,3,4,1]=True
            z=expand(m,'cpu')
            self.assertEqual(tuple(z.shape),(1,16,1,224,224))
            self.assertEqual(int(z.sum()),2*block_size**2)
            self.assertTrue(z[0,6:8,0,4*block_size:5*block_size,block_size:2*block_size].all())
    def test_reverse_mapping(self):
        for a,b in PAIRS.items(): self.assertEqual(PAIRS[b],a)
    def test_calibration_then_test(self):
        x=normalize(sequence(1)[np.linspace(0,23,16).round().astype(int),:,16:-16])
        row=dict(id='1',label=1,reverse=0)
        for block_size in (32,16):
            kwargs={'spatial_block_size':block_size}
            rec,weights,_=observe(Direction(),x,row,'cal',batch=5,**kwargs)
            thresholds=calibrate([rec])
            self.assertEqual(weights.shape,(8,224//block_size,224//block_size))
            self.assertTrue(all(thresholds[g]['q']==20 and rec[g]['sizes'][-1]==weights.size for g in GROUPS))
            for g in GROUPS:
                first=thresholds[g]['first_q']
                self.assertAlmostEqual(thresholds[g]['extra_volume'],1-rec[g]['sizes'][first-1]/weights.size)
            test,_,_=observe(Direction(),x,row,'test',thresholds,natural=True,**kwargs)
            summary=summarize([test],'test')
            self.assertTrue(test['both_correct'])
            self.assertTrue(all(test[g]['hit'] and test[g]['full'] and not test[g]['static_hit'] for g in GROUPS))
            self.assertFalse(summary['A-D']['passes'])
            with self.assertRaises(ValueError): evaluate([test,test])
    def test_wilson(self):
        lo,hi=wilson(228,240)
        self.assertLess(lo,.95);self.assertGreater(hi,.95)

    def test_archive(self):
        import tarfile,io,zipfile
        from extract import extract
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            data=io.BytesIO()
            with tarfile.open(fileobj=data,mode='w:gz') as t:
                for i in range(5):
                    item=tarfile.TarInfo(f'videos/{i}.webm')
                    item.size=3000
                    t.addfile(item,io.BytesIO(bytes([i])*3000))
            buf=data.getvalue()
            files=[root/'p0.zip',root/'p1.zip']
            for f,part in zip(files,[buf[:50],buf[50:]]):
                with zipfile.ZipFile(f,'w') as z: z.writestr('part',part)
            extract(files,['1','3'],root/'clips')
            self.assertEqual(sorted(p.name for p in (root/'clips').iterdir()),['1.webm','3.webm'])
            self.assertEqual((root/'clips/3.webm').read_bytes(),bytes([3])*3000)

if __name__=='__main__':unittest.main()
