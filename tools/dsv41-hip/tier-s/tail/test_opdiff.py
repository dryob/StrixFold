import json
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
import opdiff as op


class Test(unittest.TestCase):
    def test_typed(self):
        for fmt,dt,one in [('bf','<u2',0x3f80),('hf','<u2',0x3c00),('fp','<u4',0x3f800000)]:
            sign=1<<(8*np.dtype(dt).itemsize-1)
            a=np.array([[one,sign+one,sign]],dtype=dt)
            b=np.array([[one+1,sign+one+2,0]],dtype=dt)
            result=op.compare(a,b,fmt)
            self.assertEqual((result['diff'],result['max_finite_ulp'],result['signed_zero_diff']),(3,2,1))
        a=np.zeros((1,1280),dtype='<u4'); b=a.copy(); b[0,25]=1
        self.assertEqual(op.compare(a,b,'fp',part=True)['diff'],0)
        a=np.array([[1,2],[1,3]],dtype='<u4');b=np.array([[2,1],[1,4]],dtype='<u4')
        self.assertEqual(op.compare(a,b,'i',ids=True)['expert_set_changed_rows'],1)

    def test_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);card=root/'gpu';card.mkdir()
            for path in (root/'0.18.am.pre.r1',card/'0.18.am.pre'):
                path.write_bytes(bytes(32768))
            with (card/'0.18.am.pre').open('r+b') as f:
                f.seek(65*16+4); f.write(b'\x01')
            for path in (root/'2048.out',card/'2048.out'):
                path.write_bytes(bytes(1024000))
            with (card/'2048.out').open('r+b') as f:
                f.seek(-1,2); f.write(b'\x01')
            result=op.report(root,root,card)
            self.assertEqual(result['first_observed']['first'],[65,1])
            self.assertEqual(result['results'][-1]['first'],[143,511])
            self.assertEqual(result['differing'],2)
            self.assertIn('0.18.pre_in.r0',result['unavailable'])
            json.dumps(result,allow_nan=False)

    @unittest.skipUnless(os.getenv('TF_TEST_PLAN'),'requires host backend plan')
    def test_plan(self):
        plan=Path(os.environ['TF_TEST_PLAN']).read_text().splitlines()
        expected={key:np.dtype(op.TYPES[f]).itemsize*w*r for _,key,f,w,r in op.schedule()}
        self.assertEqual(sorted(plan),sorted(f'{key} {size}' for key,size in expected.items()))


if __name__=='__main__': unittest.main()
