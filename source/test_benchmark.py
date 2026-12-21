import unittest, tempfile
from pathlib import Path
import torch,numpy as np
from benchmark import Net,masked_forward,run,METHODS
class Tests(unittest.TestCase):
 def test_packnet_retention(self):
  torch.set_num_threads(1)
  g=torch.Generator().manual_seed(42)
  D={}
  for task in ['a','b','c','d']:
   x=torch.randn(160,28,generator=g);y=x[:,0:1]*.1+torch.randn(160,1,generator=g)*.01
   D[task]={s:[(x,y,'synthetic-unit-test')] for s in ['train','validation','test']}
  with tempfile.TemporaryDirectory() as f:
   p=Path(f);r=run(D,list(D),'PackNet',2,20,.001,0,0,.25,.25,1,'test',p)
   for i in range(4):
    initial=np.load(p/f'stage{i}/task{i}/policy_inference.npz')
    final=np.load(p/f'stage3/task{i}/policy_inference.npz')
    for k in initial.files:np.testing.assert_array_equal(initial[k],final[k])
   recovered=run(D,list(D),'PackNet',2,20,.001,0,0,.25,.25,1,'test',p)
   self.assertEqual(r['records'],recovered['records'])
 def test_shape(self):
  self.assertEqual(sum(p.numel() for p in Net(1).parameters()),6081)
  self.assertEqual(Net(4)(torch.zeros(3,28),2).shape,(3,1))
if __name__=='__main__':unittest.main()
