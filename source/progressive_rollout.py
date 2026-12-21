"""Development-only progressive evaluation while checkpoint generation is underway."""
import argparse,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collect import simulate
from rollout import jobs
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--heads',type=int,default=1);p.add_argument('--mode',default='ends',choices=['final','ends']);p.add_argument('--workers',type=int,default=8);p.add_argument('--seeds',nargs='+',type=int,default=[21,22,23]);a=p.parse_args()
 root=Path(a.out).resolve();dest=root/f'heads{a.heads}';seen=set();pending={}
 while not (dest/'environment.json').exists():time.sleep(3)
 with ProcessPoolExecutor(a.workers) as pool:
  while True:
   for job in jobs(root,a.heads,a.seeds,a.mode,'test'):
    if job[0] not in seen and (Path(job[1]['neural_checkpoint']).parent/'policy_inference.json').exists():
     seen.add(job[0]);pending[pool.submit(simulate,job)]=job[0]
   for f in list(pending):
    if f.done():
     try:
      s=f.result();print(pending[f],s.get('status'),s.get('tracking_passed'),flush=True)
     except Exception as e:print(pending[f],str(e),flush=True)
     del pending[f]
   if (dest/'results.json').exists() and not pending:print('Evaluated jobs:',len(seen),flush=True);break
   time.sleep(2)
if __name__=='__main__':main()
