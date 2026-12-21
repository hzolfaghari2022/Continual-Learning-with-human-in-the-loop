"""Evaluate immutable NumPy snapshots in actual Arm26 forward dynamics."""
import argparse,json,time,sys,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collect import simulate
from task_plan import TASKS
from benchmark import METHODS,dump
def jobs(root,heads,seeds,mode,split,controller="direct"):
    dest=root/f'heads{heads}'
    order=json.loads((dest/'environment.json').read_text())['order']
    for seed in seeds:
        base=dest/f'seed{seed}'
        for method in METHODS+([f'baseline{i}' for i in range(4)] if mode=='all' else []):
            baseline=method.startswith('baseline')
            for stage in ([0] if baseline else range(4)):
                for task in ([int(method[-1])] if baseline else range(stage+1)):
                    if mode=='final' and stage!=3:continue
                    if mode=='ends' and stage!=3 and task!=stage:continue
                    if not baseline:
                        snapshots=[(f'task{task}',None)]
                        if mode=='all' and task==stage:
                            snapshots += [(p.name,int(p.name[5:])) for p in sorted((base/method/f'stage{stage}').glob('curve*'))]
                    else:snapshots=[(p.name,int(p.name[5:])) for p in sorted((base/method/'stage0').glob('curve*'))]
                    for snap,step in snapshots:
                        cp=base/method/f'stage{stage}'/snap/'checkpoint.marker'
                        if not cp.exists():continue
                        for settings in sorted((root/'teacher').glob('*/settings.json')):
                            c=json.loads(settings.read_text())
                            if c['task_id']!=order[task] or c['split']!=split:continue
                            c.update(controller_mode=controller,neural_checkpoint=str(cp.resolve()),compact_export=True,save_plots=False,collect_probes=False,collect_corrective_labels=False)
                            folder=dest/(('rollouts' if controller=='direct' else 'rollouts_hybrid')+('' if split=='test' else '_'+split))/f'seed{seed}'/method/f'stage{stage}'/snap/c['episode_id']
                            yield str(folder),c
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/pilot');p.add_argument('--heads',type=int,default=1);p.add_argument('--seeds',type=int,nargs='+',default=[21,22,23]);p.add_argument('--workers',type=int,default=8);p.add_argument('--mode',choices=['final','ends','all'],default='ends');p.add_argument('--controller',choices=['direct','hybrid'],default='direct');p.add_argument('--split',default='test');a=p.parse_args();root=Path(a.out).resolve()
    plan=list(jobs(root,a.heads,a.seeds,a.mode,a.split,a.controller));print(f'{len(plan)} rollout jobs',flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i,((folder,c),s) in enumerate(zip(plan,pool.map(simulate,plan)),1):
            print(folder,s['status'],s.get('tracking_passed'),flush=True)
            if i%8==0 or i==len(plan):
                dump(root/f'rollout_progress_{a.controller}.json',dict(done=i,total=len(plan),controller=a.controller,heads=a.heads,split=a.split))
                os.environ['ARM26_RUN_ROOT']=str(root)
                from backup_checkpoint import maybe_backup
                maybe_backup(root)
if __name__=='__main__':main()
