import argparse, json, sys, subprocess, os, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'core'))
from task_plan import make_episode,TASKS
def simulate(job):
    folder,cfg=job
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    request={k:v for k,v in cfg.items() if k not in ['geometry_fix_audit','muscle_strength_audit']}
    if cfg.get('neural_checkpoint'):
        cp=Path(cfg['neural_checkpoint']).parent
        request['policy_hash']=hashlib.sha256((cp/'policy_inference.npz').read_bytes()+(cp/'policy_inference.json').read_bytes()).hexdigest()
    if (folder/'status.json').exists() and (folder/'training_arrays.npz').exists():
        s=json.loads((folder/'status.json').read_text())
        existing=json.loads((folder/'request.json').read_text()) if (folder/'request.json').exists() else json.loads((folder/'settings.json').read_text())
        existing={k:v for k,v in existing.items() if k not in ['geometry_fix_audit','muscle_strength_audit']}
        if cfg.get('neural_checkpoint') and 'policy_hash' not in existing and (folder/'frozen_model.json').exists():
            prior=json.loads((folder/'frozen_model.json').read_text())
            if prior.get('weights_sha256')==hashlib.sha256((cp/'policy_inference.npz').read_bytes()).hexdigest() and prior.get('metadata_sha256')==hashlib.sha256((cp/'policy_inference.json').read_bytes()).hexdigest():existing['policy_hash']=request['policy_hash']
        if s.get('status') in ('completed','failed') and not s.get('export_error') and existing==request:return s
    (folder/'request.json').write_text(json.dumps(request))
    (folder/'settings.json').write_text(json.dumps(cfg))
    with (folder/'worker.log').open('w') as f:
        subprocess.run([sys.executable,str(ROOT/'core/complex_engine.py'),'--worker',str(folder)],stdout=f,stderr=subprocess.STDOUT)
    if not (folder/'status.json').exists():return {'episode_id':cfg['episode_id'],'status':'crashed'}
    return json.loads((folder/'status.json').read_text())
def plan(profile,confirm=False):
    a=SimpleNamespace(seed=781,mass_kg=2.,dt=.02,muscle_excitation=.05,rmse_limit=5.,max_error_limit=15.,initial_errors=[-2,0,2],initial_velocities=[-8,0,8])
    counts={'pilot':(8,2,2),'robust':(4,2,2),'full':(24,8,12)}[profile]
    if profile!='pilot':
        a.seed=982 if profile=='robust' else 1287
        a.mass_kg=5.;a.muscle_excitation=.1
        if profile=='full':a.dt=.005;a.rmse_limit=.2;a.max_error_limit=3.
    for tid in TASKS:
        for split,n in zip(('train','validation','test'),counts):
            for j in range(n):
                v='A' if j%2==0 else 'B'; q=[45.,60.,55.,50.][j%4]
                if confirm and split=='test':a.seed+=100000
                c=make_episode(a,dict(task_id=tid,variant=v,start_deg=q,key=f'{tid}_{v}_{q:g}'),split,j,recovery=([-2.,2.,0.][j%3],[-8.,8.,0.][j%3]))
                if confirm and split=='test':a.seed-=100000
                c.update(compact_export=False,collect_probes=split=='train',save_plots=False,integrator_substeps=2,probe_stride=8 if profile!='pilot' else 12,wide_probes=True,independent_probes=True)
                yield c
def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=['pilot','robust','full'],default='pilot');p.add_argument('--confirm',action='store_true');p.add_argument('--workers',type=int,default=6);p.add_argument('--out',default='runs/pilot');a=p.parse_args()
    jobs=[(str(Path(a.out).resolve()/'teacher'/c['episode_id']),c) for c in plan(a.profile,a.confirm)]
    with ProcessPoolExecutor(a.workers) as pool:
        for s in pool.map(simulate,jobs):print(s['episode_id'],s['status'],s.get('tracking_passed'),s.get('wall_seconds'),flush=True)
if __name__=='__main__':main()
