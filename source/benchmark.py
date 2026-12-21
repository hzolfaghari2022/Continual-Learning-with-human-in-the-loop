"""Independent supervised continual learner. OpenSim adapter only is inherited."""
import argparse,copy,json,time,hashlib,sys,os,csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import runtime_setup
import numpy as np
import torch
from torch import nn
from torch.func import functional_call,grad,vmap
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
from complex_trajectories import encode,FEATURES,SCALES,ENCODING
from task_plan import TASKS
METHODS=['Fine-tuning','Replay','EWC','PackNet']
def dump(path,o):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(o,indent=2,allow_nan=False));tmp.replace(path)
def data(root,device,reference_probes=False):
    result={}
    for t in TASKS:
        result[t]={}
        for s in ['train','validation','test']:
            eps=[]
            for f in sorted((root/'teacher').glob('*/settings.json')):
                c=json.loads(f.read_text())
                if c['task_id']!=t or c['split']!=s:continue
                status=json.loads((f.parent/'status.json').read_text())
                if not status.get('accepted_for_imitation'):continue
                arrays=[f.parent/'training_arrays.npz']
                if s=='train' and (f.parent/'probe_arrays.npz').exists():arrays.append(f.parent/'probe_arrays.npz')
                xx=[];yy=[]
                for a in arrays:
                    with np.load(a) as z:xx.append(encode(z['X_raw']));yy.append(z['y_force_N']/650)
                if s=='train' and reference_probes:
                    # Orthogonal reference perturbations at the SAME physical state.
                    # Since the PID teacher's cable acceleration response is affine,
                    # recorded a0 and gain permit exact new labels, without extra
                    # OpenSim integrations or using validation/test data.
                    with np.load(f.parent/'training_arrays.npz') as z:
                        raw=z['X_raw'].copy()
                    with (f.parent/'signals.csv').open(encoding='utf-8') as stream:
                        rows=list(csv.DictReader(stream))
                    if len(rows)!=len(raw):raise ValueError('Teacher row/feature mismatch')
                    ids=np.arange(0,len(raw),4);base=raw[ids]
                    gain=np.array([float(rows[i]['accel_per_newton']) for i in ids])
                    desired=np.array([float(rows[i]['desired_acceleration_rad_s2']) for i in ids])
                    free=np.array([float(rows[i]['free_acceleration_rad_s2']) for i in ids])
                    if np.any(gain<=0) or not np.isfinite(gain).all():raise ValueError('Invalid training teacher gain')
                    for dq,dv in [(2.,0.),(-2.,0.),(0.,15.),(0.,-15.),(3.,20.),(-3.,-20.)]:
                        aug=base.copy();dq=np.deg2rad(dq);dv=np.deg2rad(dv);aug[:,2]+=dq;aug[:,3]+=dv
                        target=np.clip((desired+float(c['accel_kp'])*dq+float(c['accel_kd'])*dv-free)/gain,0,650).astype(np.float32)
                        xx.append(encode(aug));yy.append(target[:,None]/650)
                eps.append((torch.tensor(np.concatenate(xx),device=device),torch.tensor(np.concatenate(yy),device=device),str(f.parent)))
            if not eps:raise RuntimeError(f'No accepted demonstrations: {t} {s}')
            result[t][s]=eps
    return result
class Net(nn.Module):
    def __init__(self,heads):
        super().__init__();self.core=nn.Sequential(nn.Linear(28,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh());self.heads=nn.ModuleList(nn.Linear(64,1) for _ in range(heads))
    def forward(self,x,t):return self.heads[t if len(self.heads)>1 else 0](self.core(x))
def masked_forward(net,x,t,owners=None):
    if owners is None:return net(x,t)
    params={n:p*(owners[n]<=t) if n in owners else p for n,p in net.named_parameters()}
    return functional_call(net,params,(x,t))
def export(net,owners,t,folder):
    folder.mkdir(parents=True,exist_ok=True);params=dict(net.named_parameters())
    names=['core.0','core.2',f'heads.{t if len(net.heads)>1 else 0}']
    z={}
    for i,n in enumerate(names):
        for key,kind in [('W','weight'),('b','bias')]:
            k=n+'.'+kind;p=params[k].detach()
            if owners is not None and k in owners:p=p*(owners[k]<=t)
            z[key+str(i)]=p.cpu().numpy()
    np.savez(folder/'policy_inference.npz',**z)
    dump(folder/'policy_inference.json',dict(encoding=ENCODING,features=FEATURES,scales=SCALES.tolist()))
    (folder/'checkpoint.marker').write_text('Frozen NumPy inference weights; SHA checked during evaluation.')
def evaluate(net,D,order,t,split,owners):
    with torch.no_grad():
        scores=[];rms=[]
        for x,y,_ in D[order[t]][split]:
            err=(masked_forward(net,x,t,owners)-y)*650
            rm=err.square().mean().sqrt().item();rms.append(rm);scores.append(float(rm<=15.))
        return dict(success=float(np.mean(scores)),rmse_N=float(np.mean(rms)))
def run(D,order,method,seed,steps,lr,coef,ratio,keep,retrain,heads,split,out=None,single=False):
    torch.manual_seed(seed);device=D[order[0]]['train'][0][0].device;net=Net(heads).to(device)
    rng=torch.Generator(device=device).manual_seed(seed+107)
    named=dict(net.named_parameters());owners={n:torch.zeros_like(p,dtype=torch.long) for n,p in named.items() if n.endswith('weight') and (heads==1 or n.startswith('core'))} if method=='PackNet' else None
    fisher={n:torch.zeros_like(p) for n,p in named.items()};anchor={n:p.detach().clone() for n,p in named.items()};memory=[];records=[];started=time.perf_counter()
    def pick(x,y,n):
        ids=torch.randint(len(x),(n,),generator=rng,device=device)
        xb=x[ids].clone()
        # Break the previous-command shortcut while keeping all 28 physical inputs.
        # Previous commanded force is not an argument of the instantaneous PID target.
        sel=torch.rand(n,generator=rng,device=device)<0.7
        jitter=(torch.rand(n,generator=rng,device=device)*2-1)*(40/650)
        xb[:,7]=torch.where(sel,(xb[:,7]+jitter).clamp(0,1),xb[:,7])
        return xb,y[ids]
    start=0
    signature=dict(protocol=ENCODING+('-reference-probes' if os.environ.get('ARM26_REFERENCE_PROBES')=='1' else ''),method=method,seed=seed,steps=steps,lr=lr,coef=coef,ratio=ratio,keep=keep,retrain=retrain,heads=heads,split=split,order=order)
    if out is not None:
        completed=sorted(out.glob('stage*.pt'),key=lambda p:int(p.stem[5:]))
        if completed:
            ck=torch.load(completed[-1],map_location=device,weights_only=False)
            # Old pilot files predate signatures; deterministic rerun rather than unsafe resume.
            if ck.get('signature')==signature:
                net.load_state_dict(ck['model']);owners=ck['owners'];fisher=ck['fisher'];anchor=ck['anchor'];memory=ck['memory'];rng.set_state(ck['rng'].cpu());records=ck['records'];start=ck['stage']+1
    for t,task in enumerate(order):
        if t<start:continue
        x=torch.cat([e[0] for e in D[task]['train']]);y=torch.cat([e[1] for e in D[task]['train']])
        opt=torch.optim.Adam(net.parameters(),lr=lr)
        rec=dict(task=task,stage=t,curves=[],retention=[],parameters=[],train_samples=len(x))
        def assess(step):
            rec['curves'].append(dict(step=step,**evaluate(net,D,order,t,split,owners)))
            if out is not None:export(net,owners,t,out/f'stage{t}/curve{step}')
        def trainable(n,p):
            if owners is not None and n in owners:return owners[n]==t
            if n.startswith('heads.') and heads>1:return torch.full_like(p,int(n.split('.')[1])==t,dtype=torch.bool)
            if owners is not None and n.endswith('bias') and t>0:return torch.zeros_like(p,dtype=torch.bool)
            return torch.ones_like(p,dtype=torch.bool)
        def capacity(phase):
            count=sum(p.numel() for p in named.values());tr=sum(int(trainable(n,p).sum()) for n,p in named.items())
            occ=sum(int((v<=t).sum()) for v in owners.values()) if owners is not None else count
            avail=sum(int((v>t).sum()) for v in owners.values()) if owners is not None else 0
            rec['parameters'].append(dict(phase=phase,total=count,trainable=tr,frozen=count-tr,occupied_managed=occ,available_managed=avail,managed=sum(v.numel() for v in owners.values()) if owners is not None else count))
        assess(0);capacity('before_prune')
        prune_at=steps-int(steps*retrain)
        if t==len(order)-1:prune_at=steps+1
        marks={steps//4,steps//2,3*steps//4,steps}
        for k in range(1,steps+1):
            if owners is not None and k==prune_at+1:
                with torch.no_grad():
                    for n,o in owners.items():
                        p=named[n];idx=(o.flatten()==t).nonzero().flatten();nkeep=max(1,round(len(idx)* (keep if t==0 else 1/(len(order)-t))))
                        if nkeep<len(idx):
                            free=idx[torch.argsort(p.flatten()[idx].abs(),stable=True)[:len(idx)-nkeep]];o.flatten()[free]=t+1;p.flatten()[free]=0
                opt=torch.optim.Adam(net.parameters(),lr=lr);capacity('after_prune')
            opt.zero_grad(set_to_none=True)
            xb,yb=pick(x,y,128);loss=(masked_forward(net,xb,t,owners)-yb).square().mean()
            if method=='Replay' and memory:
                replay=[]
                for old,xx,yy in memory:
                    a,b=pick(xx,yy,max(1,128//len(memory)));replay.append((net(a,old)-b).square().mean())
                loss=(1-ratio)*loss+ratio*torch.stack(replay).mean()
            if method=='EWC' and t:
                loss=loss+coef*sum((fisher[n]*(p-anchor[n]).square()).sum() for n,p in named.items())
            loss.backward()
            masks={n:trainable(n,p) for n,p in named.items()}
            old={n:p.detach().clone() for n,p in named.items()}
            for n,p in named.items():
                if p.grad is not None:p.grad.mul_(masks[n])
            opt.step()
            with torch.no_grad():
                for n,p in named.items():p.copy_(torch.where(masks[n],p,old[n]))
            if k in marks:assess(k)
        capacity('end')
        if method=='EWC':
            # Unit-variance Gaussian model Fisher: per-example prediction Jacobian squared.
            params=dict(net.named_parameters())
            ids=torch.randperm(len(x),generator=rng,device=device)[:256]
            def scalar(p,z):return functional_call(net,p,(z.unsqueeze(0),t)).squeeze()
            jac=vmap(grad(scalar),in_dims=(None,0))(params,x[ids])
            for n,p in named.items():
                if n.startswith('heads.') and heads>1:continue
                fisher[n]+=jac[n].detach().square().mean(0).clamp_min(1e-5);anchor[n]=p.detach().clone()
        if method=='Replay':
            ids=torch.randperm(len(x),generator=rng,device=device)[:512];memory.append((t,x[ids],y[ids]))
        # No mutation during evaluation; masked view uses functional_call.
        before={n:p.detach().clone() for n,p in named.items()}
        for j in range(t+1):
            rec['retention'].append(evaluate(net,D,order,j,split,owners))
            if out is not None:export(net,owners,j,out/f'stage{t}/task{j}')
        assert all(torch.equal(p,before[n]) for n,p in named.items())
        records.append(rec)
        if out is not None:
            # Atomic completed-stage checkpoint; rerun deterministically from seed if interrupted mid-sequence.
            ck=out/f'stage{t}.pt';tmp=ck.with_suffix('.tmp')
            torch.save(dict(model=net.state_dict(),owners=owners,fisher=fisher,anchor=anchor,memory=memory,rng=rng.get_state(),stage=t,records=records,signature=signature),tmp);tmp.replace(ck)
            dump(out/'progress.json',records)
            from backup_checkpoint import maybe_backup
            if split=='test':maybe_backup(out)
    end=[r['success'] for r in records[-1]['retention']]
    return dict(method=method,seed=seed,order=order,records=records,final_success=float(np.mean(end)),final_rmse_N=float(np.mean([r['rmse_N'] for r in records[-1]['retention']])),forgetting=float(np.mean([records[i]['retention'][i]['success']-end[i] for i in range(len(end))])),runtime_s=time.perf_counter()-started)
def physical_validation(root,dest,method,idx,order,workers):
    from collect import simulate
    base=dest/'validation_candidates'/method/f'candidate{idx}'
    episodes=[]
    for p in sorted((root/'teacher').glob('*/settings.json')):
        c=json.loads(p.read_text(encoding='utf-8'))
        if c['split']=='validation':episodes.append(c)
    jobs=[]
    for stage,task in [(i,i) for i in range(4)]+[(3,i) for i in range(3)]:
        for cfg in episodes:
            if cfg['task_id']!=order[task]:continue
            c=dict(cfg,neural_checkpoint=str((base/f'stage{stage}'/f'task{task}'/'checkpoint.marker').resolve()),compact_export=True,save_plots=False,collect_probes=False,collect_corrective_labels=False)
            jobs.append((str(base/'physical_validation'/f'stage{stage}'/f'task{task}'/cfg['episode_id']),c))
    if not jobs:raise RuntimeError('No validation episodes')
    with ProcessPoolExecutor(workers) as pool:results=list(pool.map(simulate,jobs))
    if any(not s.get('frozen_weights_verified') or s.get('export_error') for s in results):
        raise RuntimeError('Validation rollout has unverifiable weights or export error; investigate worker logs')
    return dict(n=len(results),passed=sum(bool(s.get('tracking_passed')) for s in results),completed=sum(s.get('status')=='completed' for s in results),
                penalized_rmse=float(np.mean([min(60.,s['motion_only']['rmse_deg']) if s.get('status')=='completed' and s.get('motion_only') else 60. for s in results])))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/pilot');p.add_argument('--steps',type=int,default=400);p.add_argument('--seeds',nargs='+',type=int,default=[21,22,23]);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--heads',type=int,choices=[1,4],default=1);p.add_argument('--reference-probes',action='store_true');p.add_argument('--workers',type=int,default=8);p.add_argument('--order',nargs=4,default=list(TASKS));a=p.parse_args()
    torch.set_num_threads(1);device='cuda' if a.device=='cuda' or a.device=='auto' and torch.cuda.is_available() else 'cpu'
    if device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; no CPU fallback.')
        z=torch.ones(100,device=device);assert z.is_cuda;torch.cuda.synchronize();print('CUDA VERIFIED:',torch.cuda.get_device_name(),flush=True)
    root=Path(a.out).resolve(); dest=root/f'heads{a.heads}';dest.mkdir(parents=True,exist_ok=True)
    os.environ['ARM26_RUN_ROOT']=str(root)
    os.environ['ARM26_REFERENCE_PROBES']='1' if a.reference_probes else '0'
    protocol=ENCODING+('-reference-probes' if a.reference_probes else '')
    D=data(root,device,a.reference_probes);previous=json.loads((dest/'environment.json').read_text()) if (dest/'environment.json').exists() else None
    if previous and (previous.get('protocol')!=protocol or previous['steps']!=a.steps or previous['order']!=a.order or previous['device']!=device):raise ValueError('Use a new run directory for a different budget or sequence.')
    dump(dest/'environment.json',dict(protocol=protocol,device=device,torch=torch.__version__,gpu=torch.cuda.get_device_name() if device=='cuda' else None,steps=a.steps,order=a.order,split_counts={t:{s:len(v) for s,v in d.items()} for t,d in D.items()}))
    # Validation only, fixed candidate grid. Each method selects best mean final validation force RMSE.
    grid={'Fine-tuning':[(l,0,0,.25,.25) for l in [.001,.003,.0005]],'Replay':[(l,0,r,.25,.25) for l in [.001,.003] for r in [.25,.5,.75]],'EWC':[(l,c,0,.25,.25) for l in [.001,.003] for c in [.01,.1,1]],'PackNet':[(l,0,0,k,r) for l in [.001,.003] for k,r in [(.25,.25),(.4,.35),(.2,.4)]]}
    trials=[];best={}
    if (dest/'tuning.json').exists():
        prior=json.loads((dest/'tuning.json').read_text());trials=prior['trials'];best=prior['selected']
    total_jobs=sum(len(grid[m])+2 for m in METHODS)+len(a.seeds)*(len(METHODS)+len(a.order))
    done_jobs=sum(len(grid[m])+2 for m in METHODS if m in best)
    def announce():
        print(f'ARM26_PROGRESS {done_jobs} {total_jobs}',flush=True)
    announce()
    for method in METHODS:
        if method in best:continue
        trials=[r for r in trials if r['method']!=method]
        for idx,params in enumerate(grid[method]):
            candidate=dest/'validation_candidates'/method/f'candidate{idx}'
            candidate.mkdir(parents=True,exist_ok=True)
            if (candidate/'result.json').exists():r=json.loads((candidate/'result.json').read_text())
            else:
                r=run(D,a.order,method,11,a.steps,*params,a.heads,'validation',candidate);dump(candidate/'result.json',r)
            trials.append(dict(method=method,params=params,rmse=r['final_rmse_N'],success=r['final_success'],candidate=idx))
            print('validation',method,params,r['final_rmse_N'],flush=True)
            done_jobs+=1;announce()
        shortlisted=sorted((r for r in trials if r['method']==method),key=lambda r:r['rmse'])[:2]
        for trial in shortlisted:
            trial['physical']=physical_validation(root,dest,method,trial['candidate'],a.order,a.workers)
            print('physical validation',method,trial['candidate'],trial['physical'],flush=True)
            done_jobs+=1;announce()
        # Maximize matched closed-loop success (acquisition + final); then
        # completion rate, then average error with failures penalized, then imitation RMSE.
        def rank(r):
            p=r['physical'];return (-p['passed'],-p['completed'],p['penalized_rmse'],r['rmse'])
        best[method]=min(shortlisted,key=rank)['params']
        dump(dest/'tuning.json',dict(trials=trials,selected=best))
    results=[]
    for seed in a.seeds:
        for method in METHODS:
            folder=dest/f'seed{seed}'/method;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'result.json').exists():r=json.loads((folder/'result.json').read_text())
            else:r=run(D,a.order,method,seed,a.steps,*best[method],a.heads,'test',folder);dump(folder/'result.json',r)
            results.append(r);print('test',method,seed,r['final_rmse_N'],flush=True)
            done_jobs+=1;announce()
        # Independent initialization and equal optimizer updates; use chosen fine-tuning LR.
        for t,task in enumerate(a.order):
            folder=dest/f'seed{seed}'/f'baseline{t}';folder.mkdir(parents=True,exist_ok=True)
            if not (folder/'result.json').exists():
                r=run(D,[task],'Fine-tuning',seed,a.steps,*best['Fine-tuning'],1,'test',folder);dump(folder/'result.json',r)
            done_jobs+=1;announce()
    dump(dest/'results.json',results)
if __name__=='__main__':main()
