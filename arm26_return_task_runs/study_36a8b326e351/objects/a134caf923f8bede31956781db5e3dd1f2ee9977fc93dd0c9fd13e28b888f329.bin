"""Continue the stopped initial-A qualification, then run the remaining comparison.
Reuses weights and training-only corrective labels, not optimizer state. Keeps the
same tracking gate. Works with the supplied Advisor7.2 Git runner (single seed).
"""
from pathlib import Path
import argparse,hashlib,json,sys,shutil,os,datetime
# These must be set before NumPy or PyTorch can load a native MKL/OpenMP DLL.
# Match the installed application's known-working runtime_setup.py policy.
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
# Do not conceal duplicate native runtimes with the unsupported bypass.
os.environ.pop('KMP_DUPLICATE_LIB_OK',None)
import numpy as np

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def choose_initial(history):
    if not history:raise ValueError('No saved qualification history')
    def score(item):
        rows=item['rows'];finished=[r for r in rows if r.get('completed') and r.get('rmse_deg') is not None]
        return (sum(bool(r.get('completed') and r.get('high_accuracy')) for r in rows),len(finished),-float(np.mean([r['rmse_deg'] for r in finished])) if finished else 0.,item['attempt'])
    return max(history,key=score)

def locate_policy(study,selected):
    name=selected['policy'].replace('\\','/').split('/')[-2]
    if name!='dense_A' and not name.startswith('dense_A_repair_'):raise ValueError('Unexpected saved model name')
    p=study/'seeds'/'42'/'models'/name/'policy.pt'
    for f in ['policy.pt','policy_inference.npz','policy_inference.json']:
        if not (p.parent/f).is_file():raise FileNotFoundError(p.parent/f)
    return p

def load_prior_labels(seed_root,feature_names,encode):
    xs=[];ys=[];provenance=[]
    files=sorted((seed_root/'corrective_rollouts').glob('dense_A_repair_*/*/corrective_arrays.npz'))
    if not files:raise ValueError('Saved training-only corrective labels were not found')
    for file in files:
        cfg=read(file.parent/'settings.json')
        if cfg.get('split')!='train' or cfg.get('task_id')!='A_90':raise ValueError('Refusing nontraining or non-A corrective labels')
        with np.load(file,allow_pickle=False) as z:
            if str(z['source_split'])!='train' or z['feature_names'].tolist()!=feature_names:raise ValueError('Corrective label schema/split mismatch')
            x=encode(z['X_raw']);y=z['y_force_N']/650.
        if len(x)!=len(y) or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Empty or invalid saved labels')
        saved=read(seed_root/(file.parent.parent.name+'_sources.json'))
        matches=[v for v in saved['sources'] if v['episode_id']==cfg['episode_id']]
        actual=digest(file)
        if len(matches)!=1 or matches[0]['arrays_sha256']!=actual:raise ValueError('Saved corrective labels differ from their recorded SHA256: '+str(file))
        xs.append(x);ys.append(y);provenance.append(dict(file=str(file),sha256=actual,rows=len(x),split='train'))
    return np.concatenate(xs),np.concatenate(ys),provenance

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--previous-study',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();root=args.root.resolve();old=args.previous_study.resolve()
    if args.workers<1:p.error('Positive worker count required')
    for f in ['RUN_SEQUENCE.py','CHECK_GITHUB.py','core/model_geometry_fix.py']:
        if not (root/f).is_file():raise FileNotFoundError(root/f)
    protocol=read(old/'PROTOCOL.json')
    if protocol['seeds']!=[42]:raise ValueError('This continuation is for the stopped single-seed Pilot only')
    if any((old/'seeds'/'42'/'models').glob('*/stage_*')):raise ValueError('Later task training already exists; this targeted initial-A continuation does not resume it')
    collection=Path(protocol['collection'])
    if digest(collection/'COLLECTION_COMPLETE.json')!=protocol['collection_sha256']:raise ValueError('The original PID collection changed')
    history=read(old/'seeds'/'42'/'dense_A_qualification.json');selected=choose_initial(history);initial=locate_policy(old,selected)
    # Do not silently continue with a different implementation from the failed run.
    for name in ['learning.py','study/training.py','study/mechanisms.py','study/ewc_utils.py','study/qualification.py','core/complex_engine.py','core/model_geometry_fix.py']:
        expected=protocol.get('source_hashes',{}).get(name)
        if expected is None or digest(root/name)!=expected:raise ValueError('Source changed since the saved experiment: '+name)
    sys.path[:0]=[str(root),str(root/'core')]
    import runtime_setup
    import RUN_SEQUENCE as runner
    from complex_trajectories import FEATURES,encode
    from complex_engine import write
    from flow import publish_npz
    from corrective import collect_labels
    from study.qualification import InitialTrackingFailure
    cx,cy,sources=load_prior_labels(old/'seeds'/'42',FEATURES,encode)
    output=root/'runs'/datetime.datetime.now().strftime('%Y-%m-%d-Original-Zip_Advisor7_2_Continuation_%H%M%S_%f')/'study'
    output.parent.mkdir(parents=True,exist_ok=False)
    audit=dict(previous_study=str(old),initial_policy=str(initial),initial_sha256=digest(initial),previous_qualification_attempt=selected['attempt'],saved_corrective_rows=len(cx),sources=sources,
        scope='Continue from saved A weights and training-only labels; optimizer state is reinitialized. Later CL task training starts after unchanged A qualification.',
        extra_initial_fit=dict(epochs=80,learning_rate=.0001),additional_corrective_rounds=3,thresholds=dict(motion_rmse_deg=.5,motion_peak_deg=2.),prior_computation_cost_not_in_new_timings=True)
    print('CONTINUING FROM:',initial,flush=True);print('REUSING PID DATA:',collection,flush=True)
    print('REUSING CORRECTIVE LABELS:',len(cx),flush=True);print('NEW OUTPUT:',output,flush=True)
    # An actual verified upload is required before CUDA learning starts.
    import subprocess
    subprocess.run([sys.executable,'-u','-X','utf8',str(root/'CHECK_GITHUB.py'),'--out',str(output.parent/'github_check')],cwd=root,check=True)
    original_train=runner.train;original_qualify=runner.qualify;OriginalBackup=runner.BackupService
    class ContinuationBackup(OriginalBackup):
        def __init__(self,out,source,**kwargs):
            super().__init__(out,source,**kwargs)
            write(Path(out)/'CONTINUATION.json',audit)
            shutil.copyfile(Path(__file__).resolve(),Path(out)/'CONTINUATION_DRIVER.py')
            pp=Path(out)/'PROTOCOL.json';v=read(pp);v['continuation']=audit;write(pp,v)
            print('Timing note: new preparation timings exclude the previous run; CONTINUATION.json preserves this provenance.',flush=True)
    def warm_start_train(folder,*pos,**kw):
        if Path(folder).name=='dense_A':
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
            for name in ['policy.pt','policy_inference.npz','policy_inference.json']:shutil.copyfile(initial.parent/name,folder/name)
            write(folder/'REUSED_WEIGHTS.json',dict(source=str(initial),sha256=digest(initial),training_repeated=False,optimizer_state_resumed=False))
            return folder/'policy.pt'
        return original_train(folder,*pos,**kw)
    def continue_qualification(a,data,policy,stage,train_a,weights,validation,seed,train,evaluate,backup,masks=None):
        if stage!='dense_A':return original_qualify(a,data,policy,stage,train_a,weights,validation,seed,train,evaluate,backup,masks=masks)
        if masks is not None:raise ValueError('Unexpected mask on dense initial policy')
        x,y=train_a;xs=[cx];ys=[cy];reviews=[]
        prior_rows=selected['rows'];finished=[r for r in prior_rows if r.get('completed') and r.get('rmse_deg') is not None]
        prior_score=(sum(bool(r.get('completed') and r.get('high_accuracy')) for r in prior_rows),len(finished),-np.mean([r['rmse_deg'] for r in finished]) if finished else 0.)
        best=(prior_score,policy)
        # First reuse all existing training labels at lower LR, avoiding another
        # full set of native corrective rollouts before the first retry.
        for attempt in range(4):
            xx=np.concatenate([x,*xs]);yy=np.concatenate([y,*ys]);extra=len(xx)-len(x)
            w=np.concatenate([weights,np.full(extra,weights.sum()/extra,np.float32)])
            policy=train(a.out/'models'/f'dense_A_continue_{attempt+1}',(xx,yy),validation,80,seed+900+attempt,initial=policy,kind='ordinary',lr=.0001,row_weights=w,select_task='A_90',backup=backup)
            rows=evaluate(a,data,policy,'A_90','validation',f'dense_A_continue_check_{attempt+1}')
            if not rows:raise ValueError('Empty A validation set')
            passed=sum(bool(r.get('completed') and r.get('high_accuracy')) for r in rows)
            finished=[r for r in rows if r.get('completed') and r.get('rmse_deg') is not None]
            score=(passed,len(finished),-np.mean([r['rmse_deg'] for r in finished]) if finished else 0.)
            if best is None or score>=best[0]:best=(score,policy)
            reviews.append(dict(attempt=attempt+1,policy=str(policy),passed=passed,total=len(rows),rows=rows))
            write(a.out/'dense_A_continuation_qualification.json',reviews);backup('continued A qualification '+str(attempt+1))
            print(f'Continued A: {passed}/{len(rows)} passed',flush=True)
            if passed==len(rows):
                publish_npz(a.out/'dense_A_qualified_pool.npz',X_encoded=xx,y_normalized=yy,weights=w)
                return policy,rows
            if attempt==3:break
            policy=best[1]
            results=collect_labels(a,data,'A_90',policy,attempt,'dense_A_continuation_labels_'+str(attempt+1))
            if not results:raise ValueError('No training-only correction labels')
            for _,nx,ny,_ in results:xs.append(nx);ys.append(ny)
            write(a.out/f'dense_A_continuation_sources_{attempt+1}.json',dict(sources=[r[3] for r in results],parent_sha256=digest(policy)))
        raise InitialTrackingFailure('Continued A controller still misses the original 7/7 gate; results preserved. No CL comparison is claimed.')
    runner.BackupService=ContinuationBackup;runner.train=warm_start_train;runner.qualify=continue_qualification
    # Preserve all original scientific budgets and EWC/replay search settings.
    options=argparse.Namespace(collection=collection,out=output,mode='Pilot',seeds=[42],workers=args.workers,epochs_a=protocol['epochs_A'],epochs=protocol['epochs_per_new_task'],prune_epochs=protocol['packnet_retrain_epochs'],fisher_samples=protocol['fisher_samples'],fisher_floor=protocol['fisher_floor'],github_epochs=1,github_min_seconds=120.,no_github=False)
    # Add the same timing/provenance note to HTML, PDF and Overleaf in memory.
    # Installed report source remains unchanged; this driver is backed up.
    import inspect
    import study.sequence_report as report
    source=inspect.getsource(report.build)
    marker="    # Render HTML/PDF/Overleaf from the same measured tables and captions."
    if source.count(marker)!=1:raise ValueError('Unexpected report implementation; refusing an undocumented continuation report')
    note="    overview+=' Continuation: initial A preparation reused saved weights and training-only corrective labels from an earlier run. Prior preparation time is excluded from the new run timings; provenance is in CONTINUATION.json. The original accuracy gates remain enforced.'\n"
    exec(compile(source.replace(marker,note+marker),'<continuation_report>','exec'),report.__dict__)
    runner.run(options)
if __name__=='__main__':main()
