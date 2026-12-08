"""Reuse qualified A preparation from the completed same-plant study; new Pilot adaptations."""
from pathlib import Path
import os,sys,argparse,json,hashlib,shutil,datetime

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def relocated_policy(old,path):
    path=Path(path)
    if path.is_file():return path
    # Preparation records contain absolute paths from the original computer folder.
    from pathlib import PureWindowsPath
    parts=PureWindowsPath(str(path)).parts
    if 'seeds' in parts:
        candidate=old.joinpath(*parts[parts.index('seeds'):])
        if candidate.is_file():return candidate
    raise FileNotFoundError('Saved qualified policy is missing: '+str(path))

def recover_previous(requested):
    if (requested/'PROTOCOL.json').is_file():return requested
    key='36a8b326e351'
    bases=[Path(os.environ.get('ARM26_VERIFIED_BACKUP_CACHE',str(Path.home()/'A6Git'))),Path.home()/'Arm26_Verified_Git_Backup']
    found=None
    for base in bases:
        repo=base/key/'repo'
        namespace=repo/'arm26_return_task_runs'/('study_'+key)
        if (namespace/'LATEST_MANIFEST.json').is_file():
            found=namespace;break
    remote_commit=None
    if found is None:
        import subprocess
        remote='https://github.com/hzolfaghari2022/Continual-Learning-with-human-in-the-loop.git'
        repo=Path.home()/'Arm26_GitHub_Recovery_36a8b326e351'/'repo'
        repo.parent.mkdir(parents=True,exist_ok=True)
        def git(*args,binary=False):
            command=['git','-C',str(repo),*args]
            result=subprocess.run(command,stdout=subprocess.PIPE,check=False)
            if result.returncode:
                raise RuntimeError('GitHub recovery failed. Check the Git error above and your internet/sign-in. No training started.')
            return result.stdout if binary else result.stdout.decode('utf-8').strip()
        if not (repo/'.git').is_dir():
            if repo.exists():
                raise RuntimeError('Recovery directory exists without a Git repository: '+str(repo))
            print('Downloading GitHub backup index. Git may ask you to sign in. Training has not started.',flush=True)
            result=subprocess.run(['git','clone','--filter=blob:none','--no-checkout','--single-branch','--depth=1','--branch','arm26-return-36a8b326e351',remote,str(repo)])
            if result.returncode:raise RuntimeError('GitHub clone failed. Keep all original folders and retry after resolving the Git error above.')
        if git('remote','get-url','origin').rstrip('/')!=remote:
            raise ValueError('Unexpected recovery repository origin')
        remote_commit=git('rev-parse','HEAD')
        namespace='arm26_return_task_runs/study_36a8b326e351'
        found=repo/namespace
        found.mkdir(parents=True,exist_ok=True)
        manifest_bytes=git('show',remote_commit+':'+namespace+'/LATEST_MANIFEST.json',binary=True)
        json.loads(manifest_bytes)
        (found/'LATEST_MANIFEST.json').write_bytes(manifest_bytes)
        print('Pinned GitHub backup commit:',remote_commit,flush=True)
        def obtain_object(object_name):
            from pathlib import PurePosixPath
            parts=PurePosixPath(object_name).parts
            if not parts or parts[0]!='objects' or '..' in parts or PurePosixPath(object_name).is_absolute():
                raise ValueError('Unsafe remote object path')
            print('Downloading required backup object:',object_name,flush=True)
            return git('show',remote_commit+':'+namespace+'/'+object_name,binary=True)
    manifest=read(found/'LATEST_MANIFEST.json');files=manifest['files']
    out=Path.home()/'Arm26_Recovered_Qualified_A_36a8b326e351'
    out.mkdir(exist_ok=True)
    def restore_file(name):
        if name not in files:raise FileNotFoundError('Backup has no required file: '+name)
        info=files[name];target=out.joinpath(*Path(name).parts)
        if not target.resolve().is_relative_to(out.resolve()):raise ValueError('Unsafe backup path')
        if target.exists():
            if sha(target)!=info['sha256']:raise ValueError('Different local recovery file already exists: '+str(target))
            return target
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+'.recovering')
        digest=hashlib.sha256()
        try:
            with tmp.open('wb') as stream:
                for chunk in info['chunks']:
                    source=(found/chunk['object']).resolve()
                    if not source.is_relative_to(found.resolve()):raise ValueError('Unsafe object path')
                    data=obtain_object(chunk['object']) if remote_commit is not None else source.read_bytes()
                    if hashlib.sha256(data).hexdigest()!=chunk['sha256']:
                        data=data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
                        if hashlib.sha256(data).hexdigest()!=chunk['sha256']:raise ValueError('Backup chunk checksum mismatch')
                    digest.update(data);stream.write(data)
            if digest.hexdigest()!=info['sha256']:raise ValueError('Recovered file checksum mismatch: '+name)
            os.replace(tmp,target)
        finally:tmp.unlink(missing_ok=True)
        print('RECOVERED AND VERIFIED:',name,flush=True)
        return target
    print('Original path missing. Recovering A preparation only from:',found,flush=True)
    restore_file('PROTOCOL.json');restore_file('seeds/42/PREPARATION.json')
    prep=read(out/'seeds/42/PREPARATION.json')
    from pathlib import PureWindowsPath
    for keyname in ['dense_A','packed_A']:
        parts=PureWindowsPath(prep[keyname]).parts
        if 'seeds' not in parts:raise ValueError('Unexpected checkpoint path')
        relative=Path(*parts[parts.index('seeds'):]).parent
        for file in ['policy.pt','policy_inference.npz','policy_inference.json']:
            restore_file((relative/file).as_posix())
    for file in ['dense_A_qualified_pool.npz','prepared_A_qualified_pool.npz','models/INITIAL_A_MASK.npz']:
        restore_file('seeds/42/'+file)
    (out/'RECOVERY_PROVENANCE.json').write_text(json.dumps(dict(backup_manifest=str(found/'LATEST_MANIFEST.json'),manifest_sha256=sha(found/'LATEST_MANIFEST.json'),remote_commit=remote_commit,original_source_folder=manifest.get('source_folder'),all_restored_files_sha256_verified=True),indent=2),encoding='utf-8')
    return out

def validate_sources(root,old):
    protocol=read(old/'PROTOCOL.json')
    collection=Path(protocol['collection'])
    if sha(collection/'COLLECTION_COMPLETE.json')!=protocol['collection_sha256']:
        raise ValueError('The original PID collection changed. Nothing will be reused.')
    names=['learning.py','flow.py','corrective.py','core/complex_engine.py','core/complex_trajectories.py','core/policy_numpy.py','core/model_geometry_fix.py','core/numerics.py','core/arm26_exosuit.osim']
    for name in names:
        expected=protocol['source_hashes'].get(name)
        if expected is None or sha(root/name)!=expected:raise ValueError('Scientific source differs: '+name)
    prep=read(old/'seeds/42/PREPARATION.json')
    sources={k:relocated_policy(old,prep[k]) for k in ['dense_A','packed_A']}
    for key,path in sources.items():
        for name in ['policy.pt','policy_inference.npz','policy_inference.json']:
            if not (path.parent/name).is_file():raise ValueError('Missing qualified checkpoint: '+str(path.parent/name))
    for name in ['dense_A_qualified_pool.npz','prepared_A_qualified_pool.npz','models/INITIAL_A_MASK.npz']:
        if not (old/'seeds/42'/name).is_file():raise ValueError('Missing preparation data: '+name)
    return protocol,collection,sources

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--previous-study',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();root=a.root.resolve();old=recover_previous(a.previous_study.resolve())
    protocol,collection,sources=validate_sources(root,old)
    # Runtime policy must be applied before importing NumPy or Torch.
    sys.path[:0]=[str(root),str(root/'core')]
    import runtime_setup
    import numpy as np
    import RUN_SEQUENCE as runner
    from complex_engine import write
    output=root/'runs'/datetime.datetime.now().strftime('%Y-%m-%d-Original-Zip_Arm26_Reviewed_ReuseA_%H%M%S_%f')/'study'
    audit=dict(previous_study=str(old),scope='Reuse qualified seed-42 A model weights and training-only preparation pools; all new-task training begins anew with fresh optimizers. This does not resume the failed optimizer.',source_checkpoints={k:dict(path=str(v),sha256=sha(v)) for k,v in sources.items()},collection_sha256=protocol['collection_sha256'],prior_preparation_seconds=read(old/'seeds/42/PREPARATION.json')['seconds'],prior_preparation_excluded_from_new_timings=True)
    OriginalBackup=runner.BackupService
    class ReuseBackup(OriginalBackup):
        def __init__(self,out,source,**kw):
            super().__init__(out,source,**kw)
            write(Path(out)/'CONTINUATION.json',audit)
            shutil.copy2(Path(__file__).resolve(),Path(out)/'CONTINUATION_DRIVER.py')
            v=read(Path(out)/'PROTOCOL.json');v['qualified_A_reuse']=audit;write(Path(out)/'PROTOCOL.json',v)
    original_train=runner.train;original_qualify=runner.qualify
    def reused_train(folder,*pos,**kw):
        key=Path(folder).name
        if key not in ['dense_A','packed_A']:return original_train(folder,*pos,**kw)
        if key=='packed_A':
            with np.load(old/'seeds/42/models/INITIAL_A_MASK.npz',allow_pickle=False) as z:
                masks=kw['masks']
                if set(z.files)!=set(masks) or any(not np.array_equal(z[n],masks[n]) for n in z.files):
                    raise ValueError('Initial PackNet masks differ. No incompatible packed checkpoint reused.')
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        for name in ['policy.pt','policy_inference.npz','policy_inference.json']:shutil.copy2(sources[key].parent/name,folder/name)
        write(folder/'REUSED_PREPARATION.json',dict(source=str(sources[key]),source_sha256=sha(sources[key]),no_training_performed=True))
        print('REUSING QUALIFIED A:',key,sources[key],flush=True)
        return folder/'policy.pt'
    def recheck(args,data,policy,stage,train_a,weights,validation,seed,train,evaluate,backup,masks=None):
        if stage not in ['dense_A','prepared_A']:return original_qualify(args,data,policy,stage,train_a,weights,validation,seed,train,evaluate,backup,masks=masks)
        rows=evaluate(args,data,policy,'A_90','validation',stage+'_reused_check')
        passed=sum(bool(r.get('completed') and r.get('high_accuracy')) for r in rows)
        write(args.out/(stage+'_qualification.json'),[dict(attempt=0,policy=str(policy),passed=passed,total=len(rows),rows=rows,reused_from=str(old))])
        print('REUSED A VALIDATION:',stage,f'{passed}/{len(rows)}',flush=True)
        if not rows or passed!=len(rows):raise RuntimeError('Reused A did not meet the original validation gate. No thresholds relaxed; saved results remain intact.')
        source=old/'seeds/42'/(stage+'_qualified_pool.npz')
        shutil.copy2(source,args.out/(stage+'_qualified_pool.npz'))
        backup(stage+' reused qualification complete')
        return policy,rows
    runner.BackupService=ReuseBackup;runner.train=reused_train;runner.qualify=recheck
    os.environ['ARM26_EARLY_UPDATES']='1,16,64'
    options=argparse.Namespace(collection=collection,out=output,mode='Pilot',seeds=[42],workers=a.workers,epochs_a=protocol['epochs_A'],epochs=protocol['epochs_per_new_task'],prune_epochs=protocol['packnet_retrain_epochs'],fisher_samples=protocol['fisher_samples'],fisher_floor=protocol['fisher_floor'],github_epochs=1,github_min_seconds=120.,no_github=False)
    print('NEW OUTPUT:',output,flush=True)
    print('Reusing initial A preparation only. CUDA and the installed GitHub backup are unchanged.',flush=True)
    runner.run(options)
if __name__=='__main__':main()
