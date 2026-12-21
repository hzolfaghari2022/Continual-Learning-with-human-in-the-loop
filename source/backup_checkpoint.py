"""Non-destructive authenticated Git backup for the dedicated research branch."""
import argparse, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
DEFAULT_REMOTE="https://github.com/hzolfaghari2022/Continual-Learning-with-human-in-the-loop.git"

def maybe_backup(out,force=False):
    remote=os.getenv('ARM26_BACKUP_REMOTE')
    branch=os.getenv('ARM26_BACKUP_BRANCH')
    root=Path(os.environ.get('ARM26_RUN_ROOT',str(out))).resolve()
    root.mkdir(parents=True,exist_ok=True)
    status_file=root/'backup_status.json'
    if not remote:
        if force:
            status_file.write_text(json.dumps({'verified':False,'disabled':True,'reason':'No authenticated remote configured'},indent=2),encoding='utf-8')
            print('Git backup disabled; results remain local.',flush=True)
        return
    if not branch or not branch.startswith('arm26-cw-'):
        raise ValueError('Use a dedicated ARM26_BACKUP_BRANCH starting arm26-cw-')
    prior=json.loads(status_file.read_text(encoding='utf-8')) if status_file.exists() else {}
    if not force and time.time()-prior.get('last_attempt',0)<120:return
    status={'last_attempt':time.time(),'verified':False,'branch':branch,'remote':remote}
    try:
        b=root/'_backup_git';b.mkdir(exist_ok=True)
        env=os.environ.copy();env.update(GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='Never')
        def git(*args):
            return subprocess.check_output(['git','-C',str(b),*args],stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env,timeout=120).strip()
        if not (b/'.git').exists():
            git('init','-b',branch);git('remote','add','origin',remote)
        if git('remote','get-url','origin')!=remote or git('symbolic-ref','--short','HEAD')!=branch:
            raise ValueError('Existing local backup remote or branch differs; use fresh run directory.')
        remote_ref='refs/heads/'+branch
        refs=git('ls-remote','origin',remote_ref)
        if refs:
            remote_sha=refs.split()[0]
            # Reuse the dedicated branch's actual history; never force-push or
            # clone the enormous main branch. A previously backed-up branch
            # contains only these research snapshots.
            git('fetch','--depth=1','origin',remote_ref)
            try:local_sha=git('rev-parse','HEAD')
            except subprocess.CalledProcessError:local_sha=None
            if local_sha!=remote_sha:
                git('reset','--mixed','FETCH_HEAD')
        sources=Path(__file__).resolve().parent
        files=[p for p in sources.glob('*.py')]+list(sources.glob('*.sbatch'))+list(sources.glob('*.md'))+list(sources.glob('requirements.txt'))+list((sources/'core').rglob('*.py'))+list((sources/'core').rglob('*.osim'))+list((sources/'core'/'Geometry').glob('*.vtp'))
        files += [p for h in root.glob('heads*') for p in h.rglob('*') if p.is_file() and not any(x.startswith('rollouts') or x=='validation_candidates' for x in p.parts) and p.suffix in ('.pt','.npz','.json','.marker')]
        files += [p for p in [root/'report.html',root/'summary.json',root/'report_hybrid.html',root/'summary_hybrid.json',root/'cuda_preflight.json',root/'rollout_progress_direct.json',root/'rollout_progress_hybrid.json'] if p.exists()]
        manifest={}
        for p in files:
            rel='results/'+str(p.relative_to(root)) if p.is_relative_to(root) else 'source/'+str(p.relative_to(sources))
            target=b/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            manifest[rel]=hashlib.sha256(target.read_bytes()).hexdigest()
        (b/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        git('add','source','results','manifest.json') if (b/'results').exists() else git('add','source','manifest.json')
        if git('status','--porcelain'):
            # This identity describes the automated commit, not the user.
            git('-c','user.name=Arm26 experiment backup','-c','user.email=arm26-backup@localhost','commit','-m','Arm26 checkpoint '+time.strftime('%Y-%m-%d %H:%M:%S'))
        sha=git('rev-parse','HEAD')
        git('push','origin','HEAD:'+remote_ref)
        remote_sha=git('ls-remote','origin',remote_ref).split()[0]
        if remote_sha!=sha:raise RuntimeError('Remote tip differs from local commit')
        status.update(verified=True,sha=sha,files=len(manifest))
    except Exception as exc:
        status['error']=getattr(exc,'output',None) or str(exc)
    status_file.write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('Git backup:',status,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--remote',default=None);p.add_argument('--branch',default=None)
    a=p.parse_args()
    if a.remote:os.environ['ARM26_BACKUP_REMOTE']=a.remote
    if a.branch:os.environ['ARM26_BACKUP_BRANCH']=a.branch
    os.environ['ARM26_RUN_ROOT']=str(Path(a.out).resolve())
    maybe_backup(Path(a.out),True)
    s=json.loads((Path(a.out)/'backup_status.json').read_text(encoding='utf-8'))
    raise SystemExit(0 if s.get('verified') or s.get('disabled') else 1)
