"""Preflight: do a real dedicated-branch write and verify remote tip."""
import argparse,os,json
from pathlib import Path
from backup_checkpoint import DEFAULT_REMOTE,maybe_backup
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--branch',required=True);p.add_argument('--remote',default=DEFAULT_REMOTE);a=p.parse_args()
os.environ.update(ARM26_RUN_ROOT=str(Path(a.out).resolve()),ARM26_BACKUP_REMOTE=a.remote,ARM26_BACKUP_BRANCH=a.branch)
maybe_backup(Path(a.out),True)
s=json.loads((Path(a.out)/'backup_status.json').read_text(encoding='utf-8'))
if not s.get('verified'):raise SystemExit('Remote verification failed. Authenticate Git (gh auth login; gh auth setup-git) and retry.')
print('GITHUB VERIFIED:',s['sha'],flush=True)
