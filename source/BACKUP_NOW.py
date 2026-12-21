"""Retry verification and upload without restarting the simulation."""
import argparse,os,json
from pathlib import Path
from backup_checkpoint import DEFAULT_REMOTE,maybe_backup
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--branch',default=None);p.add_argument('--remote',default=DEFAULT_REMOTE);a=p.parse_args()
root=Path(a.run).resolve()
if not root.is_dir():raise SystemExit('Choose existing output directory.')
prior=json.loads((root/'backup_status.json').read_text(encoding='utf-8')) if (root/'backup_status.json').exists() else {}
branch=a.branch or prior.get('branch')
if not branch:raise SystemExit('Specify --branch arm26-cw-<unique-name>')
os.environ.update(ARM26_RUN_ROOT=str(root),ARM26_BACKUP_REMOTE=a.remote,ARM26_BACKUP_BRANCH=branch)
maybe_backup(root,True)
s=json.loads((root/'backup_status.json').read_text(encoding='utf-8'))
if not s.get('verified'):raise SystemExit('Backup failed; inspect backup_status.json. All local results are preserved.')
print('GITHUB VERIFIED:',s['sha'],flush=True)
