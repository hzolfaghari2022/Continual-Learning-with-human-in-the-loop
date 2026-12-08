"""Repair the report reader and rebuild saved reports. Never trains or simulates."""
import argparse
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    root, study = args.root.resolve(), args.study.resolve()
    if not (root / 'study/sequence_report.py').is_file():
        raise SystemExit('Wrong code folder: study/sequence_report.py is missing')
    for name in ['SEQUENCE_RESULTS.json', 'SEQUENCE_LEARNING.json']:
        obj = read_json(study / name)
        if obj.get('complete') is not True:
            raise SystemExit(name + ' is not complete. No files changed; do not retrain.')
    for name in ['PROTOCOL.json', 'SELECTION.json', 'VALIDATION_GRID.json']:
        read_json(study / name)
    protected = {name: hashlib.sha256((study/name).read_bytes()).hexdigest()
                 for name in ['SEQUENCE_RESULTS.json', 'SEQUENCE_LEARNING.json']}
    sys.path[:0] = [str(root), str(root/'core')]
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import runtime_setup
    import study.sequence_report as report

    # Some calls pass (directory, name), while the failing settings call
    # passes a complete path. Support both without modifying installed code.
    def compatible_read(path, name=None):
        return read_json(Path(path) if name is None else Path(path)/name)
    report.read = compatible_read
    source = inspect.getsource(report.build)
    marker = '    # Render HTML/PDF/Overleaf from the same measured tables and captions.'
    if (study/'CONTINUATION.json').exists():
        if source.count(marker) != 1:
            raise SystemExit('Unexpected report builder. No training or tests were run.')
        note = ("    overview+=' Continuation: initial A preparation reused saved weights and training-only corrective labels from an earlier run. Prior preparation time is excluded from the new run timings; provenance is in CONTINUATION.json. The original accuracy gates remain enforced.'\n")
        exec(compile(source.replace(marker, note+marker), '<report_reader_repair>', 'exec'), report.__dict__)
    print('Verified complete saved evaluations. Rebuilding reports only...', flush=True)
    report.build(study)
    for name, digest in protected.items():
        if hashlib.sha256((study/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Saved evaluation file changed unexpectedly: '+name)
    for name in ['REPORT.html', 'REPORT.pdf', 'OVERLEAF_REPORT.zip']:
        if not (study/name).is_file() or (study/name).stat().st_size == 0:
            raise RuntimeError('Missing report: '+name)
    state_path = study/'STATE.json'
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if state_path.exists():
        shutil.copy2(state_path, study/('STATE_before_report_repair_'+stamp+'.json'))
    state = dict(status='complete', seeds=read_json(study/'PROTOCOL.json')['seeds'],
                 report=str(study/'REPORT.html'), report_repair='Reader accepts a full path or directory plus filename; evaluations unchanged')
    tmp = study/'STATE.report_repair.tmp'
    tmp.write_text(json.dumps(state, indent=2), encoding='utf-8')
    os.replace(tmp, state_path)
    shutil.copy2(Path(__file__).resolve(), study/'REPORT_REPAIR_DRIVER.py')
    print('REPORT:', study/'REPORT.html', flush=True)
    print('PDF:', study/'REPORT.pdf', flush=True)
    print('OVERLEAF:', study/'OVERLEAF_REPORT.zip', flush=True)
    print('Uploading completed reports to GitHub...', flush=True)
    result = subprocess.run([sys.executable, '-u', '-X', 'utf8', str(root/'BACKUP_NOW.py'), '--run', str(study)], cwd=root)
    if result.returncode:
        raise SystemExit('Reports are complete and preserved. GitHub retry failed; run BACKUP_NOW.py --run with the same study folder. Do not retrain.')
    print('DONE: reports rebuilt and GitHub backup command succeeded. No training or simulation repeated.', flush=True)


if __name__ == '__main__':
    main()
