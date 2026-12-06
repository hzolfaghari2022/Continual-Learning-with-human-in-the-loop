"""Four isolated PID observer tests. Never modifies installed study source or trains an NN."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,os,subprocess,sys,time,traceback


def alter_source(source,disable_geometry=False):
    if not disable_geometry:return source
    changes={
        'arms=path_moment_arms(o,model,state,el,cable,mus);arm=float(arms[0])':'arms=None;arm=None',
        "if arm<.005:":"if arm is not None and arm<.005:",
        "r['human_muscle_torque_Nm']=float(sum(float(arms[i+1])*r[name+'_tendon_force_N'] for i,name in enumerate(MUSCLES)))":"r['human_muscle_torque_Nm']=None",
        'assistance_torque_Nm=arm*actual':'assistance_torque_Nm=None'
    }
    for old,new in changes.items():
        if source.count(old)!=1:raise RuntimeError('Diagnostic source differs from expected Advisor7.1; no installed files changed: '+old[:60])
        source=source.replace(old,new,1)
    compile(source,'diagnostic_engine','exec')
    return source


def worker(args):
    root=args.root.resolve();sys.path[:0]=[str(root),str(root/'core')]
    import runtime_setup
    original=root/'core/complex_engine.py'
    source=alter_source(original.read_text(encoding='utf-8-sig'),args.disable_geometry)
    namespace=dict(__file__=str(original),__name__='native_observer_diagnostic')
    exec(compile(source,str(original),'exec'),namespace)
    code=namespace['run_episode'](args.worker)
    status_file=args.worker/'status.json'
    if status_file.exists():
        status=json.loads(status_file.read_text(encoding='utf-8-sig'))
        status['diagnostic_original_teacher_acceptance']=status.get('accepted_for_imitation',False)
        status['accepted_for_imitation']=False
        status['diagnostic_only']=True
        namespace['write'](status_file,status)
    return code


def main(args):
    root=args.root.resolve()
    if not (root/'CHECK_NUMERICS.py').is_file():raise ValueError('Select the installed Advisor7.1 code folder')
    sys.path[:0]=[str(root),str(root/'core')]
    from complex_engine import read,write,sha
    # Locate the specific failed regression already saved on the workstation.
    files=list((root/'runs').glob('*/physics_check/RungeKuttaMerson/A_90_B_e70_train_01/coarse/settings.json'))
    if not files:raise FileNotFoundError('The saved RungeKuttaMerson regression settings were not found')
    settings=max(files,key=lambda p:p.stat().st_mtime);base=read(settings)
    if base['reference_sha256']!='7f42ca6d0494ecb6049300bbde2b3b81b27188dc675e18964d5899626c745c5c':raise ValueError('Unexpected reference; no diagnostic was started')
    output=root/'runs'/datetime.datetime.now().strftime('%Y-%m-%d-Original-Zip_Native_Observer_Diagnostic_%H%M%S_%f')
    output.mkdir(parents=True)
    original=root/'core/complex_engine.py';digest=sha(original)
    Path(output/'DIAGNOSTIC_SOURCE.py').write_bytes(Path(__file__).read_bytes())
    write(output/'PROTOCOL.json',dict(kind='PID_observer_diagnostic_only',source_settings=str(settings),source_sha256=digest,reference_sha256=base['reference_sha256'],changes='Observer calls only; reference, duration, control dt, PID gains, mass, strength, cable limit and solver settings preserved',note='No generated trials are accepted as training data. Geometry-disabled tests omit derived geometry fields and their moment-arm guard; they do not validate geometry feasibility.'))
    print('DIAGNOSTIC OUTPUT:',output,flush=True)
    print('No collection or NN training will be started. Installed source files remain unchanged.',flush=True)
    results=[]
    for name,probes,geometry in [('baseline',True,True),('without_counterfactual_probes',False,True),('without_geometry_logging',True,False),('without_both',False,False)]:
        folder=output/name;folder.mkdir()
        cfg=dict(base);cfg['collect_probes']=probes;cfg['compact_export']=False;cfg['live_viewer']=False;cfg['save_plots']=False
        write(folder/'settings.json',cfg)
        command=[sys.executable,'-u','-X','utf8',str(Path(__file__).resolve()),'--root',str(root),'--worker',str(folder)]
        if not geometry:command.append('--disable-geometry')
        print('\nTEST:',name,flush=True)
        with (folder/'WORKER.log').open('w',encoding='utf-8') as log:
            process=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT);start=time.monotonic();last=-1;timed_out=False
            while process.poll() is None:
                if time.monotonic()-start>180:
                    process.terminate();process.wait();timed_out=True;break
                try:
                    progress=read(folder/'episode_progress.json');pct=int(100*progress['simulation_time_s']/progress['duration_s'])
                    if pct>=last+20:print(f'  {pct}% of this test',flush=True);last=pct
                except (OSError,ValueError,KeyError):pass
                time.sleep(.5)
        status=read(folder/'status.json') if (folder/'status.json').exists() else {}
        last_time=None
        signal=folder/'signals.csv'
        if signal.exists():
            with signal.open(newline='') as f:
                for row in csv.DictReader(f):last_time=float(row['time_s'])
        result=dict(test=name,completed=status.get('status')=='completed' and process.returncode==0,returncode=process.returncode,timed_out=timed_out,last_recorded_time_s=last_time,original_tracking_gate=status.get('tracking_passed'),failure_category=status.get('failure_category'),error=status.get('error'))
        results.append(result);write(output/'DIAGNOSTIC_SUMMARY.json',dict(complete=False,tests=results))
        print('  Completed:',result['completed'],'| last recorded time:',last_time,'| timeout:',timed_out,flush=True)
        if sha(original)!=digest:raise RuntimeError('Installed engine source changed during diagnostic; preserve outputs')
    write(output/'DIAGNOSTIC_SUMMARY.json',dict(complete=True,tests=results,interpretation='Differences between these tests isolate observer calls, not CL efficacy. A completed diagnostic does not validate the original full study.'))
    import html
    page='<html><body style="font:18px Arial;margin:35px"><h1>PID observer diagnostic</h1><p>Diagnostic only. No CL result or accepted training data.</p><table border="1" cellpadding="10"><tr><th>Test</th><th>Completed</th><th>Last time (s)</th><th>Timeout</th></tr>'
    for r in results:page+='<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ['test','completed','last_recorded_time_s','timed_out'])+'</tr>'
    page+='</table><p>Full traces, muscle-force values and state trajectories are preserved in each test folder.</p></body></html>'
    (output/'REPORT.html').write_text(page,encoding='utf-8')
    from study.backup_service import BackupService
    BackupService(output,root).finish('native observer diagnostic completed')
    print('\nSUMMARY:',output/'DIAGNOSTIC_SUMMARY.json',flush=True)
    print(json.dumps(results,indent=2),flush=True)
    return 0

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--worker',type=Path);parser.add_argument('--disable-geometry',action='store_true');args=parser.parse_args()
    raise SystemExit(worker(args) if args.worker else main(args))
