"""Read-only A-before/after-B analysis. No training, OpenSim or checkpoint modification."""
from pathlib import Path
from datetime import datetime
import argparse,csv,hashlib,html,json,os,sys,subprocess
import numpy as np

METHODS=['Fine-tuning','Replay','EWC','PackNet','PN tuned','FT tuned']
COLORS={'Fine-tuning':'#D55E00','Replay':'#21867A','EWC':'#AA4499','PackNet':'#0072B2','PN tuned':'#7148A1','FT tuned':'#81622A'}
def read_snapshot(path):
    raw=path.read_bytes();return json.loads(raw.decode('utf-8-sig')),hashlib.sha256(raw).hexdigest()
def choose_study():
    if os.name=='nt':
        import tkinter as tk
        from tkinter import filedialog
        w=tk.Tk();w.withdraw()
        try:s=filedialog.askopenfilename(title='Select SEQUENCE_RESULTS.json in the saved study',filetypes=[('Saved results','SEQUENCE_RESULTS.json')])
        finally:w.destroy()
        if not s:raise SystemExit('Nothing selected. No files changed.')
        return Path(s).parent
    known=Path.home()/'Arm26_Research/Arm26_Recovery/runs/2026-12-09-Original-Zip_Arm26_Reviewed_Study_151724_806044/study'
    if (known/'SEQUENCE_RESULTS.json').is_file():return known
    raise ValueError('Use --study /full/path/to/study (folder containing SEQUENCE_RESULTS.json)')
def stats(rows):
    completed=[r for r in rows if r['completed'] and r.get('rmse_deg') is not None]
    return dict(n=len(rows),completed=len(completed),passed=sum(bool(r['completed']) and bool(r['high_accuracy']) for r in rows),success=100*sum(bool(r['completed']) and bool(r['high_accuracy']) for r in rows)/len(rows) if rows else None,rmse=float(np.mean([r['rmse_deg'] for r in completed])) if completed else None)
def paired(stages,a,b):
    before=[s for s in stages if s.get('task')==a and int(s.get('stage',-1))==0]
    after=[s for s in stages if s.get('task')==b]
    if len(before)!=1 or len(after)!=1:return None,'Initial A or post-B stage not saved'
    rr=[]
    for st in [before[0],after[0]]:
        rows=[r for r in st['rows'] if r['task']==a]
        if any(r.get('split','test')!='test' for r in rows):return None,'Non-test rows encountered'
        if len({r['episode_id'] for r in rows})!=len(rows):return None,'Duplicate movement identifiers'
        rr.append(rows)
    ids=[{r['episode_id'] for r in rows} for rows in rr]
    if not ids[0] or ids[0]!=ids[1]:return None,'Before/after movement sets differ or are empty; no forgetting score computed'
    return rr,None

def trace_path(study,seed,row):
    rel=Path(str(row.get('folder','')).replace('\\','/'))
    if rel.is_absolute() or '..' in rel.parts:return None
    for base in [study/'seeds'/str(seed),study]:
        path=(base/rel/'signals.csv').resolve()
        if path.is_relative_to(study) and path.is_file():return path
    return None

def load_trace(path):
    if path is None:return None
    with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    keys=['time_s','angle_deg','reference_deg','error_deg']
    if not rows:return None
    if any(k not in rows[0] for k in keys):raise ValueError('Missing trace column: '+str(path))
    values={k:np.array([float(row[k]) for row in rows],float) for k in keys}
    if not all(np.isfinite(v).all() for v in values.values()):raise ValueError('Nonfinite saved trace: '+str(path))
    if np.any(np.diff(values['time_s'])<0):raise ValueError('Non-monotonic trace time: '+str(path))
    return values

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path);p.add_argument('--seed',nargs='+');p.add_argument('--episode',help='Optional explicit matched test movement; default first alphabetical shared ID, not worst case')
    p.add_argument('--all-movements',action='store_true',help='Also plot every matched A movement, one grid per available method')
    p.add_argument('--out',type=Path);p.add_argument('--github',action='store_true',help='After generation, request upload with this study package\'s unchanged BACKUP_NOW.py')
    args=p.parse_args();study=(args.study or choose_study()).resolve()
    if study.is_file():study=study.parent
    data,digest=read_snapshot(study/'SEQUENCE_RESULTS.json')
    protocol,phash=read_snapshot(study/'PROTOCOL.json');tasks=protocol.get('tasks',[])
    if len(tasks)<2:raise ValueError('Protocol does not identify task order')
    a,b=tasks[:2]
    seeds=args.seed or list(data.get('seeds',{}))
    if not seeds:raise ValueError('No seed results saved yet. No report created.')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.size':13,'axes.labelsize':14,'axes.titlesize':15,'legend.fontsize':10,'xtick.labelsize':11,'ytick.labelsize':11})
    out=(args.out or study/'derived_reports'/datetime.now().strftime('A_after_B_%Y-%m-%d_%H%M%S_%f')).resolve()
    # Never overwrite any existing study/result folder.
    if out.exists():raise ValueError('Output already exists; use a new folder')
    out.mkdir(parents=True)
    figures=[];summary=[];warnings=[];provenance=[]
    def save(fig,name,title,caption,pdf):
        fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        figures.append((name,title,caption))
    with PdfPages(out/'A_AFTER_B.pdf') as pdf:
        for seed in seeds:
            if str(seed) not in data['seeds']:warnings.append('Seed '+str(seed)+' not saved');continue
            usable={}
            for method in METHODS:
                pair,error=paired(data['seeds'][str(seed)].get(method,[]),a,b)
                if error:warnings.append(f'Seed {seed} {method}: {error}');continue
                usable[method]=pair
                v0,v1=map(stats,pair)
                summary.append(dict(seed=str(seed),method=method,before=v0,after=v1,forgetting_pp=v0['success']-v1['success'],episode_ids=sorted(r['episode_id'] for r in pair[0])))
            if not usable:continue
            ss=[r for r in summary if r['seed']==str(seed)]
            fig,ax=plt.subplots(figsize=(14,7));ax.axis('off')
            ax.set_title(f'Seed {seed}: {a} before and after learning {b}',pad=20)
            columns=['Method','Before A\npassed / total','After B: A\npassed / total','Success drop\n(pp)','Before A\nRMSE (deg)','After B: A\nRMSE (deg)']
            values=[]
            def rm(v):return f'{v:.3f}' if v is not None else 'No completion'
            for r in ss:values.append([r['method'],f"{r['before']['passed']}/{r['before']['n']} ({r['before']['success']:.1f}%)",f"{r['after']['passed']}/{r['after']['n']} ({r['after']['success']:.1f}%)",f"{r['forgetting_pp']:.1f}",rm(r['before']['rmse']),rm(r['after']['rmse'])])
            for missing in METHODS:
                if missing not in usable:values.append([missing,'Pending / missing','Pending / missing','N/A','N/A','N/A'])
            t=ax.table(cellText=values,colLabels=columns,loc='center',cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(11);t.scale(1,2.5)
            fig.text(.05,.08,'Source experiment complete: '+str(data.get('complete',False))+'. Pending methods: '+(', '.join(m for m in METHODS if m not in usable) or 'none')+'\nSuccess includes all attempted movements. RMSE averages completed movements only.\nOnly identical before/after test movement sets are compared. Missing methods are pending, not zero.\nPercentages measure tracking gates, not whether the curve visually resembles the reference.',fontsize=11)
            save(fig,'summary_seed'+str(seed),'All-movement comparison',f'After learning {b}, test {a} with frozen post-B checkpoints and no adaptation. PackNet results use the saved task-A inference evaluation. This is not the final post-C comparison.',pdf)
            fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
            x=np.arange(len(ss));width=.36
            for ax,key in zip(axes,['success','rmse']):
                for offset,phase,color,label in [(-width/2,'before','#808c99','Before B'),(width/2,'after','#176a75','After B')]:
                    vals=[r[phase][key] if r[phase][key] is not None else np.nan for r in ss]
                    ax.bar(x+offset,vals,width,color=color,label=label)
                ax.set_xticks(x,[r['method'] for r in ss],rotation=15);ax.grid(axis='y',alpha=.2);ax.legend()
            axes[0].set(ylabel='A tracking success (%)',ylim=(0,110),title='Old-task success')
            axes[1].set(ylabel='Completed-movement A RMSE (deg)',title='Continuous tracking error')
            save(fig,'bars_seed'+str(seed),'Retention across all A movements','No uncertainty bars are inferred from one seed. Incomplete trajectories are never assigned zero error. A zero success rate does not mean zero useful movement.',pdf)
            if args.all_movements:
                for method,pair in usable.items():
                    ids=sorted(r['episode_id'] for r in pair[0]);cols=3;nr=int(np.ceil(len(ids)/cols))
                    fig,axes=plt.subplots(nr,cols,figsize=(15,3*nr),squeeze=False,layout='constrained');drawn=0
                    for ax,eid in zip(axes.flat,ids):
                        entries=[]
                        for rr in pair:
                            row=next(r for r in rr if r['episode_id']==eid);entries.append((row,load_trace(trace_path(study,seed,row))))
                        available=[t for _,t in entries if t is not None]
                        if available:
                            ref=max(available,key=lambda t:t['time_s'][-1]);ax.plot(ref['time_s'],ref['reference_deg'],'k--',label='Reference',lw=1.2)
                            for j,(row,t) in enumerate(entries):
                                if t is not None:ax.plot(t['time_s'],t['angle_deg'],color='#808c99' if j==0 else COLORS[method],ls=':' if j==0 else '-',label='Before B' if j==0 else 'After B',lw=1.4)
                            drawn+=1
                        else:ax.text(.5,.5,'Trace unavailable',transform=ax.transAxes,ha='center')
                        after=entries[1][0];ax.set(title=eid+'\nAfter B: '+('PASS' if after['high_accuracy'] and after['completed'] else 'FAIL'),xlabel='Time (s)',ylabel='Angle (deg)');ax.grid(alpha=.2)
                    for ax in list(axes.flat)[len(ids):]:ax.axis('off')
                    if drawn:
                        handles,legend=next(ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0]);fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.5,1.02),ncol=3)
                        name='all_movements_'+method.replace('-','_').replace(' ','_')+'_seed'+str(seed)
                        save(fig,name,method+': every matched A movement','Every paired A movement is shown, including failures. Reference: black dashed; pre-B controller: gray dotted; post-B controller: colored solid. Axis ranges can differ between panels. Pass/fail uses saved source metrics. No movement is selected by performance.',pdf)
                    else:plt.close(fig)
            common=set.intersection(*[{r['episode_id'] for r in pair[0]} for pair in usable.values()])
            if not common:warnings.append(f'Seed {seed}: no movement shared across available methods');continue
            episode=args.episode or sorted(common)[0]
            if episode not in common:raise ValueError('Requested episode not shared by all available before/after pairs: '+episode)
            traces={}
            for method,pair in usable.items():
                traces[method]=[]
                for phase,rows in zip(['before','after'],pair):
                    row=next(r for r in rows if r['episode_id']==episode);path=trace_path(study,seed,row);trace=load_trace(path)
                    traces[method].append((row,trace))
                    provenance.append(dict(seed=str(seed),method=method,phase=phase,episode_id=episode,path=str(path) if path else None,sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path else None))
            alltraces=[t for pairs in traces.values() for _,t in pairs if t is not None]
            if not alltraces:warnings.append(f'Seed {seed}: signals.csv missing; only summary plots generated');continue
            reference=max(alltraces,key=lambda t:t['time_s'][-1])
            for t in alltraces:
                mask=(t['time_s']>=reference['time_s'][0])&(t['time_s']<=reference['time_s'][-1])
                if mask.any() and np.max(np.abs(t['reference_deg'][mask]-np.interp(t['time_s'][mask],reference['time_s'],reference['reference_deg'])))>.05:
                    raise ValueError('Saved references differ; refusing unmatched trace overlay: '+episode)
            fig,axes=plt.subplots(len(usable),2,figsize=(14,3*len(usable)+1),sharex=True,sharey=True,squeeze=False,layout='constrained')
            for i,(method,pairs) in enumerate(traces.items()):
                for j,(row,t) in enumerate(pairs):
                    ax=axes[i,j];ax.plot(reference['time_s'],reference['reference_deg'],'k--',lw=1.7,label='Reference')
                    if t is not None:ax.plot(t['time_s'],t['angle_deg'],color=COLORS[method],lw=1.7,label=method+(' (incomplete)' if not row['completed'] else ''))
                    else:ax.text(.5,.5,'Saved trace unavailable',transform=ax.transAxes,ha='center')
                    ax.set(title=method+(' - before B' if j==0 else ' - after B'),ylabel='Elbow angle (deg)');ax.grid(alpha=.2);ax.legend()
            for ax in axes[-1]:ax.set_xlabel('Time (s)')
            fig.suptitle(f'Seed {seed}: {episode} | same movement, same angle scale',fontsize=16)
            save(fig,'tracking_seed'+str(seed),'Matched A trajectory before and after B','Each row is one method. The first alphabetically shared A test movement is shown unless --episode explicitly specifies another. Selection is not based on which method fails. Incomplete traces stop at their recorded time; the reference is the longest available saved reference.',pdf)
            fig,ax=plt.subplots(figsize=(13,5),layout='constrained')
            for method,pairs in traces.items():
                for j,(row,t) in enumerate(pairs):
                    if t is not None:ax.plot(t['time_s'],t['error_deg'],color=COLORS[method],ls='--' if j==0 else '-',alpha=.55 if j==0 else 1,label=method+(' before B' if j==0 else ' after B'))
            ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Time (s)',ylabel='Signed tracking error (deg)',title='Dashed: before B | solid: after B');ax.legend(ncol=2);ax.grid(alpha=.2)
            save(fig,'errors_seed'+str(seed),'Tracking error on the same A trajectory','Full saved signed-error traces are shown. The success gate is defined by the source protocol and may exclude initial holding periods; use the saved metrics table for pass/fail.',pdf)
    if not summary:
        raise RuntimeError('No complete A-before/post-B result pairs available. Existing study is unchanged. Re-run this reporting script after those evaluations are saved.')
    columns=['seed','method','before_passed','before_total','before_success_percent','after_passed','after_total','after_success_percent','forgetting_pp','before_completed_rmse_deg','after_completed_rmse_deg']
    with (out/'SUMMARY.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for r in summary:writer.writerow([r['seed'],r['method'],r['before']['passed'],r['before']['n'],r['before']['success'],r['after']['passed'],r['after']['n'],r['after']['success'],r['forgetting_pp'],r['before']['rmse'],r['after']['rmse']])
    manifest=dict(study=str(study),task_A=a,task_B=b,results_complete=data.get('complete',False),source_results_sha256=digest,source_protocol_sha256=phash,seeds=seeds,summary=summary,warnings=warnings,traces=provenance,selection='First alphabetically shared test movement; override only through explicit --episode',note='Read-only saved-result analysis. No training, simulation, inference-mask changes, source metric edits or method ranking imposed.')
    (out/'PROVENANCE.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    parts=['<!doctype html><meta charset="utf-8"><title>A after B tracking</title><style>body{font:17px Arial;max-width:1200px;margin:35px auto;padding:0 20px;color:#233245}img{width:100%;height:auto}h1,h2{color:#14334e}p{line-height:1.5}.warning{background:#fff3d5;padding:15px}</style><h1>A before and after learning B</h1>',f'<p>Task order: {html.escape(a)} → {html.escape(b)}. Frozen post-B checkpoints; no retraining. Source experiment complete: {data.get("complete",False)}. This report is a snapshot of saved results, not a claim that the full run has finished.</p>']
    if warnings:parts.append('<div class="warning">'+'<br/>'.join(html.escape(w) for w in warnings)+'</div>')
    for name,title,caption in figures:parts.append(f'<h2>{html.escape(title)}</h2><img src="{name}.png"><p>{html.escape(caption)}</p>')
    parts.append('<p>Read SUMMARY.csv for exact numbers and PROVENANCE.json for source hashes. Failure to meet a tracking threshold is not equivalent to complete inability to move or track.</p>')
    (out/'REPORT.html').write_text('\n'.join(parts),encoding='utf-8')
    print('REPORT:',out/'REPORT.html');print('PDF:',out/'A_AFTER_B.pdf');print(f'Method/seed comparisons: {len(summary)} | Pending/warnings: {len(warnings)} | No training or simulation started.')
    if args.github:
        source=next((parent for parent in study.parents if (parent/'BACKUP_NOW.py').is_file()),None)
        if source is None:raise FileNotFoundError('Existing BACKUP_NOW.py not found; report remains saved locally')
        logfile=out/'GITHUB_UPLOAD.log'
        with logfile.open('w',encoding='utf-8') as log:code=subprocess.run([sys.executable,'-u',str(source/'BACKUP_NOW.py'),'--run',str(study)],cwd=source,stdout=log,stderr=subprocess.STDOUT).returncode
        print('GitHub backup command completed.' if code==0 else 'GitHub backup failed; report preserved. See '+str(logfile))
if __name__=='__main__':
    try:main()
    except Exception as exc:print('REPORT NOT COMPLETE:',exc,file=sys.stderr);raise SystemExit(1)
