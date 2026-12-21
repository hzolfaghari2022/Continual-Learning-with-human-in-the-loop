"""Standalone HTML with raw machine-readable companion JSON and PNG-free plots."""
import argparse,json,base64,io,html,statistics
from pathlib import Path
import numpy as np
trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Report generation reads saved results; it does not need PyTorch or OpenSim.
METHODS=['Fine-tuning','Replay','EWC','PackNet']
def dump(path, obj):
    path=Path(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    temp.replace(path)
def get(p):return json.loads(p.read_text())
def fmt(x):return '—' if x is None else f'{x:.3f}'
def stat(x):
    vals=[v for v in x if v is not None]
    return '—' if not vals else f'{np.mean(vals):.3f} ± {np.std(vals,ddof=1):.3f}' if len(vals)>1 else fmt(vals[0])
def fightml(fig):
    b=io.BytesIO();fig.tight_layout();fig.savefig(b,format='png',dpi=125);plt.close(fig)
    return '<img alt="Result plot" src="data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()+'">'
def table(headers,rows):
    return '<table><thead><tr>'+''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(z))}</td>' for z in r)+'</tr>' for r in rows)+'</tbody></table>'
def auc(curves):return float(trapezoid([r['success'] for r in curves],x=[r['step'] for r in curves])/(curves[-1]['step']-curves[0]['step']))
def report(root,controller="direct"):
  sections=[]; summary={}
  if controller=='hybrid':
    sections.append('<h2>Controlled hybrid experiment</h2><p>Unchanged frozen neural networks supply nominal forces at zero tracking error, with identical fixed PID-style feedback applied to every method (120, 22, 15 acceleration gains divided by nominal training gain 0.32). No expert force, model inverse dynamics, or weight updates during evaluation. This is NOT the pure neural-controller result.</p><p><a href="report.html">Neural-only report</a></p>')
  else:
    sections.append('<h2>Neural-only controller</h2><p>Pure frozen neural cable force. <a href="report_hybrid.html">Separate shared-feedback experiment (if evaluated)</a>.</p>')
  teachers=[get(p) for p in (root/'teacher').rglob('status.json')]
  if teachers:
    rows=[]
    for t in ['A_90','B_60','C_30','D_45']:
      ts=[q for q in teachers if q.get('episode_id','').startswith(t)]
      rows.append([t,len(ts),sum(bool(q.get('accepted_for_imitation')) for q in ts),stat([(q.get('motion_only') or {}).get('rmse_deg') for q in ts]),sum(q.get('instantaneous_teacher_probe_count',0) for q in ts),fmt(sum(q.get('wall_seconds',0) for q in ts))])
    sections.append('<h2>PID demonstration collection</h2>'+table(['Task','Episodes','Accepted','Motion RMSE (deg)','Training probes','CPU seconds'],rows))

  for dest in sorted(root.glob('heads*')):
    if not (dest/'results.json').exists():continue
    results=get(dest/'results.json');env=get(dest/'environment.json');order=env['order'];tuning=get(dest/'tuning.json')
    sections.append(f'<h2>{dest.name}: {len(results)//4} seeds, {env["device"]}, {env["steps"]} updates/task</h2>')
    sections.append('<p>Force imitation success: an entire hold-out demonstration has force RMSE ≤15 N; not robotic tracking success. Mean ± sample SD across network seeds (same physical test set). AUC uses five measurements, undefined when baseline AUC is 1. The final task contributes zero to forgetting, as in Section 4.1.</p>')
    rows=[]; raw=[]
    for method in METHODS:
      rr=[r for r in results if r['method']==method];ft=[];new=[];mae=[]
      for r in rr:
        vals=[]
        for t,rec in enumerate(r['records']):
          baseline=get(dest/f'seed{r["seed"]}'/f'baseline{t}'/'result.json')
          b=auc(baseline['records'][0]['curves']);v=auc(rec['curves']);vals.append((v-b)/(1-b) if b<1-1e-12 else None)
        valid=[v for v in vals if v is not None];ft.append(float(np.mean(valid)) if valid else None)
        new.append(float(np.mean([v['retention'][i]['success'] for i,v in enumerate(r['records'])])))
        mae.append(float(np.mean([v['retention'][i]['rmse_N'] for i,v in enumerate(r['records'])])))
        raw.append(dict(method=method,seed=r['seed'],force_forward_transfer_by_task=vals,force_success=r['final_success'],force_forgetting=r['forgetting'],force_rmse_N=r['final_rmse_N'],new_task_rmse_N=mae[-1]))
      rows.append([method,stat([r['final_success'] for r in rr]),stat([r['forgetting'] for r in rr]),stat(ft),stat(new),stat(mae),stat([r['final_rmse_N'] for r in rr]),stat([r['runtime_s'] for r in rr])])
    sections.append('<h3>Table 1 analogue — offline imitation only</h3>'+table(['Method','Final success','Forgetting','Forward transfer','Acquisition success','Acquisition RMSE (N)','Final RMSE (N)','Train time (s)'],rows))
    fig,axes=plt.subplots(1,3,figsize=(13,3.6));colors=['#8996A5','#377BA8','#C68B34','#147D68']
    for ax,key,title in zip(axes,['force_success','force_forgetting','force_forward_transfer_by_task'],['Offline final success','Offline forgetting','Offline forward transfer']):
      vals=[]
      for m in METHODS:
        z=[r[key] for r in raw if r['method']==m]
        if key=='force_forward_transfer_by_task':z=[np.mean([v for v in a if v is not None]) for a in z if any(v is not None for v in a)]
        vals.append(z)
      means=[np.mean(v) if v else np.nan for v in vals];sd=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals]
      ax.bar(range(4),means,color=colors,yerr=sd,capsize=3);ax.set(xticks=range(4),xticklabels=METHODS,title=title);ax.tick_params(axis='x',rotation=25)
      for i,v in enumerate(means):
        if np.isfinite(v):ax.text(i,v,f'{v:.3f}',ha='center',va='bottom',fontweight='bold')
    sections.append('<h4>Offline comparisons — mean ± sample SD</h4>'+fightml(fig))
    sections.append('<h3>Validation search (all trials)</h3>'+table(['Method','LR, EWC λ, replay ratio, keep, retrain fraction','Final validation RMSE (N)','Offline success','Physical passes (shortlist)','Physical completions','Selected'],[[r['method'],r['params'],fmt(r['rmse']),fmt(r['success']),str(r['physical']['passed'])+'/'+str(r['physical']['n']) if 'physical' in r else '—',str(r['physical']['completed'])+'/'+str(r['physical']['n']) if 'physical' in r else '—','Yes' if r['params']==tuning['selected'][r['method']] else 'No'] for r in tuning['trials']]))
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for t,ax in enumerate(axes.flat):
      for method in METHODS:
        curves=np.array([[c['rmse_N'] for c in r['records'][t]['curves']] for r in results if r['method']==method]);steps=[c['step'] for c in results[0]['records'][t]['curves']]
        ax.plot(steps,curves.mean(0),label=method);ax.fill_between(steps,curves.mean(0)-curves.std(0),curves.mean(0)+curves.std(0),alpha=.12)
      baseline_curves=np.array([[v['rmse_N'] for v in get(dest/f'seed{r["seed"]}'/f'baseline{t}'/'result.json')['records'][0]['curves']] for r in results if r['method']==METHODS[0]])
      ax.plot(steps,baseline_curves.mean(0),'k--',label='Single task')
      ax.set(title=order[t],xlabel='Updates',ylabel='Force RMSE (N)');ax.set_yscale('log');ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8);sections.append('<h3>New-task learning</h3>'+fightml(fig))
    fig,axes=plt.subplots(1,4,figsize=(13,3.6))
    for method,ax in zip(METHODS,axes):
      mats=[]
      for r in results:
        if r['method']!=method:continue
        m=np.full((4,4),np.nan)
        for i,rec in enumerate(r['records']):
          for j,x in enumerate(rec['retention']):m[i,j]=x['rmse_N']
        mats.append(m)
      m=np.array(mats).mean(0); im=ax.imshow(m,cmap='viridis',vmin=0,vmax=25)
      for i,j in zip(*np.where(np.isfinite(m))):ax.text(j,i,f'{m[i,j]:.1f}',ha='center',va='center',color='white' if m[i,j]<14 else 'black',fontsize=8)
      ax.set(title=method,xticks=range(4),yticks=range(4),xticklabels=order,yticklabels=order,xlabel='Task',ylabel='Stage');ax.tick_params(axis='x',rotation=45)
    sections.append('<h3>Retention — mean force RMSE (N)</h3>'+fightml(fig))
    rr=results[0]['records'];caps=[]
    for m in METHODS:
      r=next(r for r in results if r['method']==m)
      for rec in r['records']:
        for c in rec['parameters']:
          caps.append([m,rec['task'],c['phase'],c['total'],f"{100*c['trainable']/c['total']:.1f}%",f"{100*c['frozen']/c['total']:.1f}%",f"{100*c['occupied_managed']/c['managed']:.1f}%",f"{100*c['available_managed']/c['managed']:.1f}%"])
    sections.append('<h3>Parameter allocation (first seed; managed weights only for occupancy)</h3>'+table(['Method','Task','Phase','Total','Trainable','Frozen','Occupied','Available'],caps))
    physical=[]
    for s in sorted((dest/('rollouts' if controller=='direct' else 'rollouts_hybrid')).glob('seed*/*/stage*/*/*/status.json')):
      st=get(s);parts=s.relative_to(dest/('rollouts' if controller=='direct' else 'rollouts_hybrid')).parts
      if st['status']=='running':continue
      physical.append(dict(seed=int(parts[0][4:]),method=parts[1],stage=int(parts[2][5:]),snapshot=parts[3],episode=parts[4],status=st['status'],failure_category=('envelope' if 'outside independently checked' in st.get('error','') else st.get('failure_category')),success=bool(st.get('tracking_passed')),rmse_deg=(st.get('motion_only') or {}).get('rmse_deg'),frozen_verified=st.get('frozen_weights_verified',False),runtime_s=st.get('wall_seconds'),path=str(s.parent.relative_to(root))))
    sections.append('<h3>OpenSim closed-loop policy evaluation</h3><p>Failure and incomplete rollouts count as unsuccessful. RMSE for failed runs is partial and is not averaged with completed-trajectory RMSE. A partial snapshot is not a definitive Table 1 physical result. Only complete matched seed/task sets support a physical comparison.</p>')
    rows=[]
    for m in METHODS:
      rec=[r for r in physical if r['method']==m and r['stage']==3 and r['snapshot'].startswith('task')]
      complete=[r for r in rec if r['status']=='completed'];rows.append([m,len(rec),len(complete),sum(r['success'] for r in rec),stat([r['rmse_deg'] for r in complete]),sum(r['frozen_verified'] for r in rec),sum(r.get('failure_category')=='envelope' for r in rec)])
    sections.append(table(['Method','Final evaluations observed','Completed','Passed','Completed RMSE (deg)','Hash verified','Envelope failures'],rows))
    phys_rows=[]
    for m in METHODS:
      for i in range(4):
        r=[z for z in physical if z['method']==m and z['stage']==i and z['snapshot']==f'task{i}']
        phys_rows.append([m,order[i],len(r),sum(z['success'] for z in r),sum(z['status']=='completed' for z in r)])
    sections.append('<h4>Physical new-task acquisition</h4>'+table(['Method','Task','Observed','Passed','Completed'],phys_rows))
    # Strict physical metrics only for complete seed test coverage, including optional intermediate curves.
    exp=env['split_counts'];physical_summary=[]
    def sc(m,seed,stage,snapshot,task):
      z=[r for r in physical if r['method']==m and r['seed']==seed and r['stage']==stage and r['snapshot']==snapshot]
      return float(np.mean([r['success'] for r in z])) if len(z)==exp[order[task]]['test'] else None
    for m in METHODS:
      for r in [v for v in results if v['method']==m]:
        seed=r['seed'];end=[sc(m,seed,3,f'task{i}',i) for i in range(4)];acq=[sc(m,seed,i,f'task{i}',i) for i in range(4)]
        ft=[]
        for i,rec in enumerate(r['records']):
          steps=[v['step'] for v in rec['curves']];c=[sc(m,seed,i,f'curve{k}',i) for k in steps];b=[sc(f'baseline{i}',seed,0,f'curve{k}',i) for k in steps]
          if None in c or None in b:ft.append(None);continue
          ca=float(trapezoid(c,x=steps)/steps[-1]);ba=float(trapezoid(b,x=steps)/steps[-1]);ft.append((ca-ba)/(1-ba) if ba<1-1e-12 else None)
        if None not in end+acq:physical_summary.append(dict(method=m,seed=seed,performance=float(np.mean(end)),forgetting=float(np.mean(np.array(acq)-end)),acquisition=float(np.mean(acq)),forward_transfer=float(np.mean([x for x in ft if x is not None])) if any(x is not None for x in ft) else None))
    sections.append('<h4>Physical Table 1 metrics — complete matched seed sets only</h4><p>Forward transfer uses only seeds with complete physical learning curves and baseline curves; the number can differ from final-performance seeds. A dash is unavailable, not zero.</p>'+table(['Method','Seeds complete','Seeds with FT','Performance','Forgetting','Forward transfer','Acquisition'],[[m,len([r for r in physical_summary if r['method']==m]),len([r for r in physical_summary if r['method']==m and r['forward_transfer'] is not None]),*[stat([r[k] for r in physical_summary if r['method']==m]) for k in ['performance','forgetting','forward_transfer','acquisition']]] for m in METHODS]))
    if physical_summary:
      colors=['#8996A5','#377BA8','#C68B34','#147D68'];fig,axes=plt.subplots(1,3,figsize=(13,3.6))
      for ax,key,title in zip(axes,['performance','acquisition','forgetting'],['Overall physical success','New-task physical success','Physical forgetting']):
        vals=[[100*r[key] for r in physical_summary if r['method']==m] for m in METHODS]
        means=[np.mean(v) if v else np.nan for v in vals];sd=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals]
        bars=ax.bar(range(4),means,color=colors,yerr=sd,capsize=3);ax.set(xticks=range(4),xticklabels=METHODS,title=title,ylabel='Percentage points' if key=='forgetting' else 'Percent')
        for i,v in enumerate(means):
          if np.isfinite(v):ax.text(i,v,f'{v:.1f}',ha='center',va='bottom',fontweight='bold')
        ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2)
      sections.append('<h4>Physical comparison — mean ± sample SD</h4>'+fightml(fig))
    if physical:
      sections.append('<p>Observed rollout CPU-seconds (sum, not wall time): '+fmt(sum(z['runtime_s'] or 0 for z in physical))+'; '+str(sum(z['frozen_verified'] for z in physical))+'/'+str(len(physical))+' checkpoint hash checks passed.</p>')
      fig,axes=plt.subplots(1,4,figsize=(13,3.5))
      for ax,m in zip(axes,METHODS):
        mat=np.full((4,4),np.nan)
        for i in range(4):
          for j in range(i+1):
            vals=[sc(m,r['seed'],i,f'task{j}',j) for r in results if r['method']==m]
            vals=[v for v in vals if v is not None]
            if vals:mat[i,j]=np.mean(vals)
        ax.imshow(mat,vmin=0,vmax=1,cmap='Blues')
        for i,j in zip(*np.where(np.isfinite(mat))):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]>.6 else 'black')
        ax.set(title=m,xticks=range(4),yticks=range(4),xticklabels=order,yticklabels=order,xlabel='Task',ylabel='Stage');ax.tick_params(axis='x',rotation=45)
      sections.append('<h4>Physical retention — measured success fraction (blank = not evaluated)</h4>'+fightml(fig))
      if any(z['snapshot'].startswith('curve') for z in physical):
        fig,axes=plt.subplots(2,2,figsize=(10,6))
        for i,ax in enumerate(axes.flat):
          steps=[v['step'] for v in results[0]['records'][i]['curves']]
          for m in METHODS:
            means=[]
            for k in steps:
              vals=[sc(m,r['seed'],i,f'curve{k}',i) for r in results if r['method']==m];vals=[v for v in vals if v is not None];means.append(np.mean(vals) if vals else np.nan)
            ax.plot(steps,means,marker='o',label=m)
          vals=[sc(f'baseline{i}',21,0,f'curve{k}',i) for k in steps]
          ax.plot(steps,[v if v is not None else np.nan for v in vals],'k--',label='Single-task seed 21')
          ax.set(title=order[i],xlabel='Updates',ylabel='Physical success',ylim=(-.05,1.05));ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=8);sections.append('<h4>Physical learning curves (observed seeds only)</h4>'+fightml(fig))
    # One actual available trace per method, same stage and episode if possible.
    available=[r for r in physical if r['stage']==3 and r['snapshot']=='task0' and r['seed']==21]
    if available:
      import csv
      fig,axes=plt.subplots(2,2,figsize=(10,6))
      for ax,m in zip(axes.flat,METHODS):
        candidates=[r for r in available if r['method']==m]
        if not candidates:ax.set_title(m+' (pending)');continue
        z=candidates[0];f=root/z['path']/'signals.csv'
        if f.exists():
          with f.open() as stream:rows=list(csv.DictReader(stream))
          ax.plot([float(q['time_s']) for q in rows],[float(q['reference_deg']) for q in rows],'k--',label='Reference');ax.plot([float(q['time_s']) for q in rows],[float(q['angle_deg']) for q in rows],label='Actual');ax.legend();ax.set(title=m+' — '+z['status'],xlabel='s',ylabel='deg')
      sections.append('<h4>Actual recorded trajectory traces (seed 21, task 0)</h4>'+fightml(fig))
    summary[dest.name]=dict(offline=raw,physical=physical,physical_metrics=physical_summary)
  dump(root/('summary.json' if controller=='direct' else 'summary_hybrid.json'),summary)
  content='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Arm26 supervised continual learning</title><style>body{font:15px system-ui;margin:36px auto;max-width:1150px;color:#14212d;padding:0 18px}h1{font-size:34px}h2{border-bottom:2px solid #145a78;padding-bottom:10px;margin-top:48px}table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0 25px}td,th{border-bottom:1px solid #cdd6dd;padding:8px;text-align:left}th{background:#e6eff5}img{max-width:100%}p{line-height:1.6}</style><h1>Arm26 supervised continual learning</h1><p>Development evidence, not a guaranteed reproduction of CW20. PID labels and actual OpenSim dynamics; no RL. Report distinguishes offline imitation from closed-loop tracking. All completed trials are shown, including failures.</p>'''+''.join(sections)+'<h2>Interpretation</h2><p>PackNet protects past outputs through immutable masked subgraphs, but removing weights can reduce current-task capacity, especially a 64-weight output layer. EWC permits weight movement subject to a Fisher penalty; replay revisits old demonstrations to support shared representations. Fine-tuning has no retention mechanism. Low offline error does not imply stable nonlinear closed-loop behavior: state distribution shift and feedback sensitivity can defeat any method. The ranking is empirical, not predetermined. The original paper used Perfect Memory, not this bounded episodic replay, and actor/critic architectures plus RL rewards are not reproduced.</p></html>'
  (root/('report.html' if controller=='direct' else 'report_hybrid.html')).write_text(content,encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/pilot');p.add_argument('--controller',choices=['direct','hybrid'],default='direct');a=p.parse_args();report(Path(a.out).resolve(),a.controller)
