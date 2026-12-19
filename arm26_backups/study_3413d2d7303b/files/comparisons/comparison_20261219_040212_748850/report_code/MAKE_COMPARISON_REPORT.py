"""Saved-result comparisons: retention, acquisition and error correlation. No learning."""
from pathlib import Path
from datetime import datetime
import argparse,csv,hashlib,html,json,subprocess,sys,zipfile
import numpy as np
METHODS=['Fine-tuning','Replay','EWC','PackNet','PN tuned','FT tuned']
COLORS=['#D55E00','#21867A','#AA4499','#0072B2','#7148A1','#81622A']
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def score(rows,task):
    r=[v for v in rows if v['task']==task]
    if not r:return None
    if len({v['episode_id'] for v in r})!=len(r):raise ValueError('Duplicate movements')
    return 100*sum(v['completed'] and v['high_accuracy'] for v in r)/len(r)
def acquisition(events):
    if len(events)<2:return None
    updates=np.array([v['updates'] for v in events],float)
    if updates[-1]<=0 or np.any(np.diff(updates)<=0):raise ValueError('Acquisition checkpoints must have strictly increasing updates')
    rate=np.array([sum(r['completed'] and r['high_accuracy'] for r in v['rows'])/len(v['rows']) for v in events])
    scheduled=np.array([not e.get('selection_snapshot',False) for e in events],bool)
    ids=[{r['episode_id'] for r in v['rows']} for v in events]
    if any(s!=ids[0] for s in ids[1:]):raise ValueError('Learning checkpoints use different test movements')
    integral=getattr(np,'trapezoid',None)
    if integral is None:integral=np.trapz
    hit=np.flatnonzero((rate>=.9)&scheduled)
    return dict(auc=float(integral(rate[scheduled],updates[scheduled]/updates[-1])),initial_success=100*float(rate[0]),terminal_success=100*float(rate[-1]),gain_pp=100*float(rate[-1]-rate[0]),updates90=float(updates[hit[0]]) if len(hit) else None,seconds90=float(events[hit[0]]['elapsed_s']) if len(hit) else None,updates=updates.tolist(),success=(100*rate).tolist(),episodes=len(ids[0]))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--out',type=Path);a=p.parse_args()
    study=a.study.resolve();source=study/'SEQUENCE_RESULTS.json';raw=source.read_bytes();data=json.loads(raw);protocol=read(study/'PROTOCOL.json');tasks=protocol['tasks']
    learning=read(study/'SEQUENCE_LEARNING.json') if (study/'SEQUENCE_LEARNING.json').exists() else {'seeds':{}}
    out=a.out or study/'derived_reports'/datetime.now().strftime('Complete_comparison_%Y-%m-%d_%H%M%S_%f')
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.size':14,'axes.titlesize':16,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':11})
    figures=[];retention=[];efficiency=[];warnings=[]
    def save(fig,name,title,caption,pdf):
        fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig);figures.append(dict(name=name,title=title,caption=caption))
    companion=Path(__file__).resolve().parent/'MAKE_A_AFTER_B_REPORT.py'
    if companion.exists():
        result=subprocess.run([sys.executable,str(companion),'--study',str(study),'--out',str(out/'A_after_B'),'--all-movements'],capture_output=True,text=True)
        (out/'A_AFTER_B_BUILD.log').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:warnings.append('A-after-B plots incomplete; see A_AFTER_B_BUILD.log')
    with PdfPages(out/'COMPARISONS.pdf') as pdf:
        for seed,methods in data.get('seeds',{}).items():
            # Matrix rows identify the last learned task; columns identify the evaluated task.
            fig,axes=plt.subplots(2,3,figsize=(20,11),layout='constrained')
            for ax,method in zip(axes.flat,METHODS):
                stages=methods.get(method,[]);matrix=np.full((len(tasks),len(tasks)),np.nan)
                for stage in stages:
                    i=int(stage['stage'])
                    for j,task in enumerate(tasks[:i+1]):
                        v=score(stage['rows'],task)
                        if v is not None:matrix[i,j]=v
                im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=100,cmap='YlGnBu')
                for i in range(len(tasks)):
                    for j in range(len(tasks)):
                        if np.isfinite(matrix[i,j]):ax.text(j,i,f'{matrix[i,j]:.0f}%',ha='center',va='center',color='white' if matrix[i,j]>60 else 'black')
                ax.set(xticks=range(len(tasks)),xticklabels=tasks,yticks=range(len(tasks)),yticklabels=['After '+t for t in tasks],title=method,xlabel='Tested task')
                if not stages:ax.text(.5,.5,'Pending',transform=ax.transAxes,ha='center',bbox={'facecolor':'white'})
                for stage in stages:
                    i=int(stage['stage'])
                    for j,task in enumerate(tasks[:i]):
                        own=next((s for s in stages if int(s['stage'])==j),None)
                        if own is None:continue
                        r0=[r for r in own['rows'] if r['task']==task];r1=[r for r in stage['rows'] if r['task']==task]
                        if {r['episode_id'] for r in r0}!={r['episode_id'] for r in r1}:warnings.append(f'{seed} {method} {task}: retention trial sets differ');continue
                        before=score(r0,task);after=score(r1,task)
                        if before is not None and after is not None:retention.append(dict(seed=seed,method=method,old_task=task,after_task=tasks[i],initial_success=before,retained_success=after,forgetting_pp=before-after))
            fig.colorbar(im,ax=axes,label='Tracking success (%)',shrink=.7)
            save(fig,'retention_seed'+seed,'Task-by-stage retention matrix','This is a retention matrix, not a correlation matrix. The diagonal shows initial test learning quality; later entries show retained success with frozen weights and the saved task-specific PackNet mask. Blank cells are untested or unavailable, not zero.',pdf)
            fig,axes=plt.subplots(1,len(tasks)-1,figsize=(17,5),layout='constrained',squeeze=False)
            for ax,task in zip(axes.flat,tasks[1:]):
                for method,color in zip(METHODS,COLORS):
                    rr=[r for r in retention if r['seed']==seed and r['method']==method and r['old_task']==task]
                    own=next((s for s in methods.get(method,[]) if s['task']==task),None)
                    # Old A is handled in its own chart below; this chart summarizes B/D/C skill retention.
                    if own is not None:
                        ownvalue=score(own['rows'],task)
                        points=[(tasks.index(task),ownvalue)]+[(tasks.index(r['after_task']),r['retained_success']) for r in rr]
                        if ownvalue is not None:ax.plot([v[0] for v in points],[v[1] for v in points],'o-',color=color,label=method)
                ax.set(title='Retaining '+task,xticks=range(len(tasks)),xticklabels=tasks,ylabel='Success (%)',xlabel='Last learned task',ylim=(-3,103));ax.grid(alpha=.2)
                if ax.lines:ax.legend()
            save(fig,'other_retention_seed'+seed,'Retention of later skills','Each skill starts at its own post-training score, then is tested after subsequent tasks. A low diagonal indicates incomplete acquisition, not later forgetting.',pdf)
            fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
            for method,color in zip(METHODS,COLORS):
                stages=methods.get(method,[]);pts=[(int(s['stage']),score(s['rows'],tasks[0])) for s in stages];pts=[v for v in pts if v[1] is not None]
                if pts:ax.plot([v[0] for v in pts],[v[1] for v in pts],'o-',color=color,label=method)
            ax.set(xticks=range(len(tasks)),xticklabels=['After '+t for t in tasks],ylabel='First-task success (%)',title='Does learning later tasks damage the first skill?',ylim=(-3,103));ax.legend();ax.grid(alpha=.2)
            save(fig,'A_retention_seed'+seed,'First-task forgetting','Compare the initial A score against A after B, D and C. This uses actual checkpoint evaluations without adaptation during each test.',pdf)
            series=learning.get('seeds',{}).get(seed,{})
            fig,axes=plt.subplots(1,len(tasks)-1,figsize=(17,5),layout='constrained',squeeze=False)
            for ax,task in zip(axes.flat,tasks[1:]):
                for method,color in list(zip(METHODS,COLORS))+[('Scratch','#777777')]:
                    events=series.get(method,{}).get(task,[])
                    if not events:continue
                    m=acquisition(events)
                    if m is None:continue
                    baseline=series.get('Scratch',{}).get(task,[]);bm=acquisition(baseline) if baseline else None
                    transfer=(m['auc']-bm['auc'])/(1-bm['auc']) if bm is not None and bm['auc']<1-1e-12 else None
                    efficiency.append(dict(seed=seed,method=method,task=task,**m,forward_transfer=transfer))
                    ax.plot(m['updates'],m['success'],'o-' if method!='Scratch' else '--',label=method,color=color)
                ax.set(title='Learning '+task,xlabel='Optimizer updates',ylabel='Success (%)',ylim=(-3,103));ax.grid(alpha=.2)
                if ax.lines:ax.legend()
            save(fig,'learning_seed'+seed,'Learning new tasks','Learning curves use the recorded checkpoint trajectory subset. Zero-update success is transfer/generalization, not learned improvement. Curves retain regressions. PackNet pruning/retraining happens after these common adaptation curves and adds cost; it is not counted as free speed.',pdf)
            e=[v for v in efficiency if v['seed']==seed]
            fig,ax=plt.subplots(figsize=(16,12));ax.axis('off');ax.set_title('New-task acquisition: measured values, not a prescribed ranking')
            cols=['Method','Task','Start (%)','Terminal (%)','Gain (pp)','AUC','FT vs scratch','Updates to 90%']
            values=[]
            for method in METHODS+['Scratch']:
                for r in [v for v in e if v['method']==method]:values.append([method,r['task'],f"{r['initial_success']:.1f}",f"{r['terminal_success']:.1f}",f"{r['gain_pp']:.1f}",f"{r['auc']:.3f}",f"{r['forward_transfer']:.3f}" if r['forward_transfer'] is not None else 'Undefined',f"{r['updates90']:.0f}" if r['updates90'] is not None else 'Not reached'])
            if values:
                table=ax.table(cellText=values,colLabels=cols,loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.65)
            else:ax.text(.5,.5,'Learning curves not yet available',ha='center')
            fig.text(.04,.025,'High AUC can reflect high initial success. Updates-to-target is limited by checkpoint spacing. Undefined FT means the scratch normalization is unavailable or singular.',fontsize=10)
            save(fig,'acquisition_table_seed'+seed,'Acquisition table','AUC is normalized by the observed update budget; FT compares with the independently initialized scratch reference. Terminal curves may differ from validation-selected deployment checkpoints. No learning-speed claim follows from a final accuracy bar alone.',pdf)
            summary_rows=[]
            for method in METHODS:
                last=next((v for v in methods.get(method,[]) if int(v['stage'])==len(tasks)-1),None)
                scores=[score(last['rows'],t) for t in tasks] if last else []
                performance=float(np.mean(scores)) if len(scores)==len(tasks) and all(v is not None for v in scores) else None
                old=[v['forgetting_pp'] for v in retention if v['seed']==seed and v['method']==method and v['after_task']==tasks[-1]]
                forgetting=float(np.mean(old)) if len(old)==len(tasks)-1 else None
                current=[v['auc'] for v in efficiency if v['seed']==seed and v['method']==method]
                auc=float(np.mean(current)) if len(current)==len(tasks)-1 else None
                summary_rows.append(dict(method=method,performance=performance,forgetting=forgetting,auc=auc))
            def rank(value,key,lower=False):
                if value is None:return 'N/A'
                return str(1+sum(v[key] is not None and (v[key]<value-1e-9 if lower else v[key]>value+1e-9) for v in summary_rows))
            fig,ax=plt.subplots(figsize=(16,7));ax.axis('off');ax.set_title('Separate measured rankings: retention and acquisition')
            values=[]
            for v in summary_rows:
                def fmt(x):return f'{x:.3f}' if x is not None else 'Pending'
                values.append([v['method'],fmt(v['performance']),rank(v['performance'],'performance'),fmt(v['forgetting']),rank(v['forgetting'],'forgetting',True),fmt(v['auc']),rank(v['auc'],'auc')])
            table=ax.table(cellText=values,colLabels=['Method','Final mean\nsuccess (%)','Performance\nrank','Old-task mean\nforgetting (pp)','Retention\nrank','New-task\nAUC','Acquisition\nrank'],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2.5)
            fig.text(.04,.05,'Rank 1 is best for that metric; ties share rank. Missing final tasks/curves are not ranked.\nLower forgetting does not imply initially accurate learning. High AUC can reflect zero-shot ability; inspect learning gain and time-to-target.',fontsize=11)
            save(fig,'rankings_seed'+seed,'Main comparison: distinct rankings','Final performance averages all tasks equally. Retention averages own-post-training minus final success over old tasks only. Acquisition averages normalized success AUC for the new tasks. No universal combined winner is asserted.',pdf)
            # A real Pearson correlation, clearly separated from success/forgetting.
            final={m:next((s for s in methods.get(m,[]) if int(s['stage'])==len(tasks)-1),None) for m in METHODS}
            available=[m for m in METHODS if final[m] is not None]
            pairs={m:{(r['task'],r['episode_id']):r['rmse_deg'] for r in final[m]['rows'] if r['completed'] and r.get('rmse_deg') is not None} for m in available}
            common=set.intersection(*(set(v) for v in pairs.values())) if pairs else set()
            matrix=np.full((len(METHODS),len(METHODS)),np.nan)
            if len(common)>=3:
                ids=sorted(common)
                for i,m in enumerate(METHODS):
                    for j,n in enumerate(METHODS):
                        if m in pairs and n in pairs:
                            x=np.array([pairs[m][k] for k in ids]);y=np.array([pairs[n][k] for k in ids])
                            if x.std()>1e-12 and y.std()>1e-12:matrix[i,j]=float(np.corrcoef(x,y)[0,1])
            fig,ax=plt.subplots(figsize=(11,8),layout='constrained');im=ax.imshow(np.ma.masked_invalid(matrix),vmin=-1,vmax=1,cmap='coolwarm');fig.colorbar(im,ax=ax,label='Pearson r')
            ax.set(xticks=range(len(METHODS)),xticklabels=METHODS,yticks=range(len(METHODS)),yticklabels=METHODS,title=f'Error correlation on {len(common)} common completed movements')
            for i in range(len(METHODS)):
                for j in range(len(METHODS)):ax.text(j,i,f'{matrix[i,j]:.2f}' if np.isfinite(matrix[i,j]) else 'N/A',ha='center',va='center')
            save(fig,'correlation_seed'+seed,'Error correlation (not performance ranking)','Pearson correlation compares per-movement RMSE patterns on a common completed subset at the final stage. It does not establish accuracy or forgetting. Missing methods, constant vectors or fewer than three shared movements are N/A. Pooling tasks can introduce confounding; use success/RMSE tables for performance.',pdf)
        for image in sorted((out/'A_after_B').glob('*.png')):
            fig,ax=plt.subplots(figsize=(16,10),layout='constrained');ax.imshow(plt.imread(image));ax.axis('off')
            save(fig,'A_after_B/'+image.stem,'A before and after B: '+image.stem.replace('_',' '),'Saved frozen evaluations on matched movements. All-movement grids avoid selecting a particularly bad fine-tuning case. The detailed source statistics and trace hashes are in A_after_B/PROVENANCE.json.',pdf)
    def write_csv(name,rows):
        if not rows:return
        fields=[k for k,v in rows[0].items() if not isinstance(v,list)]
        with (out/name).open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    write_csv('RETENTION.csv',retention);write_csv('ACQUISITION.csv',efficiency)
    (out/'METRICS.json').write_text(json.dumps(dict(retention=retention,acquisition=efficiency,warnings=warnings,source_sha256=hashlib.sha256(raw).hexdigest(),source_complete=data.get('complete',False)),indent=2))
    overview='Measured comparisons only. Retention, new-task learning and resource cost answer different questions. A 0% success rate means no movement passed both tracking gates, not total inability to track. One-seed pilot results are preliminary; no ranking or perfect performance is imposed.'
    parts=['<!doctype html><meta charset="utf-8"><title>Continual-learning comparisons</title><style>body{font:17px Arial;max-width:1250px;margin:35px auto;padding:0 20px;color:#233245}img{width:100%}p{line-height:1.5}</style><h1>Retention and acquisition comparisons</h1><p>'+html.escape(overview)+'</p>']
    if (out/'A_after_B/REPORT.html').exists():parts.append('<p><a href="A_after_B/REPORT.html">Open matched A-before/after-B tracking report</a></p>')
    for f in figures:parts.append('<h2>'+html.escape(f['title'])+'</h2><img src="'+f['name']+'.png"><p>'+html.escape(f['caption'])+'</p>')
    (out/'REPORT.html').write_text('\n'.join(parts),encoding='utf-8')
    def esc(t):
        for x,y in [('\\',r'\textbackslash{}'),('_',r'\_'),('%',r'\%'),('&',r'\&'),('#',r'\#')]:t=t.replace(x,y)
        return t
    tex=r'\documentclass[11pt]{article}\usepackage[margin=2cm]{geometry}\usepackage{graphicx}\begin{document}\section*{Continual-learning comparisons}'+esc(overview)+'\n'
    for f in figures:tex+='\\clearpage\\section*{'+esc(f['title'])+'}\\includegraphics[width=\\linewidth]{'+f['name']+'.pdf}\n'+esc(f['caption'])+'\n'
    tex+=r'\end{document}'
    with zipfile.ZipFile(out/'COMPARISON_OVERLEAF.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('main.tex',tex)
        for f in figures:z.write(out/(f['name']+'.pdf'),f['name']+'.pdf')
    import shutil
    (out/'report_code').mkdir(exist_ok=True)
    for code in ['MAKE_COMPARISON_REPORT.py','MAKE_A_AFTER_B_REPORT.py']:
        shutil.copy2(Path(__file__).resolve().parent/code,out/'report_code'/code)
    print('COMPARISON REPORT:',out/'REPORT.html');print('PDF:',out/'COMPARISONS.pdf');print('OVERLEAF:',out/'COMPARISON_OVERLEAF.zip')
if __name__=='__main__':main()
