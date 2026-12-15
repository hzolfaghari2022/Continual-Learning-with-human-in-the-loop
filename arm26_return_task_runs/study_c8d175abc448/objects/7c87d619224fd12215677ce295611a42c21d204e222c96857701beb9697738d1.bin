"""Bounded closed-loop validation selection. No test data or post-budget fitting."""
from pathlib import Path
import hashlib, json, math
from complex_engine import read, write


def rank(rows):
    if not rows or any(r.get('split') != 'validation' for r in rows):
        raise ValueError('Physical checkpoint selection requires validation rows only')
    success=sum(bool(r['completed']) and bool(r['high_accuracy']) for r in rows)
    completed=[r for r in rows if r['completed']]
    rmse=[r['rmse_deg'] for r in completed if r.get('rmse_deg') is not None]
    peaks=[r['motion_max_error_deg'] for r in completed if r.get('motion_max_error_deg') is not None]
    return (-success,-len(completed),sum(rmse)/len(rmse) if rmse else math.inf,
            max(peaks) if peaks else math.inf)


def select(args,data,force_selected,task,label,evaluate):
    """Screen at most three predeclared candidates, identically for all learners.

    Force-selected checkpoint, midpoint, and terminal checkpoint. No epoch-zero
    candidate: the deployed controller must have received new-task training.
    The whole adaptation budget remains in timing/learning curves.
    """
    force_selected=Path(force_selected);folder=force_selected.parent
    points=read(folder/'SNAPSHOTS.json') if (folder/'SNAPSHOTS.json').exists() else []
    regular=[p for p in points if p.get('epoch',0)>0 and not p.get('selection_snapshot')]
    candidates=[('force_selected',force_selected)]
    if regular:
        terminal=max(regular,key=lambda p:p['updates'])
        midpoint=min(regular,key=lambda p:(abs(p['updates']-terminal['updates']/2),p['updates']))
        for tag,point in [('midpoint',midpoint),('terminal',terminal)]:
            path=folder/point.get('policy_subpath',f"snapshots/epoch_{int(point['epoch']):04d}/policy.pt")
            candidates.append((tag,path))
    trials=[];seen=set();chosen=None
    for tag,policy in candidates:
        # Identical exported arrays imply identical inference; avoid redundant work.
        digest=hashlib.sha256((policy.parent/'policy_inference.npz').read_bytes()).hexdigest()
        if digest in seen:continue
        seen.add(digest)
        rows=evaluate(args,data,policy,task,'validation',label+'_'+tag)
        score=rank(rows)
        trial=dict(candidate=tag,policy=str(policy),array_sha256=digest,score=score,rows=rows)
        trials.append(trial)
        if chosen is None or score<chosen[0]:chosen=(score,policy,rows,tag)
    write(folder/'PHYSICAL_SELECTION.json',dict(task=task,selected_policy=str(chosen[1]),selected_candidate=chosen[3],
          rule='Maximize current-task validation successes, then completion; minimize mean completed RMSE, then worst peak. Force-selected wins exact ties.',
          budget='Same <=3 candidate rule for every adaptation method and scratch. Full training cost is counted. No test selection.',trials=trials))
    print(f'{label}: physical validation selected {chosen[3]} ({-chosen[0][0]}/{len(chosen[2])} successes)',flush=True)
    return chosen[1],chosen[2]
