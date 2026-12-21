"""Explicit solver settings; no changes to plant, control rate, references or gains."""
import math,json,os
from pathlib import Path

METHODS=('RungeKuttaMerson','CPodes')
def validate(policy):
    settings=policy.get('settings',policy)
    method=settings['integrator_method'];accuracy=float(settings['integrator_accuracy']);substeps=int(settings['integrator_substeps'])
    if method not in METHODS or not math.isfinite(accuracy) or not 0<accuracy<1 or substeps<1:raise ValueError('Invalid numerical policy')
    if float(settings['integrator_substeps'])!=substeps:raise ValueError('Integrator substep cap must be an integer')
    return dict(integrator_method=method,integrator_accuracy=accuracy,integrator_substeps=substeps)

def selected_policy():
    name=os.environ.get('ARM26_NUMERICS_POLICY')
    if not name:return None
    value=json.loads(Path(name).read_text(encoding='utf-8-sig'))
    if value.get('passed') is not True:raise ValueError('Numerical policy has not passed its regression/convergence check')
    validate(value);return value

def apply_policy(config,policy):
    result=dict(config);result.update(validate(policy));result['numerics_policy_id']=policy.get('policy_id','explicit')
    return result

def resolve_method(opensim,name):
    owners=[opensim.Manager,getattr(opensim.Manager,'IntegratorMethod',None)]
    for owner in owners:
        if owner is None:continue
        for attribute in ['IntegratorMethod_'+name,name]:
            if hasattr(owner,attribute):return getattr(owner,attribute)
    raise RuntimeError('Installed OpenSim bindings do not expose the requested integrator '+name)

def configure_manager(manager,opensim,cfg,h):
    method=cfg.get('integrator_method')
    if method:manager.setIntegratorMethod(resolve_method(opensim,method))
    # Method must be selected BEFORE accuracy/step limits: OpenSim resets these
    # settings when setIntegratorMethod is called.
    manager.setIntegratorAccuracy(float(cfg['integrator_accuracy']))
    manager.setIntegratorMaximumStepSize(h/int(cfg.get('integrator_substeps',4)))

def requires_lateral_crossing(cfg):
    return bool(cfg.get('requires_lateral_crossing',cfg.get('task_id')=='C_30' and cfg.get('scenario_set')!='Broad'))
