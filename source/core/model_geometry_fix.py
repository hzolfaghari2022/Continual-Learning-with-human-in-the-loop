"""Explicit correction for an Arm26 moving-shoulder wrap-endpoint intersection.
Original source model is retained unchanged. Every built model uses this same
correction; its physical effect is disclosed, not described as solver tuning.
"""
import math
FIX_ID='BIClonghh_endpoint_clearance_v1'
SCALE=0.90
ORIGINAL=(0.025,0.020,0.020)
def apply_geometry_fix(o,model):
    obj=model.updBodySet().get('r_humerus').upd_WrapObjectSet().get('BIClonghh')
    ell=o.WrapEllipsoid.safeDownCast(obj)
    if ell is None:raise ValueError('Expected BIClonghh WrapEllipsoid not found')
    old=tuple(float(ell.get_dimensions().get(i)) for i in range(3))
    if any(abs(a-b)>1e-12 for a,b in zip(old,ORIGINAL)):
        raise ValueError('Unexpected BIClonghh dimensions; refusing to apply geometry correction twice or to a different model')
    new=tuple(v*SCALE for v in old);ell.set_dimensions(o.Vec3(*new))
    return dict(fix_id=FIX_ID,component='/bodyset/r_humerus/BIClonghh',original_semiaxes_m=list(old),corrected_semiaxes_m=list(new),scale=SCALE,
      physical_model_change=True,reason='BIClong-P2 crosses the original ellipsoid surface at shoulder elevation about 31.2701 degrees, producing NaN generalized acceleration.',
      scope='Same corrected plant for PID collection and all neural controllers. Bone/exosuit/cable geometry, muscle force parameters, references and acceptance thresholds unchanged.')
