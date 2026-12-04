"""Optional connected-water identity rule; all other classes retain AutoMage IDs."""
import numpy as np
from scipy import ndimage as ndi
from .objects import identities as original
from .common import POLICY,role_ids

def identities(classes,objects,rgb,gradient=None,workers=4):
    if not POLICY.get('multiscale',{}).get('connected_water_identity'):return original(classes,objects,rgb,gradient,workers)
    water_ids=role_ids('water')
    if len(water_ids)!=1:return original(classes,objects,rgb,gradient,workers)
    water_id=water_ids[0]
    water=classes==water_id
    if not water.any():return original(classes,objects,rgb,gradient,workers)
    other=classes.copy();other[water]=0;result,meta=original(other,objects,rgb,gradient,workers)
    components,n=ndi.label(water);start=max(meta,default=0)+1
    lookup=np.zeros(n+1,'uint32');lookup[1:]=np.arange(start,start+n,dtype='uint32')
    result[water]=lookup[components[water]]
    for ident in range(start,start+n):meta[ident]={'class_id':water_id,'source':'connected_water_cover','observations':0}
    assert np.all((result>0)==(classes>0))
    return result,meta
