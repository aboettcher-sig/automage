"""Polygonize non-overlapping instance masks together without changing any mask."""
import json,math
from pathlib import Path
import numpy as np
from affine import Affine
from rasterio.features import shapes
from shapely.geometry import shape,box
from shapely.ops import unary_union
from shapely import set_precision
from .common import resolve,role_ids,POLICY
from .engine import load_result
from .storage import METADATA

def observations(paths):
    rows=[]
    for path in paths:
        path=resolve(path);meta=METADATA.get(str(path)) or json.loads((path/'complete.json').read_text());x,y,w,h=meta['rect'];scale=w/1008
        data=load_result(path);groups=[];pieces={};retained={}
        for index,(r,packed) in enumerate(zip(data['records'],data['masks'])):
            l,t,rr,b=r['bbox'];mask=np.unpackbits(packed[t:b],axis=1,count=1008)[:,l:rr].astype(bool)
            if POLICY.get('multiscale',{}).get('intersecting_instances_only') and meta['kind']=='fine':
                left=max(l,math.floor(-x/scale));top=max(t,math.floor(-y/scale));right=min(rr,math.ceil((4000-x)/scale));bottom=min(b,math.ceil((4000-y)/scale))
                if right<=left or bottom<=top or not mask[top-t:bottom-t,left-l:right-l].any():continue
            if not mask.any():continue
            retained[index]=r;pieces[index]=[]
            for labels in groups:
                if not labels[t:b,l:rr][mask].any():break
            else:
                labels=np.zeros((1008,1008),'int32');groups.append(labels)
            labels[t:b,l:rr][mask]=index+1
        tf=Affine.translation(x,y)*Affine.scale(scale)
        for labels in groups:
            for g,v in shapes(labels,mask=labels>0,transform=tf):
                if v:pieces[int(v)-1].append(shape(g))
        for index,r in retained.items():
            parts=pieces[index]
            geoms=parts if meta['kind']=='fine' and r['class_id'] in role_ids('separate_mask_parts') else [unary_union(parts)]
            for part,g in enumerate(geoms):
                if g.is_empty or g.area<1:continue
                if not g.is_valid:g=g.buffer(0)
                g=set_precision(g,.001)
                if g.is_empty or g.area<1:continue
                rows.append({'class_id':r['class_id'],'score':r['score'],'scale':scale,'geometry':g,'frame':box(x,y,x+w,y+h),'view':str(Path('raw')/path.parent.name/path.name),'mask':index,'part':part,'prompt':r['prompt'],'kind':meta['kind'],'truncated':r['truncated']})
    return sorted(rows,key=lambda r:(r['scale'],-r['score'],r['view'],r['mask'],r['part']))
