"""Geographic instance reconciliation and explicit cover/context relationships."""
import json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from rasterio.features import shapes,rasterize
from affine import Affine
from shapely.geometry import shape,box
from shapely.ops import unary_union,transform as transform_geometry
from shapely.strtree import STRtree
from shapely import set_precision, transform as array_transform
import shapely
from .common import ROOT,save,resolve,role_ids,named_ids,cover_ids,POLICY
from .engine import load_result
from .storage import METADATA
from automage.features import write_layer as _write_layer

def write_layer(path,layer,records,fields,crs):
    # This path builds and checks indexes after all geometry is written. Disable
    # GDAL's automatic builder so it neither fails nor creates duplicate indexes.
    return _write_layer(path,layer,records,fields,crs,spatial_index=False)

def keys(bounds):
    l,t,r,b=bounds
    for x in range(math.floor(l/500),math.floor(r/500)+1):
        for y in range(math.floor(t/500),math.floor(b/500)+1):yield x,y

def observations(paths):
    rows=[]
    for path in paths:
        path=resolve(path);meta=METADATA.get(str(path)) or json.loads((path/'complete.json').read_text());x,y,w,h=meta['rect'];scale=w/1008
        data=load_result(path);masks=data['masks']
        for index,(r,packed) in enumerate(zip(data['records'],masks)):
            l,t,rr,b=r['bbox'];m=np.unpackbits(packed,axis=1,count=1008)[t:b,l:rr].astype('uint8')
            tf=Affine.translation(x+l*scale,y+t*scale)*Affine.scale(scale)
            pieces=[shape(g) for g,v in shapes(m,mask=m>0,transform=tf) if v]
            geoms=pieces if meta['kind']=='fine' and r['class_id'] in role_ids('separate_mask_parts') else [unary_union(pieces)]
            for part,g in enumerate(geoms):
                if g.is_empty or g.area<1:continue
                if not g.is_valid:g=g.buffer(0)
                g=set_precision(g,.001)
                if g.is_empty or g.area<1:continue
                rows.append({'class_id':r['class_id'],'score':r['score'],'scale':scale,'geometry':g,
                             'frame':box(x,y,x+w,y+h),'view':str(Path('raw')/path.parent.name/path.name),'mask':index,'part':part,
                             'prompt':r['prompt'],'kind':meta['kind'],'truncated':r['truncated']})
    return sorted(rows,key=lambda r:(r['scale'],-r['score'],r['view'],r['mask'],r['part']))

def reconcile_class(rows,hierarchical=False):
    objects={};index=defaultdict(set);events=[];next_id=1
    common_frames={};clipped={}
    def common_clip(row,frame_key,common):
        key=(id(row),frame_key)
        if key not in clipped:clipped[key]=row['geometry'].intersection(common).buffer(0)
        return clipped[key]
    for obs in rows:
        g=obs['geometry'];candidates=set().union(*(index[k] for k in keys(g.bounds)));hits=[]
        for ident in candidates:
            obj=objects[ident]
            if obj['class_id']!=obs['class_id'] or not obj['geometry'].intersects(g):continue
            best=0
            for old in obj['observations']:
                frame_key=(obs['view'],old['view'])
                if frame_key not in common_frames:common_frames[frame_key]=obs['frame'].intersection(old['frame'])
                common=common_frames[frame_key]
                if common.is_empty:continue
                # Clipping can return polygon + boundary-line collections.
                # Identity overlap is area based, so remove zero-area pieces.
                a=common_clip(obs,frame_key,common);b=common_clip(old,frame_key,common)
                if a.is_empty or b.is_empty or a.area<=0 or b.area<=0:continue
                inter=a.intersection(b,grid_size=.001).area
                if inter<1:continue
                iou=inter/max(a.area+b.area-inter,1e-9)
                if iou>=.55:best=max(best,iou)
            if best:hits.append((best,ident))
        hits.sort(reverse=True)
        contained=[]
        if hierarchical:
            for ident in candidates:
                old=objects[ident]
                if old['group_only'] or old['class_id']!=obs['class_id'] or old['scale']>=obs['scale']:continue
                child=old['geometry']
                if g.area<=child.area*1.5 or not child.intersects(g):continue
                if child.intersection(g).area/max(child.area,1e-9)>=.85:contained.append(ident)
            if len(contained)>=2:hits=[(0.,i) for i in sorted(set(contained)|{i for _,i in hits})]
        if len(hits)==1:
            ident=hits[0][1];obj=objects[ident]
            obj['geometry']=obj['geometry'].union(g);obj['observations'].append(obs)
            obj['score']=max(obj['score'],obs['score']);obj['scale']=min(obj['scale'],obs['scale'])
            events.append({'view':obs['view'],'mask':obs['mask'],'object_id':ident,'event':'reused','common_frame_iou':hits[0][0]})
        else:
            ident=next_id;next_id+=1
            objects[ident]={'object_id':ident,'class_id':obs['class_id'],'geometry':g,'scale':obs['scale'],'score':obs['score'],
                            'observations':[obs],'group_only':len(hits)>1,'children':[i for _,i in hits]}
            events.append({'view':obs['view'],'mask':obs['mask'],'object_id':ident,'event':'broader_group' if len(hits)>1 else 'new','children':[i for _,i in hits]})
        for key in keys(objects[ident]['geometry'].bounds):index[key].add(ident)
    return objects,events

def reconcile(rows,hierarchical=False):
    from concurrent.futures import ThreadPoolExecutor
    groups=defaultdict(list)
    for index,row in enumerate(rows):groups[row['class_id']].append((index,row))
    def one(items):return reconcile_class([r for _,r in items],hierarchical)
    with ThreadPoolExecutor(4) as pool:
        results=list(pool.map(one,groups.values()))
    new_events=[]
    for (cid,items),(objects,events) in zip(groups.items(),results):
        for (index,_),event in zip(items,events):
            if event['event']!='reused':new_events.append((index,cid,event['object_id']))
    mapping={(cid,old):new for new,(_,cid,old) in enumerate(sorted(new_events),1)}
    combined={};combined_events=[]
    for (cid,items),(objects,events) in zip(groups.items(),results):
        for old,obj in objects.items():
            ident=mapping[cid,old]
            combined[ident]={**obj,'object_id':ident,'children':[mapping[cid,c] for c in obj['children']]}
        for (index,_),event in zip(items,events):
            e={**event,'object_id':mapping[cid,event['object_id']]}
            if 'children' in e:e['children']=[mapping[cid,c] for c in e['children']]
            combined_events.append((index,e))
    return dict(sorted(combined.items())),[e for _,e in sorted(combined_events)]

def identities(classes,objects,rgb,gradient=None,workers=4):
    from concurrent.futures import ThreadPoolExecutor
    result=np.zeros(classes.shape,'uint32')
    meta={i:{'class_id':o['class_id'],'source':'observed','observations':len(o['observations'])} for i,o in objects.items()}
    if gradient is None:gradient=ndi.gaussian_gradient_magnitude(rgb.astype('float32').mean(2)/255,.7)
    classes_present=sorted(set(np.unique(classes))-{0})
    class_slices=ndi.find_objects(classes,max_label=max(classes_present,default=0))
    def prepare(k):
        sl=class_slices[k-1];mask=classes[sl]==k;selected=[o for o in objects.values() if o['class_id']==k and not o['group_only']]
        selected.sort(key=lambda o:(-o['scale'],o['score'],-o['object_id']))
        seed=rasterize([(o['geometry'],o['object_id']) for o in selected],out_shape=mask.shape,transform=Affine.translation(sl[1].start,sl[0].start),dtype='uint32') if selected else np.zeros(mask.shape,'uint32')
        seed[~mask]=0;cc,n=ndi.label(mask);observed=np.unique(cc[(seed>0)&mask])
        has=np.zeros(n+1,bool);has[observed]=True;has[0]=True
        return sl,mask,seed,cc,n,np.flatnonzero(~has)
    def finish(k,arrays,next_id):
        sl,mask,seed,cc,n,missing=arrays;lut=np.zeros(n+1,'uint32');lut[missing]=np.arange(next_id,next_id+len(missing),dtype='uint32')
        fill=lut[cc];hit=fill>0;seed[hit]=fill[hit];hit=mask&(seed==0)
        if hit.any():
            grown=watershed(gradient[sl],markers=np.where(mask,seed,0).astype('int32'),mask=mask)
            seed[hit]=grown[hit]
        result[sl][mask]=seed[mask]
    next_id=max(objects,default=0)+1
    with ThreadPoolExecutor(workers) as pool:
        prepared=[pool.submit(prepare,k) for k in classes_present];finished=[]
        for k,f in zip(classes_present,prepared):
            arrays=f.result();missing=arrays[-1]
            for i in range(next_id,next_id+len(missing)):meta[i]={'class_id':int(k),'source':'supported_semantic_region','observations':0}
            finished.append(pool.submit(finish,k,arrays,next_id));next_id+=len(missing)
        for f in finished:f.result()
    assert np.all((result>0)==(classes>0))
    return result,meta

def compatible(prompt,cid):
    names=POLICY.get('context_compatibility',{}).get(prompt)
    return cid in (named_ids(names) if names is not None else cover_ids())

def intersection_areas(left,right):
    from concurrent.futures import ThreadPoolExecutor
    if len(left)<256:return shapely.area(shapely.intersection(left,right))
    bounds=np.linspace(0,len(left),5,dtype=int)
    def compute(i):return shapely.area(shapely.intersection(left[bounds[i]:bounds[i+1]],right[bounds[i]:bounds[i+1]]))
    with ThreadPoolExecutor(4) as pool:return np.concatenate(list(pool.map(compute,range(4))))

def spatial_indexes(db,layers):
    # Preserve the standard GeoPackage indexes/triggers without GDAL's failing bulk builder.
    templates=json.loads(Path(__file__).with_name('gpkg_rtree_triggers.json').read_text())
    db.execute('CREATE TABLE IF NOT EXISTS gpkg_extensions (table_name TEXT,column_name TEXT,extension_name TEXT NOT NULL,definition TEXT NOT NULL,scope TEXT NOT NULL,CONSTRAINT ge_tce UNIQUE (table_name, column_name, extension_name))')
    for table,rows in layers.items():
        column=db.execute('SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?',(table,)).fetchone()[0]
        name=f'rtree_{table}_{column}'
        db.execute(f'CREATE VIRTUAL TABLE "{name}" USING rtree(id,minx,maxx,miny,maxy)')
        fids=[r[0] for r in db.execute(f'SELECT fid FROM "{table}" ORDER BY fid')]
        assert len(fids)==len(rows)
        records=[]
        for fid,row in zip(fids,rows):
            left,bottom,right,top=row['geometry'].bounds
            records.append((fid,left,right,bottom,top))
        db.executemany(f'INSERT INTO "{name}" VALUES (?,?,?,?,?)',records)
        db.execute('INSERT INTO gpkg_extensions VALUES (?,?,?,?,?)',(table,column,'gpkg_rtree_index','http://www.geopackage.org/spec120/#extension_rtree','write-only'))
        for template in templates:db.execute(template.format(table=table,column=column))


def export_vectors(out,scene,ids,classes,meta,objects,context,events):
    names={i+1:c['name'] for i,c in enumerate(json.loads((ROOT/'dictionary_fine.json').read_text())['classes'])}
    pieces=defaultdict(list);counts=np.bincount(ids.ravel())
    for g,v in shapes(ids.astype('int32'),mask=ids>0):pieces[int(v)].append(shape(g))
    pixarea=scene.gsd**2;rows=[];pixel_geoms={}
    world=lambda g:array_transform(g,lambda c:np.column_stack((c[:,0]*scene.tf.a+c[:,1]*scene.tf.b+scene.tf.c,c[:,0]*scene.tf.d+c[:,1]*scene.tf.e+scene.tf.f)))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        unions={ident:pool.submit(unary_union,geoms) for ident,geoms in pieces.items() if len(geoms)>1}
        merged={ident:future.result() for ident,future in unions.items()}
    for ident,geoms in pieces.items():
        g=geoms[0] if len(geoms)==1 else merged[ident];pixel_geoms[ident]=g;m=meta[ident]
        rows.append({'object_id':ident,'class_id':m['class_id'],'class_name':names[m['class_id']],
                     'source':m['source'],'observations':m['observations'],'pixels':int(counts[ident]),
                     'area_m2':float(counts[ident]*pixarea),'parts':len(geoms),'geometry':world(g)})
    gpkg=out/'classification.gpkg'
    if gpkg.exists():gpkg.unlink()
    write_layer(gpkg,'objects',rows,{'object_id':'int64','class_id':'int32','class_name':object,'source':object,'observations':'int32','pixels':'int64','area_m2':'float64','parts':'int32'},scene.ds.crs.to_wkt())
    observed=[]
    for ident,o in objects.items():
        observed.append({'object_id':ident,'class_id':o['class_id'],'score':o['score'],'group_only':int(o['group_only']),
                         'children':json.dumps(o['children']),'observations':len(o['observations']),'geometry':world(o['geometry'])})
    write_layer(gpkg,'observed_features',observed,{'object_id':'int64','class_id':'int32','score':'float64','group_only':'int32','children':object,'observations':'int32'},scene.ds.crs.to_wkt())
    ctx=[];relations=[];rejected=[];geoms=[]
    for i,r in enumerate(context,1):
        ctx.append({'context_id':i,'prompt':r['prompt'],'score':r['score'],'view':r['view'],'geometry':world(r['geometry'])});geoms.append(r['geometry'].intersection(box(0,0,scene.width,scene.height)).buffer(0))
    tree=STRtree(geoms)
    object_ids=list(pixel_geoms);object_geoms=np.asarray(list(pixel_geoms.values()),dtype=object);parents=np.asarray(geoms,dtype=object)
    object_areas=shapely.area(object_geoms);parent_areas=np.asarray([r['geometry'].area for r in context])
    pairs=tree.query(object_geoms)
    pairs=pairs[:,object_areas[pairs[0]]<parent_areas[pairs[1]]]
    shapely.prepare(parents)
    covered=shapely.covers(parents[pairs[1]],object_geoms[pairs[0]])
    overlap=object_areas[pairs[0]].copy()
    overlap[~covered]=intersection_areas(object_geoms[pairs[0,~covered]],parents[pairs[1,~covered]])
    ratios=overlap/np.maximum(object_areas[pairs[0]],1e-9)
    for pair,share in zip(pairs[:,(ratios>=.85)&(object_areas[pairs[0]]<parent_areas[pairs[1]])].T,ratios[(ratios>=.85)&(object_areas[pairs[0]]<parent_areas[pairs[1]])]):
        oi,j=map(int,pair);ident=object_ids[oi];parent=context[j]
        rel={'child_id':ident,'context_id':j+1,'inside_fraction':float(share),'context_prompt':parent['prompt'],'class_id':meta[ident]['class_id']}
        if compatible(parent['prompt'],meta[ident]['class_id']):relations.append(rel)
        else:rejected.append({**rel,'reason':'incompatible cover/context relation'})
    write_layer(gpkg,'context',ctx,{'context_id':'int64','prompt':object,'score':'float64','view':object},scene.ds.crs.to_wkt())
    # Non-spatial relationship table belongs in the same GeoPackage.
    import sqlite3
    with sqlite3.connect(gpkg) as db:
        spatial_indexes(db,{'objects':rows,'observed_features':observed,'context':ctx})
        db.execute('CREATE TABLE relationships (child_id INTEGER, context_id INTEGER, inside_fraction REAL, context_prompt TEXT, class_id INTEGER)')
        db.executemany('INSERT INTO relationships VALUES (?,?,?,?,?)',[(r['child_id'],r['context_id'],r['inside_fraction'],r['context_prompt'],r['class_id']) for r in relations])
        db.execute('CREATE TABLE cover_groups (parent_observation_id INTEGER, child_object_id INTEGER)')
        cover_groups=[(oid,cid) for oid,o in objects.items() if o['group_only'] for cid in o['children'] if cid in pixel_geoms]
        db.executemany('INSERT INTO cover_groups VALUES (?,?)',cover_groups)
        db.execute('CREATE TABLE context_groups (parent_context_id INTEGER, child_context_id INTEGER, inside_fraction REAL)')
        context_groups=[]
        cpairs=tree.query(parents);areas=shapely.area(parents)
        possible=(cpairs[0]!=cpairs[1])&(areas[cpairs[1]]>areas[cpairs[0]]*1.25)&(areas[cpairs[0]]>0)
        prompts=np.asarray([r['prompt'] for r in context],dtype=object)
        possible&=prompts[cpairs[0]]==prompts[cpairs[1]]
        cpairs=cpairs[:,possible]
        inside=intersection_areas(parents[cpairs[0]],parents[cpairs[1]])/np.maximum(areas[cpairs[0]],1e-9)
        for (j,k),fraction in zip(cpairs.T,inside):
            if fraction>=.95 and context[k]['prompt']==context[j]['prompt']:context_groups.append((int(k)+1,int(j)+1,float(fraction)))
        db.executemany('INSERT INTO context_groups VALUES (?,?,?)',context_groups)
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        for layer in ['objects','observed_features','context']:
            column=db.execute('SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?',(layer,)).fetchone()[0]
            count=db.execute(f'SELECT COUNT(*) FROM "{layer}"').fetchone()[0]
            indexed=db.execute(f'SELECT COUNT(*) FROM "rtree_{layer}_{column}"').fetchone()[0]
            assert count==indexed,(layer,count,indexed)
    save(out/'relationships.json',relations,compact=True);save(out/'rejected_relationships.json',rejected,compact=True);save(out/'identity_events.json',events,compact=True)
    save(out/'object_metadata.json',meta,compact=True)
    return {'objects':len(rows),'context_observations':len(context),'relationships':len(relations),'rejected_relationships':len(rejected),'observed_features':len(objects),'cover_group_links':len(cover_groups),'context_group_links':len(context_groups),'vector_pixels':sum(r['pixels'] for r in rows)}


def context_regions(paths,scene,policy=None):
    """Retain independent semantic place extents alongside detected instances.

    Presence and semantic support must each exceed 0.5. No cover label follows
    from a place label. Three-pixel closing only joins small internal gaps.
    """
    policy=policy or {};rows=observations(paths)
    for path in paths:
        path=resolve(path);meta=METADATA.get(str(path)) or json.loads((path/'complete.json').read_text())
        data=load_result(path);prob=data['probabilities']
        x,y,w,h=meta['rect'];scale=w/1008;tf=Affine.translation(x,y)*Affine.scale(scale)
        road=np.zeros((1008,1008),bool)
        if policy.get('context_blocks'):
            for entry,presence,a in zip(data['entries'],data['presence'],prob):
                if entry['prompt']=='road' and presence>=.5:road|=np.nan_to_num(a)>=.5
            road=ndi.binary_dilation(road,iterations=1)
        valid=np.isfinite(prob[0]);minimum=max(16,round(100/(scale*scene.gsd)**2))
        for entry,presence,a in zip(data['entries'],data['presence'],prob):
            if presence<.5:continue
            mask=np.nan_to_num(a)>=.5
            if entry['prompt'] not in ['road','network of walking paths']:mask=ndi.binary_closing(mask,structure=np.ones((3,3)))
            mask &= valid
            cc,n=ndi.label(mask);counts=np.bincount(cc.ravel());keep=counts>=minimum;keep[0]=False
            variants=[('semantic',keep[cc])]
            if policy.get('context_blocks') and entry['class_id'] in role_ids('subdivide_at_roads','context'):
                blocks,nb=ndi.label(keep[cc]&~road);sizes=np.bincount(blocks.ravel());large=sizes>=max(minimum,round(1000/(scale*scene.gsd)**2));large[0]=False
                variants.append(('semantic_block',large[blocks]))
            pieces=[]
            for source,variant in variants:
                pieces.extend((g,v,source) for g,v in shapes(variant.astype('uint8'),mask=variant,transform=tf))
            for g,v,source in pieces:
                if not v:continue
                geom=set_precision(shape(g),.001)
                if geom.is_empty:continue
                duplicate=False
                for old in rows:
                    if old['prompt']!=entry['prompt'] or not old['geometry'].intersects(geom):continue
                    inter=old['geometry'].intersection(geom).area
                    if inter/max(old['geometry'].area+geom.area-inter,1e-9)>=.8:duplicate=True;break
                if duplicate:continue
                rows.append({'class_id':entry['class_id'],'score':float(presence),'scale':scale,'geometry':geom,
                    'frame':box(x,y,x+w,y+h),'view':str(Path('raw')/path.parent.name/path.name)+':'+source,
                    'mask':-1,'part':0,'prompt':entry['prompt'],'kind':'context','truncated':False})
    return rows
