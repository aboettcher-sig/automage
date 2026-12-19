"""Non-overlapping SLIC superpixel objects and their links to SAM3 features."""
from collections import defaultdict
from contextlib import ExitStack
import json
import math
import sqlite3
import time

import numpy as np
import rasterio
import shapely
from rasterio.windows import Window
from rasterio.features import shapes
from shapely.geometry import box,shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from skimage.segmentation import slic
from scipy.ndimage import label as connected_components

from .features import write_layer


def rgb_window(src,window,cfg,stretch,out_shape=None):
    options={'window':window,'masked':True}
    if out_shape is not None:options['out_shape']=(3,*out_shape)
    a=src.read(cfg.bands,**options)
    valid=(~np.ma.getmaskarray(a)).all(0)&np.isfinite(a.data).all(0)
    data=a.filled(0).astype('float32')
    if stretch:
        for b,(lo,hi) in enumerate(stretch):data[b]=(data[b]-lo)/max(hi-lo,1e-6)*255
    rgb=np.clip(data.transpose(1,2,0),0,255).astype('uint8')
    rgb[~valid]=0
    return rgb,valid


def export(source,out,work,cfg,types,features,project,budget,*,class_raster=None,plot_id=None):
    from .pipeline import profile
    from .raster import rendering
    classes={t['class_id']:t['class_name'] for t in types};classes[0]='unclassified'
    rows=[];next_id=1;max_class=max(classes);plots={};timings=defaultdict(float)
    with rasterio.open(source) as src,ExitStack() as stack, \
         rasterio.open(work/'valid.tif') as vf,rasterio.open(work/'executed.tif') as ex, \
         rasterio.open(out/'objects.tif','w',**profile(src,dtype='uint32',nodata=0)) as dst:
        crs=src.crs.to_wkt();stretch=rendering(src,cfg.bands)
        # Review plots are 25 metres in the same metric CRS used for areas.
        # Source coordinates may be degrees or feet (e.g. EPSG:6430).
        left,_,_,top=project(box(*src.bounds)).bounds
        feature_rasters=[] if class_raster else [stack.enter_context(rasterio.open(p)) for p in sorted((out/'features').glob('*.tif'))]
        cover=stack.enter_context(rasterio.open(class_raster)) if class_raster else None
        if cover:
            offset=~cover.transform*src.transform
            if cover.crs!=src.crs or not np.allclose([offset.a,offset.b,offset.d,offset.e],[1,0,0,1],atol=1e-9,rtol=0) or not np.allclose([offset.c,offset.f],np.rint([offset.c,offset.f]),atol=1e-5,rtol=0):
                raise ValueError('Class raster must align with the source pixel grid')
            if offset.c < -1e-5 or offset.f < -1e-5 or offset.c+src.width > cover.width+1e-5 or offset.f+src.height > cover.height+1e-5:
                raise ValueError('Class raster does not cover the source image')
        dst.set_band_description(1,'object_id')
        dst.update_tags(object_layer='classification.gpkg:objects',algorithm='SLIC',
                        zero='source invalid or unprocessed; no object',
                        region_px=cfg.object_region_px,compactness=cfg.object_compactness,
                        block_px=cfg.object_block)
        block=cfg.object_block or max(src.width,src.height)
        for y in range(0,src.height,block):
            for x in range(0,src.width,block):
                budget()
                start=time.perf_counter()
                window=Window(x,y,min(block,src.width-x),min(block,src.height-y))
                rgb,render_valid=rgb_window(src,window,cfg,stretch)
                valid=render_valid&(vf.read(1,window=window)>0)&(ex.read(1,window=window)>0)
                timings['image_read_seconds']+=time.perf_counter()-start
                if not valid.any():
                    dst.write(np.zeros(valid.shape,'uint32'),1,window=window);continue
                start=time.perf_counter()
                # A full mask needlessly invokes expensive masked k-means seed
                # placement. Use normal SLIC grid seeds on fully valid blocks.
                segments=max(1,round(valid.sum()/cfg.object_region_px**2))
                if segments==1:
                    # Masked SLIC computes a zero seed-spacing for one centroid
                    # and can leave the entire requested region unassigned.
                    # One segment is the valid component itself; disconnected
                    # components remain separate objects for connectivity.
                    labels,_=connected_components(valid)
                else:
                    labels=slic(rgb,n_segments=segments,
                        compactness=cfg.object_compactness,mask=None if valid.all() else valid,start_label=1,
                        enforce_connectivity=True,convert2lab=True,channel_axis=-1).astype('int32')
                labels[~valid]=0
                missing=valid&(labels<=0)
                if missing.any():
                    # Masked SLIC can omit tiny disconnected valid islands,
                    # including part of an island. When that entire component
                    # fits one target segment, retain it as its own object.
                    # Leave all other SLIC labels unchanged; larger unresolved
                    # components still fail the coverage check below.
                    components,_=connected_components(valid)
                    sizes=np.bincount(components.ravel())
                    last=int(labels.max())
                    for component in np.unique(components[missing]):
                        if max(1,round(sizes[component]/cfg.object_region_px**2))==1:
                            last+=1
                            labels[components==component]=last
                timings['slic_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                ids=np.unique(labels[valid])
                if ids.min()<=0:raise RuntimeError('SLIC failed to assign valid pixels to objects')
                if next_id+len(ids)>np.iinfo('uint32').max:raise RuntimeError('Object ID capacity exhausted')
                mapping=np.zeros(int(labels.max())+1,'uint32')
                mapping[ids]=np.arange(next_id,next_id+len(ids),dtype='uint32');next_id+=len(ids)
                global_labels=mapping[labels]
                dst.write(global_labels,1,window=window)
                proposed=np.zeros(valid.shape,'uint16');best=np.zeros(valid.shape,'float64')
                winning_id=np.zeros(valid.shape,'float64')
                if cover:
                    cw=Window(x+round(offset.c),y+round(offset.f),window.width,window.height)
                    proposed=cover.read(1,window=cw)
                    if not set(np.unique(proposed[valid])) <= set(classes):
                        raise ValueError('Class raster contains values absent from the dictionary')
                else:
                    for raster in feature_rasters:
                        score,fid=raster.read(window=window)
                        take=(fid>0)&((score>best)|((score==best)&((winning_id==0)|(fid<winning_id))))
                        best[take]=score[take];winning_id[take]=fid[take]
                        proposed[take]=int(raster.tags()['class_id'])
                histogram=np.bincount(labels[valid].astype('int64')*(max_class+1)+proposed[valid],
                    minlength=len(mapping)*(max_class+1)).reshape(len(mapping),max_class+1)
                timings['label_assignment_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                pieces=defaultdict(list)
                # Polygonize local int32 labels; exported IDs remain uint32.
                for geo,value in shapes(labels,mask=valid,transform=src.window_transform(window)):
                    pieces[int(value)].append(shape(geo))
                for local_id in ids:
                    counts=histogram[local_id];pixels=int(counts.sum());cid=int(counts.argmax())
                    parts=pieces[int(local_id)]
                    geometry=parts[0] if len(parts)==1 else unary_union(parts)
                    purity=float(counts[cid]/pixels)
                    rows.append({'object_id':int(mapping[local_id]),'class_proposed':classes[cid],
                        'class_final':classes[cid],'purity':purity,
                        'needs_review':int(cid==0 or purity<cfg.object_purity),
                        'reviewed':0,'notes':'','pixel_count':pixels,
                        'area_m2':project(geometry).area,'feature_count':0,
                        'top_feature_id':0,'geometry':geometry})
                timings['polygonization_seconds']+=time.perf_counter()-start
    # Intersections preserve every feature assignment; they do not force exclusivity.
    start=time.perf_counter()
    feature_geometries=np.asarray([f['geometry'] for f in features],dtype=object)
    object_geometries=np.asarray([r['geometry'] for r in rows],dtype=object)
    feature_areas=np.asarray([f['area_m2'] for f in features])
    object_areas=np.asarray([r['area_m2'] for r in rows])
    shapely.prepare(feature_geometries)
    tree=STRtree(feature_geometries);links=[]
    # Batch GEOS operations and coordinate transformations, retaining exact
    # positive-area intersections, source feature IDs and deterministic order.
    for begin in range(0,len(rows),256):
        budget();end=min(begin+256,len(rows))
        local=object_geometries[begin:end]
        pairs=tree.query(local,predicate='intersects')
        pairs=pairs[:,np.lexsort((pairs[1],pairs[0]))]
        oi,fi=pairs[0]+begin,pairs[1]
        minimum=np.minimum(object_areas[oi],feature_areas[fi])
        areas=minimum.copy()
        contained=shapely.covers(feature_geometries[fi],object_geometries[oi])
        remaining=np.flatnonzero(~contained)
        contained[remaining]=shapely.covers(object_geometries[oi[remaining]],feature_geometries[fi[remaining]])
        remaining=np.flatnonzero(~contained)
        if len(remaining):
            intersections=shapely.intersection(object_geometries[oi[remaining]],feature_geometries[fi[remaining]])
            areas[remaining]=np.minimum(minimum[remaining],shapely.area(project(intersections)))
        support=[[] for _ in local]
        for index,feature_index,area in zip(oi,fi,areas):
            if area<=1e-9:continue
            obj=rows[int(index)];feature=features[int(feature_index)];area=float(area)
            links.append((obj['object_id'],feature['feature_id'],area,
                          area/obj['area_m2'],area/feature['area_m2']))
            support[int(index)-begin].append(feature)
        points=project(shapely.point_on_surface(local)) if plot_id is None else None
        for offset,obj in enumerate(rows[begin:end]):
            if plot_id is None:
                point=points[offset]
                cell=(math.floor((top-point.y)/25),math.floor((point.x-left)/25))
                obj['plot_id']=plots.setdefault(cell,len(plots)+1)
            else:
                obj['plot_id']=int(plot_id)
            obj['class_auto']=obj['class_proposed']
            matches=support[offset];obj['feature_count']=len(matches)
            if matches:
                strongest=max(matches,key=lambda f:(f['score'],-f['feature_id']))
                obj['top_feature_id']=strongest['feature_id']
                if len({f['class_id'] for f in matches})>1 or strongest['class_name']!=obj['class_proposed']:
                    obj['needs_review']=1
    timings['feature_links_seconds']=time.perf_counter()-start
    start=time.perf_counter()
    fields={'object_id':'int64','plot_id':'int64','class_proposed':object,
            'class_auto':object,'class_final':object,
            'purity':'float64','needs_review':'int32','reviewed':'int32','notes':object,
            'pixel_count':'int64','area_m2':'float64','feature_count':'int32','top_feature_id':'int64'}
    gpkg=out/'classification.gpkg'
    write_layer(gpkg,'objects',rows,fields,crs)
    with sqlite3.connect(gpkg) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('CREATE UNIQUE INDEX features_feature_id ON features(feature_id)')
        db.execute('CREATE UNIQUE INDEX objects_object_id ON objects(object_id)')
        db.execute('''CREATE TABLE object_features (
            object_id INTEGER NOT NULL REFERENCES objects(object_id),
            feature_id INTEGER NOT NULL REFERENCES features(feature_id),
            intersection_area_m2 REAL NOT NULL,
            object_fraction REAL NOT NULL CHECK(object_fraction>=0 AND object_fraction<=1),
            feature_fraction REAL NOT NULL CHECK(feature_fraction>=0 AND feature_fraction<=1),
            PRIMARY KEY(object_id,feature_id))''')
        db.executemany('INSERT INTO object_features VALUES (?,?,?,?,?)',links)
        db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,description) VALUES ('object_features','attributes','object_features','Positive-area overlaps between SLIC objects and SAM3 features')")
        # Polygon QC already reads this table to populate its review class key.
        db.execute('CREATE TABLE polygon_qc_keys (layer_name TEXT PRIMARY KEY, classes_json TEXT NOT NULL)')
        key=list(dict.fromkeys(classes[cid] for cid in sorted(classes) if cid))+['unclassified']
        db.execute('INSERT INTO polygon_qc_keys VALUES (?,?)',('objects',json.dumps(list(dict.fromkeys(key)))))
        if db.execute('PRAGMA foreign_key_check').fetchall():raise RuntimeError('Broken object-feature references')
    timings['vector_write_seconds']=time.perf_counter()-start
    return rows,{'count':len(rows),'links':len(links),'flagged_for_review':sum(r['needs_review'] for r in rows),
                 'plots':len({r['plot_id'] for r in rows}),'plot_size_m':25 if plot_id is None else None,
                 'unclassified':sum(r['class_proposed']=='unclassified' for r in rows),
                 'pixel_count':sum(r['pixel_count'] for r in rows),
                 'algorithm':'SLIC, non-overlapping blocks',
                 'seeding':'Regular grid on fully valid blocks; masked SLIC on partial blocks',
                 'region_px':cfg.object_region_px,'compactness':cfg.object_compactness,
                 'block_px':cfg.object_block,'purity_review_threshold':cfg.object_purity,
                 'timings':dict(timings),
                 'proposal_rule':('Dominant saved cover class across object pixels; 0 is unclassified. Final class initially copies proposal; reviewed=0.' if cover else 'Dominant published-feature class across object pixels (peak score wins; tied scores use lowest feature_id); includes unclassified pixels. Final class initially copies proposal; reviewed=0.')}
