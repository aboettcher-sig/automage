"""Same native-grid raster/vector outputs for all compared methods."""
import sys,json,time,gc,argparse
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
import rasterio
from PIL import Image
from .common import ROOT,Scene,PALETTE,save,sha,resolve
from .engine import State,load_result
from .objects import reconcile,export_vectors,context_regions
from .geometry import observations
from .identities import identities
from .multiscale import SummaryState

def raster(path,a,scene,description):
    with rasterio.open(path,'w',driver='GTiff',width=scene.width,height=scene.height,count=1,dtype=a.dtype,crs=scene.ds.crs,
                       transform=scene.tf,tiled=True,compress='deflate',predictor=2,zlevel=1,num_threads=2) as ds:
        ds.write(a,1);ds.write_mask(scene.valid.astype('uint8')*255);ds.set_band_description(1,description)
        if a.dtype=='uint8' and path.stem=='classes':ds.write_colormap(1,{i:tuple(map(int,c))+(255,) for i,c in enumerate(PALETTE)})
    if path.stem=='classes':
        from .class_metadata import annotate_class_raster
        annotate_class_raster(path,ROOT/'dictionary_fine.json',a,scene.valid)

def write_class_products(out,d,scene,rgb,cache_spec,publisher=None):
    """Independent raster and preview export, overlapped with object assembly."""
    started=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    classes=d['classes'];score=d['score'].astype('float32');score[~scene.valid]=np.nan
    raster(out/'classes.tif',classes,scene,'Cover class')
    if publisher:
        publisher.submit(out/'classes.tif')
        publisher.submit(out/'classes.tif.aux.xml')
    raster(out/'decision_score.tif',score,scene,'Decision evidence including any configured class priority; not calibrated accuracy')
    if publisher:publisher.submit(out/'decision_score.tif')
    raster(out/'unresolved.tif',d['unresolved'].astype('uint8'),scene,'1 valid pixel without accepted cover evidence')
    if publisher:publisher.submit(out/'unresolved.tif')
    raster(out/'provenance.tif',d['provenance'],scene,'0 no data/unresolved; 1 instance; 2 dense separation; 3 scale agreement; 4 object consensus; 5 weak dense maximum; 6 broad-surface protection; 7 context-supported class competition')
    if publisher:publisher.submit(out/'provenance.tif')
    save(out/'raster_spec.json',cache_spec)
    Image.fromarray(PALETTE[classes]).resize((1200,1200),Image.Resampling.NEAREST).save(out/'classes.png')
    Image.fromarray(rgb).resize((1200,1200)).save(out/'image.jpg',quality=94)
    overlay=(rgb.astype('float32')*.65+PALETTE[classes]*.35).astype('uint8')
    Image.fromarray(overlay).resize((1200,1200)).save(out/'overlay.jpg',quality=93)
    if publisher:
        for name in ['classes.png','image.jpg','overlay.jpg','raster_spec.json']:publisher.submit(out/name)
    return time.perf_counter()-started

def export(info,method,prepared_state=None,prepared_observations=None,prepared_context=None,prepared_scene=None,prepared_core=None,prepared_visuals=None,publisher=None):
    started=time.perf_counter();stages={};mark=started;scene=prepared_scene or Scene(info);out=ROOT/'products'/method/scene.name;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():scene.close();return
    policy=json.loads((ROOT/'policies'/(info.get('policy',f"round_{min(info['round'],3)}")+'.json')).read_text())
    if method.startswith('native'):policy=json.loads((ROOT/'policies/round_1.json').read_text())
    if method in ['native','native_dense','initial']:
        manifest=json.loads((ROOT/'runs'/scene.name/('native.json' if method.startswith('native') else 'initial.json')).read_text())
    else:manifest=json.loads((ROOT/'runs'/scene.name/method/'manifest.json').read_text())
    paths=list(dict.fromkeys(manifest['views']));context=manifest.get('context_views',[])
    # The same context output is available to each method's product without
    # changing its cover labels; its inference cost is reported separately.
    if not context:context=json.loads((ROOT/'runs'/scene.name/'initial.json').read_text())['context_views']
    cache_spec={'policy':policy,'views':paths,'method':method}
    old_spec=json.loads((out/'raster_spec.json').read_text()) if (out/'raster_spec.json').exists() else None
    raster_cached=prepared_core is None and old_spec==cache_spec and all((out/f'{k}.tif').exists() for k in ['classes','decision_score','unresolved','provenance'])
    if prepared_core is not None:
        d,ready_objects,ready_events,ready_ids,ready_meta,ready_rgb=prepared_core
    elif raster_cached:
        d={}
        for key,file in [('classes','classes'),('score','decision_score'),('unresolved','unresolved'),('provenance','provenance')]:
            with rasterio.open(out/f'{file}.tif') as ds:
                assert ds.shape==(scene.height,scene.width) and ds.transform==scene.tf
                d[key]=ds.read(1)
        d['unresolved']=d['unresolved'].astype(bool)
    else:
        state=prepared_state
        if state is None:
            state=SummaryState(scene,policy,size=scene.width)
            for p in paths:
                path=resolve(p);meta=json.loads((path/'complete.json').read_text());state.add(path,load_result(path),meta)
        if method=='native':
            s=state.support.max(0);classes=s.argmax(0).astype('uint8');score=s.max(0).astype('float32')
            classes[(score==0)|(~scene.valid)]=0
            d={'classes':classes,'score':score,'unresolved':scene.valid&(classes==0),'provenance':(classes>0).astype('uint8')}
            del s
        else:
            d=state.decision();d.pop('score_fields',None)
            if state.consensus_events:save(out/'object_consensus.json',state.consensus_events)
        del state;gc.collect()
    if prepared_state is not None and prepared_state.consensus_events:save(out/'object_consensus.json',prepared_state.consensus_events)
    classes=d['classes'];score=d['score'].astype('float32');score[~scene.valid]=np.nan
    if prepared_visuals is not None:prepared_visuals.result()
    else:
        raster(out/'classes.tif',classes,scene,'Cover class')
        raster(out/'decision_score.tif',score,scene,'Decision evidence including any configured class priority; not calibrated accuracy')
        raster(out/'unresolved.tif',d['unresolved'].astype('uint8'),scene,'1 valid pixel without accepted cover evidence')
        raster(out/'provenance.tif',d['provenance'],scene,'0 no data/unresolved; 1 instance; 2 dense separation; 3 scale agreement; 4 object consensus; 5 weak dense maximum; 6 broad-surface protection; 7 context-supported class competition')
        save(out/'raster_spec.json',cache_spec)
    if prepared_core is None:gc.collect()
    stages['class_rasters']=time.perf_counter()-mark;mark=time.perf_counter()
    obs=prepared_observations if prepared_observations is not None else observations(paths);stages['observation_geometry']=time.perf_counter()-mark;mark=time.perf_counter()
    objects,events=(ready_objects,ready_events) if prepared_core is not None else reconcile(obs,hierarchical=policy.get('hierarchical_groups',False));stages['reconcile']=time.perf_counter()-mark;mark=time.perf_counter()
    ctx=prepared_context if prepared_context is not None else (context_regions(context,scene,policy) if policy.get('semantic_context_groups') else observations(context))
    stages['context_geometry']=time.perf_counter()-mark;mark=time.perf_counter()
    if prepared_core is not None:rgb=ready_rgb;ids,meta=ready_ids,ready_meta
    else:
        rgb,_=scene.read([0,0,scene.width,scene.height],scene.width)
        ids,meta=identities(classes,objects,rgb)
    raster(out/'objects.tif',ids,scene,'Reconciled scene object/region ID; unresolved pixels remain 0')
    if publisher:publisher.submit(out/'objects.tif')
    stages['id_raster']=time.perf_counter()-mark;mark=time.perf_counter()
    vector_summary=export_vectors(out,scene,ids,classes,meta,objects,ctx,events)
    if publisher:
        for name in ['classification.gpkg','relationships.json','rejected_relationships.json','identity_events.json','object_metadata.json']:publisher.submit(out/name)
    stages['vector_relationship_export']=time.perf_counter()-mark;mark=time.perf_counter()
    lut=np.zeros(max(meta,default=0)+1,'uint8')
    for i,m in meta.items():lut[i]=m['class_id']
    assert np.all(lut[ids]==classes)
    assert vector_summary['vector_pixels']==int(np.count_nonzero(ids))
    if prepared_visuals is None:
        Image.fromarray(PALETTE[classes]).resize((1200,1200),Image.Resampling.NEAREST).save(out/'classes.png')
        Image.fromarray(rgb).resize((1200,1200)).save(out/'image.jpg',quality=94)
        overlay=(rgb.astype('float32')*.65+PALETTE[classes]*.35).astype('uint8')
        Image.fromarray(overlay).resize((1200,1200)).save(out/'overlay.jpg',quality=93)
    calls=[json.loads((resolve(p)/'complete.json').read_text()) for p in paths]
    stats={'scene':scene.name,'method':method,'round':info['round'],'gsd_m':scene.gsd,'shape':[scene.height,scene.width],
           'valid_pixels':int(scene.valid.sum()),'supported_pixels':int((classes[scene.valid]>0).sum()),
           'coverage':float((classes[scene.valid]>0).mean()),'unresolved_pixels':int(d['unresolved'].sum()),
           'export_seconds':time.perf_counter()-started,'export_stage_seconds':stages,'raster_cache_reused':raster_cached,'cover_views':len(paths),'context_views':len(context),
           'cover_inference_seconds':sum(c['encode_seconds']+c['model_seconds'] for c in calls),
           'view_loop_save_seconds':sum(c['wall_seconds'] for c in calls),'cover_prompt_evaluations':sum(c['prompts'] for c in calls),
           'native_prompt_evaluations':sum(c['prompts'] for c in calls if c['gsd_m']<scene.gsd*1.1),
           'provenance_pixels':{str(k):int(np.count_nonzero(d['provenance'][scene.valid]==k)) for k in range(8)},
           'class_pixels':{str(k):int(np.count_nonzero(classes[scene.valid]==k)) for k in np.unique(classes[scene.valid])},
           **vector_summary,'identity_scope':'reconciled across all views of this scene; cross-scene registry pending',
           'checks':{'class_id_consistent':True,'raster_vector_area_equal':True,'all_on_native_grid':True},'views':paths,'context':context}
    stats['weak_dense_pixels']=int((d['provenance']==5).sum());stats['broad_protected_pixels']=int((d['provenance']==6).sum())
    save(out/'complete.json',stats);print(json.dumps({k:stats[k] for k in ['scene','method','coverage','export_seconds','objects']}),flush=True);scene.close();return stats
