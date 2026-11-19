"""Continuous per-prompt SAM3 semantic probabilities on the inference grid."""
import json
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from affine import Affine

from .config import ROOT, load_dictionary, concepts, sha, model_sha, write_json
from .raster import plan, rendering, read_window

OUTPUT_FILES = ('semantic_probabilities.tif', 'semantic_labels.tif',
                'semantic_probability.tif', 'prompts.json', 'dictionary.json')
CODE_FILES = ('config.py', 'raster.py', 'model.py', 'pipeline.py', 'semantic.py',
              'deliverables.py', 'staging.py')


def classify(source, out, cfg, concept_ids=None, model=None, deadline=None):
    source, out = Path(source).resolve(), Path(out).resolve()
    start = time.monotonic()
    deadline = min(deadline or float('inf'), start + cfg.wall_seconds)
    dictionary = load_dictionary(cfg.dictionary)
    types = concepts(dictionary)
    selected = set(concept_ids or [t['id'] for t in types])
    if selected - {t['id'] for t in types}:
        raise ValueError('Unknown concept selection')
    entries = []
    for i, t in enumerate(types):
        if t['id'] not in selected:
            continue
        c = dictionary['classes'][t['class_id']-1]
        for prompt in t['prompts']:
            entries.append(dict(band=len(entries)+1, concept_index=i,
                concept_id=t['id'], class_id=t['class_id'], class_key=c['id'],
                source_prompt_id=c.get('source_prompt_id'), prompt=prompt))
    if not entries or len(entries) >= 65535:
        raise ValueError('Semantic export requires 1–65534 prompt entries')
    info = plan(source, cfg)
    identity = dict(source_sha256=sha(source), dictionary_sha256=sha(cfg.dictionary),
        config={k:v for k,v in cfg.asdict().items() if k!='resume'},
        selected_concepts=sorted(selected), model_path=str(Path(cfg.model).resolve()))
    identity = json.loads(json.dumps(identity))
    if out.exists():
        if not cfg.resume:
            raise FileExistsError('Existing outputs immutable; use a new directory')
        old = json.loads((out/'provenance.json').read_text())
        summary = json.loads((out/'summary.json').read_text())
        if old['identity'] != identity or summary['state'] != 'complete':
            raise ValueError('Resume identity mismatch or incomplete run')
        if old['model_sha256'] != model_sha(cfg.model):
            raise ValueError('Model changed')
        for name, digest in old['code_sha256'].items():
            if sha(ROOT/name) != digest:
                raise ValueError('Resume code differs: '+name)
        for name, digest in summary['output_sha256'].items():
            if sha(out/name) != digest:
                raise ValueError('Output changed: '+name)
        return summary
    out.mkdir(parents=True)
    write_json(out/'input.json', info)
    write_json(out/'config.json', cfg.asdict())
    write_json(out/'dictionary.json', dictionary)
    write_json(out/'prompts.json', entries)
    write_json(out/'provenance.json', dict(identity=identity, model_sha256=model_sha(cfg.model),
        code_sha256={name:sha(ROOT/name) for name in CODE_FILES}, originals_preserved=True))
    width, height = info['analysis_size']
    profile = dict(driver='GTiff', width=width, height=height, count=len(entries),
        crs=info['crs'], transform=Affine(*info['transform'][:6])*Affine.scale(info['factor']),
        dtype='float32', nodata=np.nan, tiled=True, blockxsize=256, blockysize=256,
        compress='deflate', predictor=3, BIGTIFF='IF_SAFER', SPARSE_OK=True)
    summary = dict(state='started', planned_windows=len(info['windows']), processed_windows=0,
        prompt_entries=len(entries), primary_output='semantic_probabilities.tif',
        semantic_probabilities_thresholded=False, semantic_cutoff=0.0,
        overlap_reduction='pixelwise maximum per prompt',
        output_grid=dict(width=width,height=height,transform=list(profile['transform']),
                         crs=info['crs'],ground_gsd_m=info['presented_ground_gsd_m']),
        label_meaning='1-based probability band with highest probability; 0=no positive score; 65535=nodata')
    own = model is None
    valid_all = np.zeros((height,width), bool)
    executed = np.zeros_like(valid_all)
    try:
        if own:
            from .model import Sam3
            model = Sam3(cfg)
        with rasterio.open(source) as src, rasterio.open(out/'semantic_probabilities.tif','w+',**profile) as scores:
            scores.update_tags(meaning='SAM3 semantic head sigmoid probabilities; no cutoff',
                thresholded='false',cutoff='0',overlap_reduction='maximum',band_identity='prompts.json')
            for entry in entries:
                band=entry['band']
                scores.set_band_description(band,entry['prompt'])
                scores.update_tags(band,**{k:str(v) for k,v in entry.items() if v is not None})
            stretch = rendering(src,cfg.bands)
            summary['rendering_stretch'] = stretch
            # Determine validity on exactly the same padded/resampled grid as inference.
            for window in info['windows']:
                _, valid, _ = read_window(src,window,info,cfg,stretch)
                x,y,w,h = window
                valid_all[y:y+h,x:x+w] |= valid[:h,:w]
            for wi,window in enumerate(info['windows']):
                if cfg.max_windows is not None and wi>=cfg.max_windows:
                    break
                if time.monotonic()>=deadline-cfg.evaluation_reserve_seconds:
                    summary['state']='inconclusive_inference_budget'
                    break
                rgb, valid, _ = read_window(src,window,info,cfg,stretch)
                x,y,w,h = window
                seen=set()
                for entry,prob in model.infer_semantic(rgb,entries,deadline-cfg.evaluation_reserve_seconds):
                    band=entry['band']
                    if band in seen:
                        raise ValueError('Duplicate prompt result')
                    seen.add(band)
                    prob=np.asarray(prob,dtype=np.float32)
                    if prob.shape != (cfg.tile,cfg.tile) or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:
                        raise ValueError('Invalid semantic probability array')
                    a=np.where(valid[:h,:w],prob[:h,:w],np.nan)
                    old=scores.read(band,window=Window(*window))
                    scores.write(np.fmax(old,a),band,window=Window(*window))
                if seen != set(range(1,len(entries)+1)):
                    raise ValueError('Missing prompt results')
                executed[y:y+h,x:x+w]=True
                summary['processed_windows']+=1
                print(json.dumps(dict(window=wi+1,total=len(info['windows']),
                    seconds=round(time.monotonic()-start,2),semantic_prompts=len(entries))),flush=True)
        labels_profile={**profile,'count':1,'dtype':'uint16','nodata':65535,'predictor':2}
        maximum_profile={**profile,'count':1}
        with rasterio.open(out/'semantic_probabilities.tif') as scores, \
             rasterio.open(out/'semantic_labels.tif','w',**labels_profile) as labels, \
             rasterio.open(out/'semantic_probability.tif','w',**maximum_profile) as maximum:
            labels.update_tags(meaning=summary['label_meaning'],band_identity='prompts.json')
            maximum.update_tags(meaning='Maximum semantic probability across prompts; no cutoff')
            for _,window in scores.block_windows(1):
                a=scores.read(window=window)
                valid=np.isfinite(a).any(0)
                safe=np.where(np.isfinite(a),a,-1)
                high=safe.max(0)
                winner=(safe.argmax(0)+1).astype('uint16')
                winner[high==0]=0
                winner[~valid]=65535
                high[~valid]=np.nan
                labels.write(winner,1,window=window)
                maximum.write(high,1,window=window)
        missing=int((valid_all&~executed).sum())
        summary['coverage']=dict(valid_pixels=int(valid_all.sum()),unexecuted_valid_pixels=missing)
        summary['model']=model.metadata
        summary['repairs']=model.repairs
        if summary['state']=='started':
            summary['state']='complete' if summary['processed_windows']==len(info['windows']) and not missing else 'incomplete_window_limit'
        if time.monotonic()>deadline:
            summary['state']='inconclusive_wall_budget'
        if sum(p.stat().st_size for p in out.iterdir() if p.is_file())>cfg.output_bytes:
            raise RuntimeError('Output byte budget exceeded')
    except Exception as exc:
        summary.update(state='inconclusive_execution',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if own and model is not None:
            model.close()
        summary['seconds']=time.monotonic()-start
        summary['output_sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='summary.json'}
        write_json(out/'summary.json',summary)
    return summary
