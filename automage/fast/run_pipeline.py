"""Bounded input, GPU and complete-output stages for multiscale classification."""
import argparse
import json
import os
import re
import shutil
import time
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack


def main(argv=None):
    started = time.perf_counter()
    from .options import parser, validate, validate_grid
    args = parser().parse_args(argv)
    items = validate(args)
    with ExitStack() as resources:
        root = Path(args.output).resolve()
        if root.exists() and any(root.iterdir()):
            raise ValueError('Choose an empty output directory')
        destination=Path(args.publish).resolve()
        if destination==root or destination in root.parents or root in destination.parents:
            raise ValueError('Local staging and server publication must be separate directories')
        if destination.exists() and any(destination.iterdir()):raise ValueError('Choose an empty server output directory')
        root.mkdir(parents=True, exist_ok=True)
        os.environ['AUTOMAGE_RUN_ROOT'] = str(root)
        os.environ['AUTOMAGE_IO_WORKERS'] = str(args.io_workers)
        os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
        os.environ['OGR_GPKG_ALLOW_THREADED_RTREE'] = 'NO'

        for name, source in [('dictionary_fine.json', args.fine_dictionary),
                             ('dictionary_context.json', args.context_dictionary)]:
            shutil.copyfile(source, root / name)
        policy = json.loads(Path(args.policy).read_text())
        policy_path=root/'policies'/(policy['version']+'.json')
        policy_path.parent.mkdir()
        policy_path.write_text(json.dumps(policy,indent=2)+'\n')
        os.environ['AUTOMAGE_POLICY']=str(policy_path)
        from .common import save, window_grid,sha
        from .fast_scene import SourceCache, FastScene
        cache = SourceCache(root / 'source_cache', limit=int(args.cache_gib * 1024**3))
        resources.callback(cache.close)
        input_pool = resources.enter_context(ThreadPoolExecutor(1))
        first_source=Path(items[0]['source'] if isinstance(items[0],dict) else items[0]).resolve()
        def stage_first_source():
            tick=time.perf_counter();cache.stage(first_source);return tick
        bootstrap_queued=time.perf_counter()
        bootstrap=input_pool.submit(stage_first_source)

        # Import/model initialization overlaps the first real source transfer.
        import numpy as np
        import rasterio
        import torch
        from scipy import ndimage as ndi
        from .fast_inference import FastInference
        from .multiscale import SummaryState
        from .summary_state import SUMMARIES, QUALITY
        from .storage import Publisher, EvidenceWriter, RESULTS, FIELDS, METADATA, PROJECTIONS, TRANSFER_GATE, cleanup_scene
        from .objects import context_regions, reconcile
        from .geometry import observations
        from .identities import identities
        from .multiscale import run_strategy
        from .export import export,write_class_products
        from .adapter import CombinedSam
        from automage.config import Config
        from automage.raster import rendering

        output_pool = resources.enter_context(ThreadPoolExecutor(1))
        publication_pool = resources.enter_context(ThreadPoolExecutor(2))
        state_pool = resources.enter_context(ThreadPoolExecutor(1))
        geometry_pool = resources.enter_context(ThreadPoolExecutor(1))
        render_pool = resources.enter_context(ThreadPoolExecutor(1))
        planning_pool = resources.enter_context(ThreadPoolExecutor(1))
        records, infos, publications = [], [], []
        common_publisher = Publisher(root, args.publish)
        resources.callback(common_publisher.close)

        def prefetch_boundaries(scene):
            tick=time.perf_counter()
            with TRANSFER_GATE.phase():
                list(cache.pool.map(cache.stage,scene.boundary_prefetch_sources))
            return time.perf_counter()-tick

        def prepare(item):
            first=item is items[0]
            queued=bootstrap_queued if first else time.perf_counter()
            bootstrap_started=bootstrap.result() if first else None
            with TRANSFER_GATE.phase():
                prepared=prepare_locked(item)
                if bootstrap_started is not None:prepared['input_started']=bootstrap_started
                prepared["input_queued"]=queued
                return prepared

        def prepare_locked(item):
            tick = time.perf_counter()
            item = {'source': item} if isinstance(item, str) else dict(item)
            source = Path(item['source']).resolve()
            rr, cc = map(int, re.match(r'(\d+)_(\d+)', source.name).groups())
            available = cache.directory(source.parent)
            # A 1 m context for either registered family needs at most a 5 x 5 neighborhood.
            protected = [p for (r, c), p in available.items() if abs(r-rr) <= 2 and abs(c-cc) <= 2]
            cache.protect(protected)
            staged = cache.stage(source)
            with rasterio.open(staged['path']) as ds:
                gsd=validate_grid(ds)
                info = {**item, 'id': item.get('id', source.stem), 'source': str(source),
                        'width': ds.width, 'height': ds.height, 'crs': str(ds.crs),
                        'transform': list(ds.transform),
                        'gsd_m': gsd,
                        'stretch': rendering(ds, [1, 2, 3]), 'round': 1,
                        'policy': policy['version'], 'role': 'application'}
            families=policy.get('multiscale',{}).get('rendering_source_families',{})
            if not info.get('family'):
                for component,family in families.items():
                    if component in source.parts:info['family']=family;break
            reference=policy.get('multiscale',{}).get('rendering_reference',{}).get(info.get('family',info['id'].split('_')[0]))
            if reference is not None:
                original=info['stretch'];ratio=float(np.median([(b-a)/max(d-c,1) for (a,b),(c,d) in zip(original,reference)]))
                info['rendering_span_ratio']=ratio;info['original_stretch']=original
                if ratio<policy['multiscale'].get('minimum_rendering_span_ratio',.25):info['stretch']=reference;info['rendering_adjusted']=True
            infos.append(info)
            save(root / 'scenes.json', infos)
            scene = FastScene(info, cache, prepared_inputs=args.prepared_inputs)
            scene.neighbor_reads = policy.get('neighbor_fine', False)
            side = round(1008 / scene.gsd)
            rect = [round((scene.width-side)/2), round((scene.height-side)/2), side, side]
            context_rect=rect
            scene.prepare_context(context_rect)
            for fine_rect in [[0,0,scene.width,scene.height]]:
                scene.read(fine_rect)
            ready = time.perf_counter()
            return dict(info=info, scene=scene,
                        protected=protected, input_started=tick, input_ready=ready,
                        context_rect=context_rect)

        def prepare_rgb(scene):
            tick=time.perf_counter()
            # Independent dataset handle: GDAL RasterIO is never shared between threads.
            with rasterio.open(scene.folder/'image.tif') as ds:
                raw=ds.read([1,2,3]).astype('float32')
            for k,(lo,hi) in enumerate(scene.stretch):raw[k]=(raw[k]-lo)/max(hi-lo,1e-6)*255
            rgb=np.clip(raw.transpose(1,2,0),0,255).astype('uint8');rgb[~scene.valid]=0
            gradient=ndi.gaussian_gradient_magnitude(rgb.astype('float32').mean(2)/255,.7)
            return rgb,gradient,time.perf_counter()-tick

        def classify(prepared, model):
            tick = time.perf_counter()
            scene, info = prepared['scene'], prepared['info']
            prepared['rgb_future']=render_pool.submit(prepare_rgb,scene)
            if scene.prepared_context_reused:
                source=Path(info['source']);rr,cc=map(int,re.match(r'(\d+)_(\d+)',source.name).groups())
                available=cache.directory(source.parent)
                scene.boundary_prefetch_sources=[available[key] for key in [(rr-1,cc),(rr+1,cc),(rr,cc-1),(rr,cc+1)] if key in available]
                prepared['boundary_future']=input_pool.submit(prefetch_boundaries,scene)
            publisher = Publisher(root, args.publish)
            writer = EvidenceWriter(publisher,workers=args.archive_workers)
            resources.callback(publisher.close)
            resources.callback(writer.close)
            engine = FastInference(model, scene, writer, publisher)
            engine.initial_state_pool=planning_pool
            state = SummaryState(scene, policy, size=scene.width)
            state_jobs, geometry_jobs, context_jobs = [], [], []

            def arrived(path, result, meta):
                if meta['kind'] == 'fine':
                    state_jobs.append(state_pool.submit(state.add, path, result, meta))
                    geometry_jobs.append(geometry_pool.submit(observations, [path]))
                else:
                    if policy.get('multiscale',{}).get('context_competition'):state_jobs.append(state_pool.submit(state.add,path,result,meta))
                    context_jobs.append(geometry_pool.submit(context_regions, [path], scene, policy))

            engine.callbacks.append(arrived)
            manifest = run_strategy(scene, engine, policy, 'window')
            prepared.update(publisher=publisher, writer=writer, state=state,
                            state_jobs=state_jobs, geometry_jobs=geometry_jobs,
                            context_jobs=context_jobs, manifest=manifest,
                            model_started=tick, model_finished=time.perf_counter(),
                            actual_views=engine.stats)
            return prepared

        def finish(prepared):
            info, scene = prepared['info'], prepared['scene']
            publisher, writer, state = prepared['publisher'], prepared['writer'], prepared['state']
            tick = time.perf_counter()
            for job in prepared['state_jobs']:
                job.result()
            finish_stages={'state_wait':time.perf_counter()-tick};mark=time.perf_counter()
            assert state.views == prepared['manifest']['views']
            obs = [row for job in prepared['geometry_jobs'] for row in job.result()]
            obs.sort(key=lambda r: (r['scale'], -r['score'], r['view'], r['mask'], r['part']))
            contexts = [row for job in prepared['context_jobs'] for row in job.result()]
            finish_stages['geometry_wait']=time.perf_counter()-mark;mark=time.perf_counter()
            decision = state.decision()
            finish_stages['decision']=time.perf_counter()-mark;mark=time.perf_counter()
            prepared['rgb'],prepared['gradient'],rgb_seconds=prepared['rgb_future'].result()
            decision.pop('score_fields', None)
            visuals=render_pool.submit(write_class_products,root/'products/window'/info['id'],decision,scene,prepared['rgb'],
                                       {'policy':policy,'views':prepared['manifest']['views'],'method':'window'},publisher)
            objects, events = reconcile(obs, hierarchical=policy.get('hierarchical_groups', False))
            finish_stages['reconcile']=time.perf_counter()-mark;mark=time.perf_counter()
            ids, meta = identities(decision['classes'], objects, prepared['rgb'], prepared['gradient'],workers=args.object_workers)
            finish_stages['identities']=time.perf_counter()-mark;mark=time.perf_counter()
            core = decision, objects, events, ids, meta, prepared['rgb']
            stats = export(info, 'window', state, obs, contexts, scene, prepared_core=core,prepared_visuals=visuals,publisher=publisher)

            save(root/'products/window'/info['id']/'decision_rules.json',{'weak_dense_pixels':int((decision['provenance']==5).sum()),'broad_protected_pixels':int((decision['provenance']==6).sum()),'rules':policy.get('multiscale',{})})
            exported = time.perf_counter()
            writer.finish()
            boundary_prefetch_seconds=prepared['boundary_future'].result() if 'boundary_future' in prepared else 0.
            for folder in [root/'products/window'/info['id'], root/'runs'/info['id'], root/'data'/info['id']]:
                for path in folder.rglob('*'):
                    if path.is_file() and path.name != 'image.tif':
                        if path==root/'products/window'/info['id']/'complete.json':continue
                        publisher.submit(path)
            writer.close()
            record = dict(scene=info['id'],
                          input_queued_seconds=prepared['input_queued']-started,
                          input_started_seconds=prepared['input_started']-started,
                          input_ready_seconds=prepared['input_ready']-started,
                          model_started_seconds=prepared['model_started']-started,
                          model_finished_seconds=prepared['model_finished']-started,
                          input_preparation_seconds=prepared['input_ready']-prepared['input_started'],
                          queue_seconds=prepared['model_started']-prepared['input_ready'],
                          inference_scheduling_seconds=prepared['model_finished']-prepared['model_started'],
                          output_seconds=exported-tick, output_stages=finish_stages, rgb_preparation_seconds=rgb_seconds,
                          encoding_prediction_seconds=sum(v['encode_seconds']+v['model_seconds'] for v in prepared['actual_views']),
                          actual_views=len(prepared['actual_views']),
                          prepared_context_reused=scene.prepared_context_reused,
                          boundary_prefetch_seconds=boundary_prefetch_seconds,
                          views=stats['cover_views']+stats['context_views'],
                          coverage=stats['coverage'], objects=stats['objects'], complete=True)
            prefix = str(root/'raw'/info['id'])+'/'
            for mapping in [RESULTS, FIELDS, METADATA, PROJECTIONS, SUMMARIES, QUALITY]:
                for key in list(mapping):
                    if str(key[0] if isinstance(key, tuple) else key).startswith(prefix):
                        mapping.pop(key, None)
            cache.release(prepared['protected'])
            return publication_pool.submit(verify_publication, record, publisher, exported)

        def verify_publication(record, publisher, exported):
            publisher.finish()
            publisher.copy(root/'products/window'/record['scene']/'complete.json')
            finished = time.perf_counter()
            record.update(verified_server_seconds=finished-started,
                          seconds_to_verified_server=finished-started-record['input_started_seconds'],
                          publication_tail_seconds=finished-exported,
                          under_60_seconds=finished-started-record['input_started_seconds']<60)
            folder=root/'runs'/record['scene']
            if not args.keep_local:
                tick=time.perf_counter();record['cleanup']=cleanup_scene(root,record['scene'],publisher.records)
                record['cleanup_seconds']=time.perf_counter()-tick
            save(folder/'pipeline_timing.json', record)
            publisher.copy(folder/'pipeline_timing.json')
            save(folder/'publication_manifest.json', publisher.records)
            publisher.copy(folder/'publication_manifest.json')
            publisher.close()
            print('TILE_COMPLETE '+json.dumps(record), flush=True)
            return record

        next_input = input_pool.submit(prepare, items[0]) if items else None
        initialized = time.perf_counter()
        model = CombinedSam(Config(dictionary=str(root/'dictionary_fine.json'),
                                   model=args.model,
                                   autocast_dtype='float16'),gpu_codec=False,reuse_image_attention=True,pack_masks_on_device=True,lean_postprocess=True)
        resources.callback(model.close)
        model.single_image_attention=True
        model_startup = time.perf_counter()-initialized
        torch.set_num_threads(args.cpu_threads)
        code=Path(__file__).resolve().parent
        try:power_profile=subprocess.check_output(['powerprofilesctl','get'],text=True,timeout=3).strip()
        except (OSError,subprocess.SubprocessError):power_profile='unavailable'
        save(root/'runtime.json',{'argv':sys.argv,'options':vars(args),'python':sys.version,'numpy':np.__version__,
            'torch':torch.__version__,'hip':torch.version.hip,'gpu':torch.cuda.get_device_name(0),
            'parameter_dtype':'float32','autocast_dtype':'float16','prompt_batch':model.batch,'system_power_profile':power_profile,'cpu_threads':args.cpu_threads,'archive_workers':args.archive_workers,
            'source_sha256':{str(p.relative_to(code)):sha(p) for p in code.rglob('*.py')},
            'model_directory':str(Path(args.model).resolve()),
            'local_output_directory':str(root),'publication_directory':str(destination),
            'prepared_input_directory':args.prepared_inputs,'prediction_cache_reused':False})
        resources.enter_context(torch.autocast('cuda',dtype=torch.float16))
        pending_output = None
        for i, item in enumerate(items):
            prepared = next_input.result()
            if i+1 < len(items) and not args.sequential:
                next_input = input_pool.submit(prepare, items[i+1])
            else:
                next_input = None
            prepared = classify(prepared, model)
            if pending_output is not None:
                publications.append(pending_output.result())
            pending_output = output_pool.submit(finish, prepared)
            if args.sequential:
                published=pending_output.result()
                published.result()
                publications.append(published)
                pending_output=None
                if i+1<len(items) and not (root/'STOP_AFTER_TILE').exists():next_input=input_pool.submit(prepare,items[i+1])
            if (root/'STOP_AFTER_TILE').exists():
                # A prefetched input is allowed to finish, but it is not classified.
                break
        if pending_output is not None:
            publications.append(pending_output.result())
        if next_input is not None:
            unused = next_input.result()
            unused['scene'].close()
            cache.release(unused['protected'])
        records = [future.result() for future in publications]
        elapsed = time.perf_counter()-started
        records.sort(key=lambda r: r['verified_server_seconds'])
        summary = dict(state='complete' if len(records)==len(items) else 'stopped_after_tile',
                       requested_tiles=len(items), completed_tiles=len(records),
                       model_startup_seconds=model_startup, elapsed_seconds=elapsed,
                       complete_batch_seconds_per_tile=elapsed/len(records) if records else None,
                       cold_first_tile_seconds=records[0]['verified_server_seconds'] if records else None,
                       completion_interval_seconds_per_tile=(records[-1]['verified_server_seconds']-records[0]['verified_server_seconds'])/(len(records)-1) if len(records)>1 else None,
                       all_tile_latencies_under_60_seconds=bool(records) and all(r['under_60_seconds'] for r in records),
                       batch_average_under_60_seconds=bool(records) and elapsed/len(records)<60,
                       tiles=records)
        save(root/'timings.json', records)
        save(root/'application_complete.json', summary)
        for path in [root/'scenes.json', root/'timings.json', root/'application_complete.json',root/'runtime.json',
                     root/'dictionary_fine.json', root/'dictionary_context.json',
                     root/'policies'/(policy['version']+'.json')]:
            common_publisher.submit(path)
        common_publisher.finish()
        print('APPLICATION_COMPLETE '+json.dumps(summary), flush=True)
        if not args.keep_local and len(records)==len(items):shutil.rmtree(root/'source_cache')
        return summary


if __name__ == '__main__':
    main()
