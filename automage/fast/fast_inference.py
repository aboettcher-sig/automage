"""Live evidence stays in memory while its immutable archive is published."""
import hashlib,json,time
import numpy as np
from PIL import Image
from .common import ROOT,entries,sha,save
from .engine import Inference
from .storage import RESULTS,METADATA

class FastInference(Inference):
    def __init__(self,model,scene,writer,publisher):
        super().__init__(model,scene);self.writer=writer;self.publisher=publisher
        self.digests={kind:sha(ROOT/f'dictionary_{kind}.json') for kind in ['fine','context']}
        self.callbacks=[];self.stats=[];self.speculating=False;self.activated=set();self.prepared=set()
    def run(self,rect,kind='fine',boxes=None,box_labels=None,reason=''):
        tick=time.perf_counter();rect=[int(round(a)) for a in rect]
        spec={'rect':rect,'kind':kind,'boxes':boxes,'box_labels':box_labels,'dictionary_sha256':self.digests[kind]}
        if kind=='context' and self.scene.context_digest:spec['context_sources_sha256']=self.scene.context_digest
        if kind=='fine' and self.scene.neighbor_reads:spec['source_boundary_reads']=True
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16];path=self.folder/key
        if str(path) in RESULTS:
            result=RESULTS[str(path)];meta=METADATA[str(path)]
            if not self.speculating:self.activate(path,result,meta,reason)
            return path,result,meta
        path.mkdir(parents=True,exist_ok=True);rgb,valid=self.scene.read(rect);read_done=time.perf_counter()
        self.vision,encode=self.model.encode(rgb)
        es=entries(kind);result=self.model.predict(self.vision,valid,es,boxes,box_labels);result['entries']=es
        result['_cache_key']=str(path);RESULTS[str(path)]=result
        meta={**spec,'key':key,'reason':reason,'scene':self.scene.name,'encode_seconds':encode,'model_seconds':result['seconds'],
              'wall_seconds':time.perf_counter()-tick,'read_seconds':read_done-tick,'prompts':len(es),'instances':len(result['records']),
              'gsd_m':rect[2]/1008*self.scene.gsd,'cache_reused':False,'encoding_cache_reused':False,
              'semantic_storage':'float16 sigmoid, threshold 0, NaN invalid; lossless sam3_probability_residual_v1 encoding','detection_threshold':.5,'mask_threshold':.5,
              'imagery_source_manifest':self.scene.last_read_manifest}
        METADATA[str(path)]=meta
        Image.fromarray(rgb).save(path/'image.jpg',quality=90)
        if not self.speculating:self.activate(path,result,meta,reason)
        else:self.prepare(path,result,meta)
        self.stats.append(meta);print(json.dumps({'view':key,'kind':kind,'seconds':round(time.perf_counter()-tick,3)}),flush=True)
        return path,result,meta

    def activate(self,path,result,meta,reason):
        if str(path) in self.activated:return
        self.activated.add(str(path));meta['reason']=reason
        save(path/'observations.json',{k:v for k,v in result.items() if k not in ['probabilities','semantic_base','probability_residual','masks','_cache_key']})
        save(path/'complete.json',meta)
        self.writer.submit(path,result)
        for f in ['complete.json','observations.json','image.jpg']:self.publisher.submit(path/f)
        manifest=meta.get('imagery_source_manifest')
        if manifest:
            from pathlib import Path
            source_manifest=Path(manifest)
            self.publisher.submit(source_manifest)
            if source_manifest.name.endswith('_sources.json'):
                imagery=source_manifest.with_name(source_manifest.name.replace('_sources.json','.npz'))
                if imagery.exists():self.publisher.submit(imagery)
        self.prepare(path,result,meta)

    def prepare(self,path,result,meta):
        if str(path) in self.prepared:return
        self.prepared.add(str(path))
        for callback in self.callbacks:callback(path,result,meta)
