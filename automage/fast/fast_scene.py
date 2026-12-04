"""Reuse local sources; assemble context from parallel, independent raster reads."""
import hashlib,math,re,os,time,threading,json,shutil
from pathlib import Path
from collections import OrderedDict,Counter
from concurrent.futures import ThreadPoolExecutor,Future
import numpy as np
import rasterio
from rasterio.windows import Window
from .common import Scene,save,source_digest

class SourceCache:
    def __init__(self,root,limit=8*1024**3):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.limit=limit
        self.protected=Counter();self.files=OrderedDict();self.lock=threading.Lock();self.filelocks={};self.index={};self.pool=ThreadPoolExecutor(int(os.environ.get("AUTOMAGE_IO_WORKERS",4)));self.boundary_pool=ThreadPoolExecutor(4)
    def stage(self,source):
        key=str(Path(source))
        with self.lock:lock=self.filelocks.setdefault(key,threading.Lock())
        with lock:return self._stage(source)
    def _stage(self,source):
        source=Path(source);key=str(source)
        with self.lock:
            if key in self.files:
                r=self.files.pop(key);self.files[key]=r
                return r
        st=source.stat();identity=(st.st_size,st.st_mtime_ns)
        tick=time.perf_counter();dst=self.root/(hashlib.sha256(key.encode()).hexdigest()[:20]+'.tif');tmp=dst.with_suffix('.copying')
        h=hashlib.sha256()
        with source.open('rb') as f,tmp.open('wb') as g:
            while b:=f.read(8*1024*1024):h.update(b);g.write(b)
        with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h.hexdigest()
        if (source.stat().st_size,source.stat().st_mtime_ns)!=identity:raise RuntimeError('Source changed while staging')
        tmp.replace(dst);r={'path':dst,'source':key,'sha256':h.hexdigest(),'identity':identity,'seconds':time.perf_counter()-tick}
        with self.lock:self.files[key]=r
        return r
    def directory(self,p):
        p=Path(p)
        if p not in self.index:self.index[p]={tuple(map(int,re.match(r'(\d+)_(\d+)',f.name).groups())):f for f in p.glob('*.tif') if re.match(r'(\d+)_(\d+)',f.name)}
        return self.index[p]
    def protect(self,sources):
        with self.lock:self.protected.update(str(p) for p in sources)
    def release(self,sources):
        with self.lock:
            for p in sources:self.protected[str(p)]-=1
        self.trim()
    def trim(self):
        with self.lock:
            for key in list(self.files):
                if sum(r['identity'][0] for r in self.files.values())<=self.limit:break
                if self.protected[key]>0:continue
                self.files.pop(key)['path'].unlink(missing_ok=True)
    def close(self):self.pool.shutdown();self.boundary_pool.shutdown()

class FastScene(Scene):
    def __init__(self,info,cache,valid=None,prepared_inputs=None):
        self.cache=cache;self.contexts={};self.model_reads={};self.io_seconds=0.
        self.prepared_inputs=Path(prepared_inputs) if prepared_inputs else None
        self.prepared_context_reused=False
        self.boundary_prefetch_sources=[]
        from .common import ROOT
        folder=ROOT/'data'/info['id'];folder.mkdir(parents=True,exist_ok=True)
        r=cache.stage(info['source']);local=folder/'image.tif'
        if not local.exists():os.link(r['path'],local)
        super().__init__(info,stage=False,valid=valid)
        save(folder/'staging.json',{k:v for k,v in r.items() if k!='path'})
    def activate_context(self,rect):
        self.context_cache,self.context_digest,self.last_read_manifest=self.contexts[tuple(rect)]
    def load_prepared_context(self,rect,label,activate=True):
        # Only invariant 1 m and initial 30 cm inputs are reusable here.
        # Native views are still selected and read during this run.
        if self.prepared_inputs is None or (label!='context' and rect[2]<=1008):return False
        folder=self.prepared_inputs/self.name
        meta_path=folder/f'{label}_sources.json';image_path=folder/f'{label}.npz'
        if not meta_path.exists() or not image_path.exists():return False
        meta=json.loads(meta_path.read_text())
        if meta['rect']!=list(rect):return False
        recorded=meta.get('rendering')
        if recorded is None:
            scenes=json.loads((self.prepared_inputs.parent/'scenes.json').read_text())
            recorded=next(r['stretch'] for r in scenes if r['id']==self.name)
        if recorded is not None and recorded!=self.stretch:raise ValueError('Prepared input rendering differs')
        def check(record):
            st=Path(record['source']).stat()
            if (st.st_size,st.st_mtime_ns)!=(record['source_size'],record['source_mtime_ns']):
                raise ValueError('Prepared input source changed: '+record['source'])
        list(self.cache.pool.map(check,meta['sources']))
        # Copy and verify before decoding; server inputs remain immutable.
        local=self.folder/f'{label}.npz'
        h=hashlib.sha256()
        with image_path.open('rb') as src,local.open('wb') as dst:
            while block:=src.read(8*1024*1024):h.update(block);dst.write(block)
        with local.open('rb') as src:
            if hashlib.file_digest(src,'sha256').hexdigest()!=h.hexdigest():raise RuntimeError('Prepared input copy differs')
        with np.load(local,allow_pickle=False) as arrays:rgb,valid=arrays['rgb'],arrays['valid']
        if rgb.shape!=(1008,1008,3) or valid.shape!=(1008,1008):raise ValueError('Invalid prepared input dimensions')
        out_meta=self.folder/f'{label}_sources.json';save(out_meta,meta)
        self.contexts[tuple(rect)]=((rect,rgb,valid),source_digest(meta),str(out_meta))
        if activate:self.activate_context(rect)
        if label=='context':self.prepared_context_reused=True
        save(self.folder/f'{label}_reuse.json',{'source':str(image_path),'sha256':h.hexdigest(),'source_identities_checked':len(meta['sources']),'predictions_reused':False})
        return True
    def prepare_context(self,rect,label='context',activate=True):
        key=tuple(rect)
        if key in self.contexts:
            if activate:self.activate_context(rect)
            return
        if self.load_prepared_context(rect,label,activate=activate):return
        tick=time.perf_counter();x,y,w,h=rect;out=np.zeros((3,1008,1008),'float32');valid=np.zeros((1008,1008),bool)
        src=Path(self.info['source']);rr,cc=map(int,re.match(r'(\d+)_(\d+)',src.name).groups());available=self.cache.directory(src.parent)
        def part(dr,dc,p):
            part_started=time.perf_counter()
            # Once a prepared context is available, read only required strips for
            # native boundary views instead of staging all neighboring images.
            stream_boundary=self.prepared_context_reused and label!='context'
            record=self.cache.stage(p) if (abs(dr)<=1 and abs(dc)<=1 and not stream_boundary) or p in self.boundary_prefetch_sources else self.cache.files.get(str(p))
            staged_at=time.perf_counter()
            if record:source_identity=record['identity']
            else:
                source_stat=Path(p).stat();source_identity=(source_stat.st_size,source_stat.st_mtime_ns)
            with rasterio.open(record['path'] if record else '/vsicached?chunk_size=8388608&cache_size=134217728&file='+str(p)) as ds:
                expected=self.tf*rasterio.Affine.translation(dc*self.width,dr*self.height)
                if ds.crs!=self.ds.crs or not ds.transform.almost_equals(expected,precision=.02):raise ValueError('Neighbor grid mismatch')
                l=max(x,dc*self.width);t=max(y,dr*self.height);r=min(x+w,(dc+1)*self.width);b=min(y+h,(dr+1)*self.height)
                a=round((l-x)/w*1008);c=round((r-x)/w*1008);q=round((t-y)/h*1008);z=round((b-y)/h*1008)
                win=Window(l-dc*self.width,t-dr*self.height,r-l,b-t)
                raw=ds.read([1,2,3],window=win,out_shape=(3,z-q,c-a),resampling=rasterio.enums.Resampling.bilinear)
                mask=ds.dataset_mask(window=win,out_shape=(z-q,c-a))>0
                return (a,c,q,z,raw,mask,{'stage_seconds':staged_at-part_started,'read_seconds':time.perf_counter()-staged_at,'source':str(p),'sha256':record['sha256'] if record else None,'source_size':source_identity[0],'source_mtime_ns':source_identity[1],'sample_sha256':hashlib.sha256(raw.tobytes()+mask.tobytes()).hexdigest(),'offset_pixels':[dc*self.width,dr*self.height],'central':dr==dc==0})
        jobs=[];positions=[]
        for dr in range(math.floor(y/self.height),math.ceil((y+h)/self.height)):
            for dc in range(math.floor(x/self.width),math.ceil((x+w)/self.width)):
                p=available.get((rr+dr,cc+dc))
                if p is not None:positions.append((dr,dc,p))
        # Stage near neighbors first; native boundary views must never wait behind distant context.
        for dr,dc,p in sorted(positions,key=lambda v:(0 if v[0] in [0,1] and v[1] in [0,1] else 1,max(abs(v[0]),abs(v[1])),abs(v[0])+abs(v[1]),v[0],v[1])):
            if label=='context':jobs.append(self.cache.pool.submit(part,dr,dc,p))
            else:
                jobs.append(self.cache.boundary_pool.submit(part,dr,dc,p))
        sources=[]
        for f in jobs:
            a,c,q,z,raw,mask,rec=f.result();out[:,q:z,a:c]=raw;valid[q:z,a:c]=mask;sources.append(rec)
        sources.sort(key=lambda v:(v['offset_pixels'][1],v['offset_pixels'][0]))
        for k,(lo,hi) in enumerate(self.stretch):out[k]=(out[k]-lo)/max(hi-lo,1e-6)*255
        rgb=np.clip(out.transpose(1,2,0),0,255).astype('uint8');rgb[~valid]=0
        meta={'rect':rect,'sources':sources,'seconds':time.perf_counter()-tick,'valid_fraction':float(valid.mean()),'role':'context' if label=='context' else 'fine boundary support','context_only':label=='context','sources_reused_locally':True,'rendering':self.stretch}
        from .storage import npz_fast
        npz_fast(self.folder/f'{label}.npz',rgb=rgb,valid=valid)
        path=self.folder/f'{label}_sources.json';save(path,meta)
        self.contexts[key]=((rect,rgb,valid),source_digest(meta),str(path))
        if activate:self.activate_context(rect)
        self.io_seconds+=meta['seconds']

    def read(self,rect,size=1008):
        key=tuple(rect)
        if size==1008 and key in self.contexts:
            self.activate_context(rect)
            return self.contexts[key][0][1:]
        if size==1008 and key in self.model_reads:
            rgb,valid,manifest=self.model_reads[key];self.last_read_manifest=manifest;return rgb,valid
        x,y,w,h=rect
        if 0<=x and 0<=y and x+w<=self.width and y+h<=self.height:
            # Avoid a temporary boundless VRT for ordinary in-bounds windows.
            # The existing dataset's decompressed blocks can then be reused.
            self.last_read_manifest=str(self.folder/'staging.json')
            win=Window(x,y,w,h)
            raw=self.ds.read([1,2,3],window=win,out_shape=(3,size,size),resampling=rasterio.enums.Resampling.bilinear).astype('float32')
            valid=self.ds.dataset_mask(window=win,out_shape=(size,size))>0
            for k,(lo,hi) in enumerate(self.stretch):raw[k]=(raw[k]-lo)/max(hi-lo,1e-6)*255
            rgb=np.clip(raw.transpose(1,2,0),0,255).astype('uint8');rgb[~valid]=0
        else:rgb,valid=super().read(rect,size)
        if size==1008:self.model_reads[key]=(rgb,valid,self.last_read_manifest)
        return rgb,valid
