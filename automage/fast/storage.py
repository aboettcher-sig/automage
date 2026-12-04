"""Bounded lossless evidence writing and checksum-verified streaming publication."""
import hashlib,json,shutil,time,threading,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from contextlib import contextmanager

RESULTS={}
FIELDS={}
METADATA={}
PROJECTIONS={}

def npz_fast(path,**arrays):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for key,a in arrays.items():
            with z.open(key+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asanyarray(a),allow_pickle=False)

class TransferGate:
    """Avoid competing read/write streams on the measured SMB connection."""
    def __init__(self):self.condition=threading.Condition();self.active=False;self.writers=0
    @contextmanager
    def phase(self,publishing=False):
        with self.condition:
            if publishing:self.writers+=1
            while self.active or (not publishing and self.writers):self.condition.wait()
            if publishing:self.writers-=1
            self.active=True
        try:yield
        finally:
            with self.condition:self.active=False;self.condition.notify_all()

TRANSFER_GATE=TransferGate()

class Publisher:
    def __init__(self,local,server,workers=2):
        self.local=Path(local);self.server=Path(server) if server else None
        self.pool=ThreadPoolExecutor(workers);self.futures=[];self.records={};self.directories=set();self.submitted=set();self.lock=threading.Lock()
    def submit(self,path):
        if self.server:
            path=Path(path);st=path.stat();signature=(str(path),st.st_size,st.st_mtime_ns)
            with self.lock:
                if signature in self.submitted:return
                self.submitted.add(signature)
                self.futures.append(self.pool.submit(self.copy,path))
    def copy(self,path):
        with TRANSFER_GATE.phase(publishing=True):return self._copy(path)
    def _copy(self,path):
        tick=time.perf_counter();rel=path.relative_to(self.local);dest=self.server/rel
        with self.lock:
            if dest.parent not in self.directories:
                dest.parent.mkdir(parents=True,exist_ok=True);self.directories.add(dest.parent)
        created=time.perf_counter()
        tmp=dest.with_suffix(dest.suffix+'.copying');h=hashlib.sha256()
        with path.open('rb') as src,tmp.open('wb') as dst:
            while b:=src.read(8*1024*1024):h.update(b);dst.write(b)
        written=time.perf_counter()
        with tmp.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=h.hexdigest():raise RuntimeError('Publication checksum mismatch: '+str(rel))
        verified=time.perf_counter();tmp.replace(dest)
        with self.lock:self.records[str(rel)]={'sha256':actual,'bytes':path.stat().st_size,'seconds':time.perf_counter()-tick,'directory_seconds':created-tick,'write_seconds':written-created,'verify_seconds':verified-written,'rename_seconds':time.perf_counter()-verified}
    def finish(self):
        for f in self.futures:f.result()
        self.futures=[]
    def close(self):
        try:self.finish()
        finally:self.pool.shutdown()

class EvidenceWriter:
    def __init__(self,publisher,workers=2):
        self.pool=ThreadPoolExecutor(workers);self.futures=[];self.publisher=publisher;self.slots=threading.Semaphore(3)
    def submit(self,path,result):
        self.slots.acquire()
        def work():
            try:
                from .probability_codec import encode,CODEC
                if 'probability_residual' in result:
                    scores={'codec':np.asarray(CODEC),'semantic_base':result['semantic_base'],
                            'probability_residual':result['probability_residual'],
                            'probability_sha256':np.asarray(hashlib.sha256(result['probabilities'].tobytes()).hexdigest())}
                else:scores=encode(result['probabilities'],result['semantic_base']) if 'semantic_base' in result else {'probabilities':result['probabilities']}
                for name,arrays in [('scores.npz',scores),('masks.npz',{'masks':result['masks']})]:
                    npz_fast(path/name,**arrays);self.publisher.submit(path/name)
            finally:self.slots.release()
        self.futures.append(self.pool.submit(work))
    def finish(self):
        for f in self.futures:f.result()
        self.futures=[]
    def close(self):
        try:self.finish()
        finally:self.pool.shutdown()


def cleanup_scene(root, scene, publication_records):
    """Remove only this run's staged tile after every product was verified."""
    if not scene or scene in ('.','..') or Path(scene).name!=scene:raise ValueError('Invalid scene ID')
    root=Path(root);folders=[root/'raw'/scene,root/'data'/scene,root/'products/window'/scene]
    files=[p for folder in folders if folder.exists() for p in folder.rglob('*') if p.is_file()]
    for path in files:
        rel=str(path.relative_to(root))
        if path==root/'data'/scene/'image.tif':continue
        record=publication_records.get(rel)
        if not record or record['bytes']!=path.stat().st_size:
            raise RuntimeError('Refusing cleanup of unpublished output: '+rel)
    removed=sum(p.stat().st_size for p in files)
    for folder in folders:
        if folder.exists():shutil.rmtree(folder)
    return {'removed_files':len(files),'removed_logical_bytes':removed}
