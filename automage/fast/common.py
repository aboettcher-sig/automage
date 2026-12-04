from pathlib import Path
import json,hashlib,time,shutil,os,re,math
import numpy as np
from functools import lru_cache
import rasterio
from rasterio.windows import Window
from PIL import Image

ROOT=Path(os.environ.get('AUTOMAGE_RUN_ROOT', '.')).resolve()
PRESETS=Path(__file__).resolve().parent/'presets'

@lru_cache(maxsize=2)
def dictionary(kind):
    path=ROOT/f'dictionary_{kind}.json'
    return json.loads((path if path.exists() else PRESETS/f'dictionary_{kind}.json').read_text())

POLICY=json.loads(Path(os.environ.get('AUTOMAGE_POLICY', PRESETS/'policy.json')).read_text())
NCLASS=len(dictionary('fine')['classes'])+1
CONTEXT_CLASSES=len(dictionary('context')['classes'])+1
COLORS={'structures': [214, 66, 58], 'roads': [70, 70, 80], 'concrete': [210, 182, 137], 'impervious other': [151, 91, 162], 'artificial turf': [47, 184, 189], 'pools': [45, 154, 224], 'turf': [88, 179, 72], 'canopy': [27, 102, 56], 'ground cover': [185, 192, 100], 'bare earth': [166, 119, 67], 'vehicles': [241, 157, 35], 'trampolines': [210, 82, 158], 'undeveloped lands': [120, 112, 72], 'horse corrals': [105, 105, 105], 'open water': [32, 85, 185], 'agricultural lands': [218, 196, 82]}

def palette():
    colors=[[150,150,150]]
    for c in dictionary('fine')['classes']:
        color=c.get('color') or COLORS.get(c['name'])
        if color is None:
            digest=hashlib.sha256(c['name'].encode()).digest()
            color=[64+v%160 for v in digest[:3]]
        colors.append(color[:3])
    return np.asarray(colors,'uint8')

PALETTE=palette()

def named_ids(names,kind='fine'):
    wanted={name.casefold() for name in names}
    return [i+1 for i,c in enumerate(dictionary(kind)['classes']) if c['name'].casefold() in wanted]

def role_ids(role,kind='fine'):
    return named_ids(POLICY.get('class_roles',{}).get(kind,{}).get(role,[]),kind)

def cover_ids():
    return [i+1 for i,c in enumerate(dictionary('fine')['classes'])
            if c.get('role','cover')=='cover' and c['types']]

def save(path,obj,compact=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.writing');tmp.write_text(json.dumps(obj,indent=None if compact else 2,separators=(',',':') if compact else None,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@lru_cache(maxsize=4)
def recorded_local_root(root):
    runtime=Path(root)/'runtime.json'
    if not runtime.exists():return None
    record=json.loads(runtime.read_text())
    if record.get('local_output_directory'):return Path(record['local_output_directory'])
    argv=record.get('argv',[])
    if '--output' in argv:
        index=argv.index('--output')
        if index+1<len(argv):return Path(argv[index+1]).resolve()
    return None
def resolve(path):
    path=Path(path)
    # Published runs remain usable after their arbitrary local staging directory
    # is removed, or even reused by a later run. Resolve only the declared root.
    local=recorded_local_root(str(ROOT))
    if local is not None and path.is_absolute() and path.is_relative_to(local):
        candidate=ROOT/path.relative_to(local)
        if candidate.exists():return candidate
    if path.exists():return path
    candidate=ROOT/path
    if candidate.exists():return candidate
    raise FileNotFoundError(path)
def source_digest(meta):
    return hashlib.sha256(json.dumps({'rect':meta['rect'],'sources':[{k:v for k,v in r.items() if k not in ['stage_seconds','read_seconds']} for r in meta['sources']]},sort_keys=True).encode()).hexdigest()

def entries(kind):
    d=json.loads((ROOT/f'dictionary_{kind}.json').read_text())
    return [{'band':j+1,**r} for j,r in enumerate({'class_id':i+1,'class_name':c['name'],'concept_id':t['id'],'prompt':p} for i,c in enumerate(d['classes']) if kind=='context' or c.get('role','cover')=='cover' for t in c['types'] for p in t['prompts'])]
def resize(a,shape,linear=False):
    return np.asarray(Image.fromarray(a).resize((shape[1],shape[0]),Image.Resampling.BILINEAR if linear else Image.Resampling.NEAREST)).copy()
def window_grid(width,height,side,overlap=.2):
    def positions(n):
        if n<=side:return [0]
        p=list(range(0,n-side+1,max(1,round(side*(1-overlap)))))
        if p[-1]!=n-side:p.append(n-side)
        return p
    return [[x,y,side,side] for y in positions(height) for x in positions(width)]

class Scene:
    def __init__(self,info,stage=True,valid=None):
        self.info=info;self.name=info['id'];self.folder=ROOT/'data'/self.name
        self.folder.mkdir(parents=True,exist_ok=True)
        local=self.folder/'image.tif';tick=time.perf_counter()
        if stage and not local.exists():
            src=Path(info['source']);tmp=local.with_suffix('.copying');shutil.copyfile(src,tmp)
            digest=sha(tmp)
            if sha(src)!=digest:raise RuntimeError('Input checksum mismatch')
            tmp.replace(local);save(self.folder/'staging.json',{'source':str(src),'sha256':digest,'seconds':time.perf_counter()-tick})
        self.ds=rasterio.open(local if local.exists() else info['source']);self.width=self.ds.width;self.height=self.ds.height
        self.gsd=float(info['gsd_m']);self.tf=self.ds.transform
        self.stretch=info['stretch'];self.sources={self.name:self.ds};self.offsets={self.name:(0,0)}
        self.valid=self.ds.dataset_mask()>0 if valid is None else valid
        self.context_cache=None;self.context_digest=None;self.neighbor_reads=False;self.last_read_manifest=None
    def read(self,rect,size=1008):
        if self.context_cache is not None and list(rect)==list(self.context_cache[0]) and size==1008:
            return self.context_cache[1],self.context_cache[2]
        x,y,w,h=rect
        if self.neighbor_reads and size==1008 and (x<0 or y<0 or x+w>self.width or y+h>self.height):
            key=hashlib.sha256(json.dumps(rect).encode()).hexdigest()[:12]
            self.prepare_context(rect,'boundary_'+key)
            return self.context_cache[1],self.context_cache[2]
        self.last_read_manifest=str(self.folder/'staging.json')
        # Boundless raster reads preserve requested GSD; padding is excluded everywhere.
        raw=self.ds.read([1,2,3],window=Window(x,y,w,h),out_shape=(3,size,size),boundless=True,fill_value=0,resampling=rasterio.enums.Resampling.bilinear).astype('float32')
        valid=self.ds.dataset_mask(window=Window(x,y,w,h),out_shape=(size,size),boundless=True)>0
        for k,(lo,hi) in enumerate(self.stretch):raw[k]=(raw[k]-lo)/max(hi-lo,1e-6)*255
        rgb=np.clip(raw.transpose(1,2,0),0,255).astype('uint8');rgb[~valid]=0
        return rgb,valid
    def project(self,a,rect,shape,linear=False):
        x,y,w,h=rect;l=max(0,x);t=max(0,y);r=min(self.width,x+w);b=min(self.height,y+h)
        if r<=l or b<=t:return None,None
        sx=shape[1]/self.width;sy=shape[0]/self.height
        sl=(slice(round(t*sy),round(b*sy)),slice(round(l*sx),round(r*sx)))
        target=(sl[0].stop-sl[0].start,sl[1].stop-sl[1].start)
        if min(target)<=0:return None,None
        crop=a[round((t-y)/h*a.shape[0]):round((b-y)/h*a.shape[0]),round((l-x)/w*a.shape[1]):round((r-x)/w*a.shape[1])]
        return sl,resize(crop,target,linear)
    def close(self):self.ds.close()
