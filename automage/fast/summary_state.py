"""Exact coherent-view fusion without full-scene per-class state arrays.

The existing policy selects one complete evidence vector per scale and pixel.
Consequently each view's winning class, first/second score, raw probability
winner and winning instance support can be reduced before views are combined.
The original rounding and first-class tie rules are retained.
"""
import numpy as np
import threading
QUALITY={}
QUALITY_LOCK=threading.RLock()
import torch
from .common import NCLASS,resize
from .engine import fields,State

SUMMARIES={}

def source_quality(policy,path,result,p,s):
    with QUALITY_LOCK:
        if str(path) in QUALITY:return QUALITY[str(path)]
        q=np.minimum(np.arange(1008),1007-np.arange(1008))/120
        feather=np.maximum(.35,np.minimum(np.minimum(q[:,None],q[None,:]),1)).astype('float32')
        scores=p*(.65+.35*s);top=scores[0].copy();second=np.full_like(top,-np.inf);winner=np.zeros(top.shape,'uint8')
        for k,v in enumerate(scores[1:],1):
            np.copyto(winner,k,where=v>top)
            np.maximum(second,np.minimum(top,v),out=second);np.maximum(top,v,out=top)
        margin=(top-second)/np.maximum(top,1e-6);quality=top*(.45+.55*margin)*feather
        if policy.get('object_completeness'):
            complete=np.zeros((1008,1008),'float32')
            for record,packed in zip(result['records'],result['masks']):
                l,t,r,b=record['bbox'];edges=int(l<=2)+int(t<=2)+int(r>=1006)+int(b>=1006)
                m=np.unpackbits(packed[t:b],axis=1,count=1008)[:,l:r].astype(bool)
                hit=m&(winner[t:b,l:r]==record['class_id']);crop=complete[t:b,l:r]
                np.maximum(crop,[1.,.9,.75,.55,.5][edges],out=crop,where=hit)
            quality*=np.where(complete>0,complete,.75)
        QUALITY[str(path)]=(feather,quality)
        return feather,quality

def summarize(scene,policy,path,result,meta,size):
    key=(str(path),size)
    if key in SUMMARIES:return SUMMARIES[key]
    shape=(size,size);rect=meta['rect'];p,s=fields(result)
    dtype='float16' if size>1600 else 'float32';tdtype=torch.float16 if size>1600 else torch.float32;scalar=np.float16 if size>1600 else np.float32
    feather,quality=source_quality(policy,path,result,p,s)
    sl,quality=scene.project(quality,rect,shape,True)
    if sl is None:raise ValueError('View outside scene')
    small_shape=quality.shape
    if size<=1600:
        top=np.zeros(small_shape,'float32');second=np.zeros_like(top);raw_top=np.zeros_like(top)
        cls=np.zeros(small_shape,'uint8');raw_cls=np.zeros_like(cls);anchor=np.zeros_like(top)
        for k in range(1,NCLASS):
            _,ap=scene.project(p[k] if policy.get('raw_class_evidence') else p[k]*feather,rect,shape,True)
            _,bp=scene.project(s[k],rect,shape)
            v=ap*(np.float32(.65)+np.float32(.35)*bp)
            better=v>top;np.copyto(cls,k,where=better);np.copyto(anchor,bp,where=better)
            np.maximum(second,np.minimum(top,v),out=second);np.maximum(top,v,out=top)
            np.copyto(raw_cls,k,where=ap>raw_top);np.maximum(raw_top,ap,out=raw_top)
        margin=(top-second)/np.maximum(top,np.float32(1e-6))
    else:
        top=torch.zeros(small_shape,dtype=tdtype);second=torch.zeros_like(top)
        raw_top=torch.zeros_like(top);cls=torch.zeros(small_shape,dtype=torch.uint8);raw_cls=torch.zeros_like(cls);anchor=torch.zeros_like(top)
        with torch.inference_mode():
            for k in range(1,NCLASS):
                _,a=scene.project(p[k] if policy.get('raw_class_evidence') else p[k]*feather,rect,shape,True)
                _,b=scene.project(s[k],rect,shape)
                ap=torch.from_numpy(a.astype(dtype));bp=torch.from_numpy(b.astype(dtype))
                v=ap*(float(scalar(.65))+float(scalar(.35))*bp)
                better=v>top;cls=torch.where(better,k,cls);anchor=torch.where(better,bp,anchor)
                second=torch.maximum(second,torch.minimum(top,v));top=torch.maximum(top,v)
                better_raw=ap>raw_top;raw_cls=torch.where(better_raw,k,raw_cls);raw_top=torch.maximum(raw_top,ap)
            margin=(top-second)/top.clamp_min(float(scalar(1e-6)))
        top,margin,cls,raw_cls,anchor=[v.numpy() for v in [top,margin,cls,raw_cls,anchor]]
    parents=[]
    if policy.get('object_consensus') and meta['gsd_m']>=scene.gsd*1.1:
        for record,packed in zip(result['records'],result['masks']):
            m=np.unpackbits(packed,axis=1,count=1008).astype('uint8');psl,a=scene.project(m,rect,shape)
            if psl is not None and a.sum()>=size*size*.025:
                parents.append({'class_id':record['class_id'],'mask':a>0,'slice':psl,'view':str(path),'score':record['score']})
    row={'slice':sl,'quality':quality,'top':top,'margin':margin,'cls':cls,'raw_cls':raw_cls,'anchor':anchor,'parents':parents,'rect':rect,'result':result}
    SUMMARIES[key]=row;return row

class SummaryState(State):
    def __init__(self,scene,policy,size=None):
        assert policy.get('fusion')=='coherent_view'
        self.scene=scene;self.policy=policy;self.size=size or scene.width;self.shape=(self.size,self.size);self.valid=resize(scene.valid.astype('uint8'),self.shape)>0
        self.dtype='float16' if self.size>1600 else 'float32'
        self.maps={name:np.zeros((2,*self.shape),dtype) for name,dtype in [('quality',self.dtype),('top',self.dtype),('margin',self.dtype),('anchor',self.dtype),('cls','uint8'),('raw_cls','uint8'),('index','uint16')]}
        self.context=[];self.observations=[];self.context_risk=np.zeros(self.shape,'float32');self.context_objects=[];self.object_overviews=0;self.reassessed=np.zeros(self.shape,bool);self.attempts=np.zeros(self.shape,'uint8');self.requested=set();self.audit=np.zeros(self.shape,bool);self.coherent=True
        self.view_quality=self.maps['quality']
        self.native=np.zeros(self.shape,bool);self.views=[];self.parent_masks=[];self.consensus_events=[];self.rows={};self.cached=None
    def add(self,path,result,meta):
        if meta['kind']=='context':return State.add(self,path,result,meta)
        row=summarize(self.scene,self.policy,path,result,meta,self.size);sl=row['slice'];scale=int(meta['gsd_m']<self.scene.gsd*1.1)
        if meta.get('whole_object'):self.object_overviews+=1
        take=row['quality']>self.maps['quality'][scale][sl]
        for k in ['quality','top','margin','anchor','cls','raw_cls']:np.copyto(self.maps[k][scale][sl],row[k],where=take,casting='unsafe')
        self.maps['index'][scale][sl][take]=len(self.views)+1
        if scale:self.native[sl]=True
        if meta.get('reassessment'):
            self.reassessed[sl]=True
            if scale:self.attempts[sl]=np.minimum(self.attempts[sl].astype('uint16')+1,255).astype('uint8')
        self.requested.add(tuple(meta['rect']));self.observations.append((path,meta))
        self.parent_masks.extend(row['parents']);self.views.append(str(path));self.rows[len(self.views)]=row;self.cached=None
    def coarse_probability(self,k):
        out=np.zeros(self.shape,self.dtype)
        for index in np.unique(self.maps['index'][0]):
            if index==0:continue
            row=self.rows[int(index)];p,_=fields(row['result']);sl,a=self.scene.project(p[k],row['rect'],self.shape,True)
            take=self.maps['index'][0][sl]==index;np.copyto(out[sl],a,where=take,casting='unsafe')
        return out
    def decision(self):
        if self.cached is not None:return self.cached
        native_wins=self.maps['quality'][1]>self.maps['quality'][0]
        vals={k:np.where(native_wins,self.maps[k][1],self.maps[k][0]) for k in ['cls','top','margin','anchor']}
        cls=vals['cls'];top=vals['top'];margin=vals['margin'];anchor=vals['anchor']
        medium=self.maps['raw_cls'][0];native=self.maps['raw_cls'][1]
        agreement=(medium==native)&self.native&(medium>0)
        direct=anchor>=.5;dense=(top>=self.policy['dense_score'])&(margin>=self.policy['dense_margin'])
        corroborated=agreement&(top>=self.policy['agreement_score'])&(margin>=.03)
        assigned=(direct|dense|corroborated)&self.valid;classes=cls.copy();classes[~assigned]=0
        provenance=np.zeros(self.shape,'uint8');provenance[dense]=2;provenance[corroborated]=3;provenance[direct]=1;provenance[~self.valid]=0
        self.consensus_events=[];propagated=np.zeros(self.shape,bool)
        if self.policy.get('object_consensus') and self.native.any():
            nc=self.maps['cls'][1];certain=(self.maps['top'][1]>=.25)&(self.maps['margin'][1]>=.15)&self.native&native_wins
            prob_cache={}
            for parent in sorted(self.parent_masks,key=lambda p:-int(p['mask'].sum())):
                sl=parent['slice'];mask=parent['mask'];old=parent['class_id'];observed=mask&certain[sl];count=int(observed.sum());area=int(mask.sum())
                if count<area*.20:continue
                hist=np.bincount(nc[sl][observed],minlength=NCLASS);winner=int(hist.argmax());share=float(hist[winner]/count)
                if winner==old or share<.8:continue
                vi=self.maps['index'][1][sl];views=np.unique(vi[observed&(nc[sl]==winner)]);views=views[views>0]
                if len(views)<2:continue
                centers=[]
                for v in views:
                    yy,xx=np.nonzero(observed&(nc[sl]==winner)&(vi==v))
                    if len(xx)>=max(10,count*.05):centers.append((float(xx.mean()),float(yy.mean())))
                if len(centers)<2:continue
                spread=max(np.hypot(a[0]-b[0],a[1]-b[1]) for a in centers for b in centers)
                yy,xx=np.nonzero(mask);span=max(xx.max()-xx.min(),yy.max()-yy.min())
                if spread<span*.25:continue
                if winner not in prob_cache:prob_cache[winner]=self.coarse_probability(winner)
                pp=prob_cache[winner]
                hit=mask&((classes[sl]==old)|((classes[sl]==0)&(cls[sl]==old)))
                hit&=(pp[sl]>=.1)&~propagated[sl];hit&=~(certain[sl]&(nc[sl]!=winner))
                if not hit.any():continue
                classes[sl][hit]=winner;cls[sl][hit]=winner;top[sl][hit]=np.minimum(pp[sl][hit],share)
                provenance[sl][hit]=4;assigned[sl][hit]=True;propagated[sl][hit]=True
                self.consensus_events.append({'from_class':old,'to_class':winner,'view':parent['view'],'native_certain_fraction':count/area,'native_winner_fraction':share,'separated_support_centers':centers,'changed_pixels':int(hit.sum()),'grid_size':self.size})
        conflict=self.native&(medium>0)&(native>0)&(medium!=native)
        uncertain=(~assigned|((margin<.15)&((anchor<.8)|True))|conflict)&self.valid
        self.cached={'classes':classes,'candidate':cls,'score':top,'margin':margin,'support':anchor,'provenance':provenance,'unresolved':~assigned&self.valid,'uncertain':uncertain,'conflict':conflict,'score_fields':None}
        return self.cached
