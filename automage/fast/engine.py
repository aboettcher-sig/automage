"""Inference cache, evidence state and the two automatic spatial schedulers."""
import json,time,gc,hashlib,threading
_FIELDS_LOCK=threading.RLock()
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from .storage import RESULTS,FIELDS,METADATA,PROJECTIONS
from .common import ROOT,NCLASS,CONTEXT_CLASSES,role_ids,PALETTE,save,entries,resize,window_grid,sha,resolve

def load_result(path):
    if str(path) in RESULTS:return RESULTS[str(path)]
    path=resolve(path)
    from .probability_codec import read as read_probabilities
    return {'probabilities':read_probabilities(path/'scores.npz'),
            'masks':np.load(path/'masks.npz')['masks'],
            **json.loads((path/'observations.json').read_text())}

def fields(result,kind='fine'):
    with _FIELDS_LOCK:
        key=result.get('_cache_key')
        if key in FIELDS:return FIELDS[key]
        n=CONTEXT_CLASSES if kind=='context' else NCLASS
        prob=np.zeros((n,1008,1008),'float32');support=np.zeros_like(prob)
        for e,a,p in zip(result['entries'],result['probabilities'],result['presence']):
            value=np.nan_to_num(a.astype('float32'),copy=False);value*=p
            np.maximum(prob[e['class_id']],value,out=prob[e['class_id']])
        for r,m in zip(result['records'],result['masks']):
            l,t,rr,b=r['bbox'];mask=np.unpackbits(m[t:b],axis=1,count=1008)[:,l:rr].astype(bool)
            crop=support[r['class_id'],t:b,l:rr]
            np.maximum(crop,r['score'],out=crop,where=mask)
        if key:FIELDS[key]=(prob,support)
        return prob,support

class Inference:
    def __init__(self,model,scene):
        self.model=model;self.scene=scene;self.folder=ROOT/'raw'/scene.name
        self.folder.mkdir(parents=True,exist_ok=True);self.vision_key=None;self.vision=None
        self.used={};self.actual=[]

class State:
    """Keep one strongest observation per scale/class, rather than overlapping votes."""
    def __init__(self,scene,policy,size=1000):
        self.scene=scene;self.policy=policy;self.size=size;self.shape=(size,size)
        self.valid=resize(scene.valid.astype('uint8'),self.shape)>0
        dtype='float16' if size>1600 else 'float32'
        self.prob=np.zeros((2,NCLASS,size,size),dtype);self.support=np.zeros_like(self.prob)
        self.view_index=np.zeros((2,NCLASS,size,size),'uint16')
        self.native=np.zeros(self.shape,bool);self.attempts=np.zeros(self.shape,'uint8')
        self.views=[];self.observations=[];self.context=[];self.context_risk=np.zeros(self.shape,'float32')
        self.audit=np.zeros(self.shape,bool);self.object_overviews=0
        self.coherent=policy.get('fusion')=='coherent_view'
        self.view_quality=np.zeros((2,size,size),dtype)
        self.reassessed=np.zeros(self.shape,bool);self.requested=set();self.context_objects=[]
        self.parent_masks=[];self.consensus_events=[]
    def add(self,path,result,meta):
        projection_counter=0
        def project(*args):
            nonlocal projection_counter
            key=(str(path),self.size,projection_counter);projection_counter+=1
            if self.size>1600 and key in PROJECTIONS:return PROJECTIONS[key]
            value=self.scene.project(*args)
            if self.size>1600:PROJECTIONS[key]=value
            return value
        kind=meta['kind'];rect=meta['rect'];p,s=fields(result,kind)
        if meta.get('whole_object'):self.object_overviews+=1
        if kind=='context':
            self.context.append(str(path));
            # Spatial context influences scheduling, never assigns physical cover.
            complex_place=role_ids('complex_places','context') or [0]
            a=np.max(p[complex_place],axis=0);sl,a=project(a,rect,self.shape,True)
            if sl is not None:np.maximum(self.context_risk[sl],a,out=self.context_risk[sl])
            for r,m in zip(result['records'],result['masks']):
                mm=np.unpackbits(m,axis=1,count=1008).astype('uint8');sl,mm=project(mm,rect,self.shape)
                if sl is not None and mm.any():
                    yy,xx=np.nonzero(mm);self.context_objects.append((xx+sl[1].start,yy+sl[0].start,r['prompt']))
            self.observations.append((path,meta));return
        scale=1 if meta['gsd_m']<self.scene.gsd*1.1 else 0
        if self.policy.get('object_consensus') and not scale:
            for record,packed in zip(result['records'],result['masks']):
                m=np.unpackbits(packed,axis=1,count=1008).astype('uint8')
                sl,a=project(m,rect,self.shape)
                if sl is None or a.sum()<self.size*self.size*.025:continue
                # Store the actual accepted broad mask, not a nearest-class fill.
                self.parent_masks.append({'class_id':record['class_id'],'mask':a>0,'slice':sl,'view':str(path),'score':record['score']})
        q=np.minimum(np.arange(1008),1007-np.arange(1008))/120
        feather=np.maximum(.35,np.minimum(np.minimum(q[:,None],q[None,:]),1)).astype('float32')
        # Reliability suppresses crop edges, without multiplying a view's vote count.
        quality=None
        if self.coherent:
            # Keep a complete competing class vector from ONE view. Combining
            # unrelated per-class maxima creates comparisons the model never made.
            scores=p*(.65+.35*s);top=scores.max(0)
            second=np.partition(scores,-2,axis=0)[-2]
            margin=(top-second)/np.maximum(top,1e-6)
            quality=top*(.45+.55*margin)*feather
            if self.policy.get('object_completeness'):
                winner=scores.argmax(0);complete=np.zeros((1008,1008),'float32')
                for record,packed in zip(result['records'],result['masks']):
                    m=np.unpackbits(packed,axis=1,count=1008).astype(bool)
                    l,t,r,b=record['bbox'];edges=int(l<=2)+int(t<=2)+int(r>=1006)+int(b>=1006)
                    factor=[1.,.9,.75,.55,.5][edges]
                    hit=m&(winner==record['class_id']);complete[hit]=np.maximum(complete[hit],factor)
                # A crop filled by an incomplete object has less contextual
                # evidence than a view containing the object's boundaries.
                quality*=np.where(complete>0,complete,.75)
            sl,q=project(quality,rect,self.shape,True)
            chosen=q>self.view_quality[scale][sl] if sl is not None else None
            if sl is not None:self.view_quality[scale][sl][chosen]=q[chosen]
        for k in range(1,NCLASS):
            sl,a=project(p[k] if self.coherent and self.policy.get('raw_class_evidence') else p[k]*feather,rect,self.shape,True)
            if sl is None:continue
            old=self.prob[scale,k][sl];take=chosen if self.coherent else a>old;np.copyto(old,a,where=take,casting='unsafe')
            self.view_index[scale,k][sl][take]=len(self.views)+1
            _,b=project(s[k],rect,self.shape)
            if self.coherent:np.copyto(self.support[scale,k][sl],b,where=take,casting='unsafe')
            else:np.maximum(self.support[scale,k][sl],b,out=self.support[scale,k][sl])
        if scale:
            sl,a=project(np.ones((1008,1008),'uint8'),rect,self.shape)
            if sl is not None:self.native[sl]|=a>0
        if meta.get('reassessment'):
            sl,a=project(np.ones((1008,1008),'uint8'),rect,self.shape)
            if sl is not None:
                self.reassessed[sl]|=a>0
                if scale:self.attempts[sl]=np.minimum(self.attempts[sl].astype('uint16')+(a>0),255).astype('uint8')
        self.requested.add(tuple(rect))
        self.views.append(str(path));self.observations.append((path,meta))
    def decision(self):
        key=len(self.views)
        if getattr(self,'_decision_key',None)!=key:
            self._decision_value=self._decision();self._decision_key=key
        return self._decision_value
    def _decision(self):
        if self.size>1600:return self.fast_decision()
        support=self.support.max(0);p=self.prob.max(0)
        # A detection is direct object evidence; dense scores add support in gaps.
        score=p*(.65+.35*support)
        if self.coherent:
            choose_native=self.view_quality[1]>self.view_quality[0]
            p=np.where(choose_native[None],self.prob[1],self.prob[0])
            support=np.where(choose_native[None],self.support[1],self.support[0])
            score=p*(.65+.35*support)
        cls=score.argmax(0).astype('uint8');top=np.take_along_axis(score,cls[None],axis=0)[0]
        second=np.partition(score,-2,axis=0)[-2];margin=(top-second)/np.maximum(top,1e-6)
        anchor=np.take_along_axis(support,cls[None],axis=0)[0]
        medium=self.prob[0].argmax(0);native=self.prob[1].argmax(0)
        agreement=(medium==native)&self.native&(medium>0)
        direct=anchor>=.5
        dense=(top>=self.policy['dense_score'])&(margin>=self.policy['dense_margin'])
        corroborated=agreement&(top>=self.policy['agreement_score'])&(margin>=.03)
        assigned=(direct|dense|corroborated)&self.valid
        provenance=np.zeros(self.shape,'uint8');provenance[dense]=2;provenance[corroborated]=3;provenance[direct]=1;provenance[~self.valid]=0
        classes=cls.copy();classes[~assigned]=0
        self.consensus_events=[]
        propagated=np.zeros(self.shape,bool)
        if self.policy.get('object_consensus') and self.native.any():
            ns=self.prob[1]*(.65+.35*self.support[1]);nc=ns.argmax(0)
            nt=ns.max(0);nsecond=np.partition(ns,-2,axis=0)[-2]
            nm=(nt-nsecond)/np.maximum(nt,1e-6)
            certain=(nt>=.25)&(nm>=.15)&self.native&(self.view_quality[1]>self.view_quality[0])
            for parent in sorted(self.parent_masks,key=lambda p:-int(p['mask'].sum())):
                sl=parent['slice'];mask=parent['mask'];old=parent['class_id'];observed=mask&certain[sl]
                count=int(observed.sum());area=int(mask.sum())
                if count<area*.20:continue
                hist=np.bincount(nc[sl][observed],minlength=NCLASS);winner=int(hist.argmax());share=float(hist[winner]/count)
                if winner==old or share<.8:continue
                vi=self.view_index[1,winner][sl];views=np.unique(vi[observed&(nc[sl]==winner)])
                views=views[views>0]
                if len(views)<2:continue
                # Repeated overlapping views at one spot do not establish object
                # uniformity. Require separated centers of winning support.
                centers=[]
                for v in views:
                    yy,xx=np.nonzero(observed&(nc[sl]==winner)&(vi==v))
                    if len(xx)>=max(10,count*.05):centers.append((float(xx.mean()),float(yy.mean())))
                if len(centers)<2:continue
                spread=max(np.hypot(a[0]-b[0],a[1]-b[1]) for a in centers for b in centers)
                yy,xx=np.nonzero(mask);span=max(xx.max()-xx.min(),yy.max()-yy.min())
                if spread<span*.25:continue
                # Broad evidence must already support the replacement class.
                # Preserve distinct small classes and strong contrary fine evidence.
                hit=mask&((classes[sl]==old)|((classes[sl]==0)&(cls[sl]==old)))
                hit&=(self.prob[0,winner][sl]>=.1)&~propagated[sl]
                hit&=~(certain[sl]&(nc[sl]!=winner))
                if not hit.any():continue
                classes[sl][hit]=winner;cls[sl][hit]=winner
                top[sl][hit]=np.minimum(self.prob[0,winner][sl][hit],share)
                provenance[sl][hit]=4;assigned[sl][hit]=True;propagated[sl][hit]=True
                self.consensus_events.append({'from_class':old,'to_class':winner,'view':parent['view'],'native_certain_fraction':count/area,'native_winner_fraction':share,'separated_support_centers':centers,'changed_pixels':int(hit.sum()),'grid_size':self.size})
        conflict=self.native&(medium>0)&(native>0)&(medium!=native)
        uncertain=(~assigned|((margin<.15)&((anchor<.8)|self.coherent))|conflict)&self.valid
        return {'classes':classes,'candidate':cls,'score':top,'margin':margin,'support':anchor,'provenance':provenance,
                'unresolved':~assigned&self.valid,'uncertain':uncertain,'conflict':conflict,'score_fields':score}
    def fast_decision(self):
        from .fast_decision import decision_fields
        d=decision_fields(self)
        cls=d['cls'];top=d['top'];margin=d['margin'];anchor=d['anchor']
        assigned=d['assigned'];provenance=d['provenance']
        classes=cls.copy();classes[~assigned]=0
        self.consensus_events=[]
        propagated=np.zeros(self.shape,bool)
        if self.policy.get('object_consensus') and self.native.any():
            nc=d['nc'];certain=d['certain']
            for parent in sorted(self.parent_masks,key=lambda p:-int(p['mask'].sum())):
                sl=parent['slice'];mask=parent['mask'];old=parent['class_id'];observed=mask&certain[sl]
                count=int(observed.sum());area=int(mask.sum())
                if count<area*.20:continue
                hist=np.bincount(nc[sl][observed],minlength=NCLASS);winner=int(hist.argmax());share=float(hist[winner]/count)
                if winner==old or share<.8:continue
                vi=self.view_index[1,winner][sl];views=np.unique(vi[observed&(nc[sl]==winner)])
                views=views[views>0]
                if len(views)<2:continue
                # Repeated overlapping views at one spot do not establish object
                # uniformity. Require separated centers of winning support.
                centers=[]
                for v in views:
                    yy,xx=np.nonzero(observed&(nc[sl]==winner)&(vi==v))
                    if len(xx)>=max(10,count*.05):centers.append((float(xx.mean()),float(yy.mean())))
                if len(centers)<2:continue
                spread=max(np.hypot(a[0]-b[0],a[1]-b[1]) for a in centers for b in centers)
                yy,xx=np.nonzero(mask);span=max(xx.max()-xx.min(),yy.max()-yy.min())
                if spread<span*.25:continue
                # Broad evidence must already support the replacement class.
                # Preserve distinct small classes and strong contrary fine evidence.
                hit=mask&((classes[sl]==old)|((classes[sl]==0)&(cls[sl]==old)))
                hit&=(self.prob[0,winner][sl]>=.1)&~propagated[sl]
                hit&=~(certain[sl]&(nc[sl]!=winner))
                if not hit.any():continue
                classes[sl][hit]=winner;cls[sl][hit]=winner
                top[sl][hit]=np.minimum(self.prob[0,winner][sl][hit],share)
                provenance[sl][hit]=4;assigned[sl][hit]=True;propagated[sl][hit]=True
                self.consensus_events.append({'from_class':old,'to_class':winner,'view':parent['view'],'native_certain_fraction':count/area,'native_winner_fraction':share,'separated_support_centers':centers,'changed_pixels':int(hit.sum()),'grid_size':self.size})
        conflict=d['conflict']
        uncertain=(~assigned|((margin<.15)&((anchor<.8)|self.coherent))|conflict)&self.valid
        return {'classes':classes,'candidate':cls,'score':top,'margin':margin,'support':anchor,'provenance':provenance,
                'unresolved':~assigned&self.valid,'uncertain':uncertain,'conflict':conflict,'score_fields':None}
    def risk(self):
        d=self.decision();cls=d['candidate']
        boundaries=np.zeros(self.shape,bool);boundaries[1:]|=cls[1:]!=cls[:-1];boundaries[:,1:]|=cls[:,1:]!=cls[:,:-1]
        boundaries=ndi.maximum_filter(boundaries,size=5)
        small_places=np.isin(cls,role_ids('small_feature_priority'))
        risk=4*d['unresolved']+2*d['conflict']+1.2*d['uncertain']+.6*boundaries+.8*small_places*(.3+self.context_risk)
        if self.policy.get('probe_large_objects'):
            # A confident broad label is a hypothesis to test, not a reason to
            # spend every remaining look only on small gaps.
            labels,n=ndi.label(np.isin(cls,role_ids('broad_object_probe')))
            sizes=np.bincount(labels.ravel());large=sizes[labels]>self.size*self.size*.03
            risk+=2*large*(~self.reassessed)
        risk*=self.valid;return risk.astype('float32'),d
    def select(self,strategy,step):
        risk,d=self.risk();fresh=self.valid&~self.native
        eligible=fresh
        if self.policy.get('revisit_unresolved'):
            eligible=self.valid&(fresh|d['unresolved']|d['uncertain']|d['conflict'])
        residual=risk*eligible/(1+self.attempts if self.policy.get('revisit_unresolved') else 1)
        if step in self.policy.get('boundary_steps',[]):
            # Cross the SOURCE raster boundary, not only the inference grid.
            boundary=[];s=self.size
            for v in range(80,s-80,100):
                for x,y in [(0,v),(s-1,v),(v,0),(v,s-1)]:
                    cx=x/s*self.scene.width;cy=y/s*self.scene.height
                    rect=[round(cx-504),round(cy-504),1008,1008]
                    if self.novel(rect):boundary.append((self.rect_sum(residual,rect),rect))
            if boundary:
                _,rect=max(boundary,key=lambda q:q[0]);return rect,'source-boundary object reassessment with neighboring imagery'
        # Two deterministic audits test omissions inside apparently settled places.
        if step in self.policy['audit_steps']:
            seed=int(hashlib.sha256((self.scene.name+str(step)).encode()).hexdigest()[:8],16)
            rng=np.random.default_rng(seed);yy,xx=np.nonzero(fresh&~d['uncertain'])
            if len(xx):
                for i in rng.permutation(len(xx))[:30]:
                    rect=self.centered(xx[i],yy[i],1008)
                    if self.novel(rect):return rect,'settled-area audit'
        candidates=[]
        if strategy=='region':
            # Entire connected problem groups drive placement, rather than arbitrary pixels.
            for k in range(1,NCLASS):
                mask=(d['candidate']==k)&self.valid
                labels,n=ndi.label(mask);sizes=np.bincount(labels.ravel());ids=np.argsort(sizes[1:])[::-1][:12]+1
                for oid in ids:
                    if sizes[oid]<20:continue
                    yy,xx=np.nonzero(labels==oid)
                    weight=residual[yy,xx]
                    if weight.sum()<1:continue
                    # Center of unresolved support in a coherent cover component.
                    cx=float(np.average(xx,weights=weight));cy=float(np.average(yy,weights=weight))
                    side=1008
                    if self.object_overviews<self.policy['whole_object_views']:
                        side=max(1008,min(max(self.scene.width,self.scene.height),round(max(xx.max()-xx.min(),yy.max()-yy.min())/self.size*self.scene.width*1.15)))
                        if self.policy.get('intermediate_gsd'):
                            side=min(side,max(1008,round(1008*self.policy['intermediate_gsd']/self.scene.gsd)))
                    rect=self.centered(cx,cy,side)
                    candidates.append((self.rect_sum(residual,rect),rect,f'cover object class {k}; {int(sizes[oid])} planning pixels'))
            # Coarse context footprints supply additional whole-place centers.
            for xx,yy,prompt in self.context_objects:
                weight=residual[yy,xx]
                if weight.sum()<1:continue
                rect=self.centered(float(np.average(xx,weights=weight)),float(np.average(yy,weights=weight)),1008)
                candidates.append((self.rect_sum(residual,rect),rect,'context object: '+prompt))
        else:
            for rect in window_grid(self.scene.width,self.scene.height,1008,.35):
                candidates.append((self.rect_sum(residual,rect),rect,'unresolved area, conflict, boundary and small-feature risk'))
        # Both strategies can cross the ordinary tiling seams.
        candidates=[c for c in candidates if self.novel(c[1])]
        if not candidates or max(c[0] for c in candidates)<1:
            if not eligible.any():return None,None
            fallback=[(self.rect_sum(residual,r),r) for r in window_grid(self.scene.width,self.scene.height,1008,.35) if self.novel(r)]
            if not fallback:return None,None
            _,rect=max(fallback,key=lambda q:q[0])
            return rect,'remaining-area reassessment'
        _,rect,reason=max(candidates,key=lambda c:c[0])
        return rect,reason
    def novel(self,rect):
        if tuple(rect) in self.requested:return False
        if not self.policy.get('revisit_unresolved'):return True
        x,y,w,h=rect
        for a,b,c,d in self.requested:
            inter=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
            if inter/max(w*h+c*d-inter,1)>0.85:return False
        return True
    def centered(self,x,y,side):
        cx=x/self.size*self.scene.width;cy=y/self.size*self.scene.height
        # Fixed native-size crop; placement is allowed across standard window lines.
        l=int(np.clip(round(cx-side/2),0,max(0,self.scene.width-side)))
        t=int(np.clip(round(cy-side/2),0,max(0,self.scene.height-side)))
        return [l,t,side,side]
    def rect_sum(self,a,rect):
        x,y,w,h=rect;sx=self.size/self.scene.width;sy=self.size/self.scene.height
        return float(a[max(0,round(y*sy)):min(self.size,round((y+h)*sy)),max(0,round(x*sx)):min(self.size,round((x+w)*sx))].sum())
    def snapshot(self,path,step,request,reason):
        d=self.decision()
        save(path,{'step':step,'request':request,'reason':reason,'prior_views':self.views,'context_views':self.context,
                   'supported_coverage':float((d['classes'][self.valid]>0).mean()),'unresolved_pixels':int(d['unresolved'].sum()),
                   'conflict_pixels':int(d['conflict'].sum()),'native_fraction':float(self.native[self.valid].mean()),'native_revisited_fraction':float((self.attempts[self.valid]>1).mean())})
        if self.consensus_events:save(path.with_name(path.stem+'_object_consensus.json'),self.consensus_events)

def initial(scene,engine,policy):
    scene.neighbor_reads=policy.get('neighbor_fine',False)
    from .summary_state import SummaryState
    state=SummaryState(scene,policy,size=1000)
    # Match standard 1 m pixel scale; image padding is explicitly invalid.
    side=round(1008/scene.gsd);rect=[round((scene.width-side)/2),round((scene.height-side)/2),side,side]
    if policy.get('neighbor_context'):scene.prepare_context(rect)
    path,result,meta=engine.run(rect,'context',reason='1 m whole-scene context')
    pending=[]
    def add(path,result,meta):
        if hasattr(engine,'initial_state_pool'):pending.append(engine.initial_state_pool.submit(state.add,path,result,meta))
        else:state.add(path,result,meta)
    add(path,result,meta);del result
    side=round(1008*.3/scene.gsd)
    for rect in window_grid(scene.width,scene.height,side):
        path,result,meta=engine.run(rect,reason='30 cm initial fine cover');add(path,result,meta);del result
    for job in pending:job.result()
    return state
