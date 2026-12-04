"""Allocate native views from the existing coarse-to-fine window policy."""
import json,time,sys,os,copy,traceback,gc
import numpy as np
from scipy import ndimage as ndi
from .common import ROOT,Scene,save,sha
from .engine import Inference,initial,State,load_result,fields

def run_strategy(scene,engine,policy,strategy):
    started=time.perf_counter();out=ROOT/'runs'/scene.name/strategy;out.mkdir(parents=True,exist_ok=True)
    state=initial(scene,engine,policy)
    native=0;step=0;requests=[];seen=set()
    while native<policy['native_budget']:
        rect,reason=state.select(strategy,step)
        if rect is None:break
        if tuple(rect) in seen:
            save(out/f'cancelled_{step:02d}.json',{'rect':rect,'reason':'already observed; scheduler must choose new evidence'})
            break
        seen.add(tuple(rect));state.snapshot(out/f'decision_{step:02d}.json',step,rect,reason)
        path,result,meta=engine.run(rect,reason=strategy+': '+reason)
        meta={**meta,'whole_object':rect[2]>1008,'reassessment':True,'previous_native_fraction':state.rect_sum(state.native,rect)/max(state.rect_sum(state.valid,rect),1)}
        state.add(path,result,meta);requests.append({**meta,'decision':f'decision_{step:02d}.json'})
        native+=rect[2]<=1008;step+=1;del result
        save(ROOT/'progress.json',{'state':'running','stage':strategy,'scene':scene.name,'native_completed':native,'native_budget':policy['native_budget'],'pid':os.getpid()})
        if step>=policy['native_budget']+policy['whole_object_views']:break
    # One competing boxed reassessment targets the largest residual issue.
    if policy['guided_views']:
        risk,d=state.risk();labels,n=ndi.label(d['unresolved']|d['conflict'])
        if n:
            counts=np.bincount(labels.ravel());oid=int(np.argmax(counts[1:])+1);yy,xx=np.nonzero(labels==oid)
            rect=state.centered(float(xx.mean()),float(yy.mean()),1008)
            state.snapshot(out/'guided_decision.json',step,rect,'largest remaining conflict/unresolved component')
            path,normal,nmeta=engine.run(rect,reason=strategy+': unboxed support for guided reassessment')
            state.add(path,normal,nmeta);requests.append(nmeta)
            probs,_=fields(normal)
            cx=(xx.mean()/state.size*scene.width-rect[0])/rect[2]*1008
            cy=(yy.mean()/state.size*scene.height-rect[1])/rect[3]*1008
            box=[max(0,cx-100),max(0,cy-100),min(1008,cx+100),min(1008,cy+100)]
            gp,guided,gmeta=engine.run(rect,boxes=[box],box_labels=[1],reason=strategy+': competing positive-box reassessment')
            # Box evidence cannot promote arbitrary text classes. Retain unboxed
            # semantic evidence and accept guided masks only when it corroborates.
            keep=[];decisions=[];top=probs.max(0)
            for i,(r,m) in enumerate(zip(guided['records'],guided['masks'])):
                m=np.unpackbits(m,axis=1,count=1008).astype(bool);k=r['class_id']
                strength=float(probs[k,m].mean());relative=float((probs[k,m]-top[m]).mean())
                accepted=strength>=.15 and relative>=-.12
                if accepted:keep.append(i)
                decisions.append({'index':i,'accepted':accepted,'unboxed_mean':strength,'unboxed_relative':relative})
            save(gp/'support_checks.json',decisions)
            guided['probabilities']=normal['probabilities'];guided['presence']=normal['presence']
            guided['records']=[guided['records'][i] for i in keep];guided['masks']=guided['masks'][keep]
            # Save filtered evidence as a derived view so export exactly replays it.
            derived=out/'guided_evidence';derived.mkdir(exist_ok=True)
            np.savez_compressed(derived/'scores.npz',probabilities=guided.pop('probabilities'))
            np.savez_compressed(derived/'masks.npz',masks=guided.pop('masks'))
            save(derived/'observations.json',guided);save(derived/'complete.json',{**gmeta,'raw_guided_view':str(gp),'unboxed_view':str(path),'support_filter':True})
            state.add(derived,load_result(derived),gmeta);requests.append(gmeta)
            del normal,guided
    state.snapshot(out/'final_state.json',step,None,'allocation complete; unresolved area retained')
    manifest={'strategy':strategy,'policy':policy,'policy_sha256':sha(ROOT/'policies'/f"{policy['version']}.json"),
              'views':state.views,'context_views':state.context,'requests':requests,'wall_seconds':time.perf_counter()-started,
              'reference_labels_read':False,'native_views':len({tuple(m['rect']) for m in requests if m['gsd_m']<scene.gsd*1.1}),
              'native_prompt_evaluations':sum(m['prompts'] for m in requests if m['gsd_m']<scene.gsd*1.1),
              'native_area_fraction':float(state.native[state.valid].mean())}
    save(out/'manifest.json',manifest);return manifest
