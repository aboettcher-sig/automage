"""Blockwise CPU tensor reductions, preserving NumPy float16 operation rounding."""
import numpy as np
import torch

def decision_fields(state):
    h,w=state.shape
    result={k:np.empty((h,w),dtype=d) for k,d in {
        'cls':'uint8','top':'float16','margin':'float16','anchor':'float16',
        'assigned':'bool','provenance':'uint8','conflict':'bool',
        'nc':'uint8','certain':'bool'}.items()}
    def score(p,s):
        return p*(float(np.float16(.65))+float(np.float16(.35))*s)
    eps=float(np.float16(1e-6))
    with torch.inference_mode():
        for y in range(0,h,128):
            sl=np.s_[y:min(y+128,h),:]
            p=torch.from_numpy(state.prob[:,:,sl[0],:])
            s=torch.from_numpy(state.support[:,:,sl[0],:])
            native=torch.from_numpy(state.native[sl])
            valid=torch.from_numpy(state.valid[sl])
            better=torch.from_numpy(state.view_quality[1][sl]>state.view_quality[0][sl])
            if state.coherent:
                pp=torch.where(better[None],p[1],p[0]);ss=torch.where(better[None],s[1],s[0])
            else:pp=p.max(0).values;ss=s.max(0).values
            values=score(pp,ss);top,cls=values.max(0)
            two=values.topk(2,dim=0).values
            margin=(top-two[1])/top.clamp_min(eps)
            anchor=ss.gather(0,cls[None])[0]
            medium=p[0].argmax(0);fine=p[1].argmax(0)
            agreement=(medium==fine)&native&(medium>0)
            direct=anchor>=.5
            dense=(top>=state.policy['dense_score'])&(margin>=state.policy['dense_margin'])
            corroborated=agreement&(top>=state.policy['agreement_score'])&(margin>=.03)
            assigned=(direct|dense|corroborated)&valid
            provenance=torch.zeros_like(cls,dtype=torch.uint8)
            provenance[dense]=2;provenance[corroborated]=3;provenance[direct]=1;provenance[~valid]=0
            ns=score(p[1],s[1]);nt,nc=ns.max(0);nsecond=ns.topk(2,dim=0).values[1]
            nm=(nt-nsecond)/nt.clamp_min(eps)
            certain=(nt>=.25)&(nm>=.15)&native&better
            vals=dict(cls=cls,top=top,margin=margin,anchor=anchor,assigned=assigned,
                      provenance=provenance,conflict=native&(medium>0)&(fine>0)&(medium!=fine),nc=nc,certain=certain)
            for k,v in vals.items():result[k][sl]=v.numpy()
    return result
