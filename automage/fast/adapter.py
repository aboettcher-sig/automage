"""Combined SAM3 semantic and instance output with shared image/text work."""
import time
import numpy as np
import torch
from PIL import Image
from automage.model import Sam3
from types import MethodType

def shared_pixels(head, backbone_features, encoder_hidden_states):
    feats=list(backbone_features); h,w=feats[-1].shape[-2:]
    x=encoder_hidden_states[:,:h*w,:]
    feats[-1]=x.transpose(1,2).reshape(x.shape[0],x.shape[-1],h,w)
    return head.pixel_decoder(feats)

class CombinedSam(Sam3):
    def __init__(self, cfg, shared=True, gpu_codec=False, reuse_image_attention=False, pack_masks_on_device=False, lean_postprocess=False):
        super().__init__(cfg); self.detection_threshold=cfg.threshold; self.shared=shared; self.text_cache={};self.bulk=True;self.static_coords=True;self.coordinate_cache={};self.spatial_cache={}
        self.gpu_codec=gpu_codec;self.lean_postprocess=lean_postprocess
        self.pack_masks_on_device=pack_masks_on_device
        self.bit_counts=np.asarray([i.bit_count() for i in range(256)],dtype='uint8')
        self.reuse_image_attention=reuse_image_attention;self.single_image_attention=False;self.image_attention_cache={}
        if shared:self.model.mask_decoder._embed_pixels=MethodType(shared_pixels,self.model.mask_decoder)
        owner=self;encoder=self.model.detr_encoder;decoder=self.model.detr_decoder
        original_multilevel=encoder._prepare_multilevel_features;original_coords=decoder._get_coords
        def multilevel(this,features,positions):
            if not owner.static_coords:return original_multilevel(features,positions)
            shapes=tuple(tuple(t.shape[-2:]) for t in features)
            if shapes not in owner.spatial_cache:owner.spatial_cache[shapes]=torch.tensor(shapes,dtype=torch.long,device=features[0].device)
            return torch.cat([t.flatten(2).transpose(1,2) for t in features],dim=1),torch.cat([t.flatten(2).transpose(1,2) for t in positions],dim=1),owner.spatial_cache[shapes]
        def coords(this,height,width,dtype,device):
            if not owner.static_coords:return original_coords(height,width,dtype=dtype,device=device)
            key=(owner.current_spatial_shape,dtype,device)
            if key not in owner.coordinate_cache:owner.coordinate_cache[key]=original_coords(height,width,dtype=dtype,device=device)
            return owner.coordinate_cache[key]
        encoder._prepare_multilevel_features=MethodType(multilevel,encoder);decoder._get_coords=MethodType(coords,decoder)
        attention=encoder.layers[0].self_attn;original_attention=attention.forward
        def image_attention(this,query,key,value,**kwargs):
            if not owner.reuse_image_attention:return original_attention(query,key,value,**kwargs)
            cache_key=(tuple(query.shape[1:] if owner.single_image_attention else query.shape),query.dtype)
            if cache_key not in owner.image_attention_cache:
                owner.image_attention_cache[cache_key]=original_attention(query[:1],key[:1],value[:1],**kwargs) if owner.single_image_attention else original_attention(query,key,value,**kwargs)
            cached=owner.image_attention_cache[cache_key]
            return (cached[0].expand(query.shape[0],*cached[0].shape[1:]),cached[1]) if owner.single_image_attention else cached
        attention.forward=MethodType(image_attention,attention)

    def encode(self,rgb):
        tick=time.perf_counter()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            image=self.processor(images=Image.fromarray(rgb),return_tensors='pt').to('cuda')
            vision=self.model.get_vision_features(pixel_values=image['pixel_values'].float())
        torch.cuda.synchronize()
        return vision,time.perf_counter()-tick

    def predict(self,vision,valid,entries,boxes=None,box_labels=None):
        self.image_attention_cache.clear()
        self.current_spatial_shape=tuple(vision.fpn_hidden_states[-2].shape[-2:])
        tick=time.perf_counter();probs=[];bases=[];residuals=[];records=[];masks=[];presence=[];guidance=[]
        if self.pack_masks_on_device:
            device_valid=torch.as_tensor(valid,dtype=torch.bool,device='cuda')
            bit_weights=torch.tensor([128,64,32,16,8,4,2,1],dtype=torch.uint8,device='cuda')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            for start in range(0,len(entries),self.batch):
                selected=entries[start:start+self.batch];n=len(selected)
                expanded=type(vision)(fpn_hidden_states=tuple((t.expand(n,*t.shape[1:]) if self.shared else t.expand(n,*t.shape[1:]).contiguous()) for t in vision.fpn_hidden_states),fpn_position_encoding=tuple((t.expand(n,*t.shape[1:]) if self.shared else t.expand(n,*t.shape[1:]).contiguous()) for t in vision.fpn_position_encoding))
                kwargs={}
                if boxes:kwargs.update(input_boxes=[boxes]*n,input_boxes_labels=[box_labels]*n,original_sizes=[[1008,1008]]*n)
                inputs=self.processor(text=[e['prompt'] for e in selected],return_tensors='pt',**kwargs).to('cuda')
                if self.shared and not boxes:
                    textkey=tuple(e['prompt'] for e in selected)
                    if textkey not in self.text_cache:
                        self.text_cache[textkey]=self.model.get_text_features(input_ids=inputs['input_ids'],attention_mask=inputs['attention_mask'],return_dict=True)
                    output=self.model(vision_embeds=expanded,text_embeds=self.text_cache[textkey],attention_mask=inputs['attention_mask'])
                else:
                    output=self.model(vision_embeds=expanded,**{k:v for k,v in inputs.items() if k in ['input_ids','attention_mask','input_boxes','input_boxes_labels']})
                presence.extend(output.presence_logits.sigmoid().float().cpu().reshape(-1).tolist())
                base=output.semantic_seg.sigmoid()[:,0].to(torch.float16)
                bases.extend(base.cpu().numpy())
                if self.lean_postprocess:
                    # Retain exactly the outputs consumed by the pipeline. Avoid
                    # constructing unused boxes, long masks and binary semantic maps.
                    dense=torch.nn.functional.interpolate(output.semantic_seg.sigmoid(),size=(1008,1008),mode='bilinear',align_corners=False)[:,0].to(torch.float16)
                    scores=output.pred_logits.sigmoid()*output.presence_logits.sigmoid()
                    selected_indices=torch.nonzero(scores>self.detection_threshold,as_tuple=False)
                    groups=selected_indices[:,0].cpu().numpy()
                    chosen=scores[selected_indices[:,0],selected_indices[:,1]]
                    raw_masks=output.pred_masks[selected_indices[:,0],selected_indices[:,1]].sigmoid()
                    inst=[];offset=0
                    for j in range(n):
                        count=int(np.count_nonzero(groups==j));a=raw_masks[offset:offset+count]
                        if count:a=torch.nn.functional.interpolate(a[None],size=(1008,1008),mode='bilinear',align_corners=False)[0]
                        inst.append({'masks':a>.5,'scores':chosen[offset:offset+count]});offset+=count
                    sem=None
                else:
                    sem=self.processor.image_processor.post_process_semantic_segmentation(output,target_sizes=[(1008,1008)]*n,threshold=0.,return_segmentation_scores=True)
                    inst=self.processor.post_process_instance_segmentation(output,threshold=self.detection_threshold,mask_threshold=.5,target_sizes=[(1008,1008)]*n)
                if boxes:guidance.append({'input_boxes':inputs['input_boxes'].float().cpu().tolist(),'labels':inputs['input_boxes_labels'].cpu().tolist(),'bands':[e['band'] for e in selected]})
                if self.bulk:
                    if not self.lean_postprocess:dense=torch.stack([s.segmentation_scores[0] for s in sem]).to(torch.float16)
                    if self.gpu_codec:
                        from .probability_codec import predict_torch
                        predicted=predict_torch(base,(1008,1008))
                        residual=(dense.view(torch.int16).to(torch.int32)-predicted.view(torch.int16).to(torch.int32)).to(torch.uint16).cpu().numpy()
                        del predicted
                    semantic=dense.cpu().numpy()
                    if self.gpu_codec:
                        residual[:,~valid]+=np.subtract(np.float16(np.nan).view('uint16'),semantic[:,~valid].view('uint16'),dtype='uint16')
                        residuals.extend(residual)
                    semantic[:,~valid]=np.nan;probs.extend(semantic)
                    if self.pack_masks_on_device:
                        lengths=[len(r['masks']) for r in inst]
                        if sum(lengths):
                            all_masks=torch.cat([r['masks'].bool() for r in inst if len(r['masks'])],dim=0)
                            all_masks.logical_and_(device_valid[None])
                            all_packed=(all_masks.reshape(-1,1008,126,8).to(torch.uint8)*bit_weights).sum(-1,dtype=torch.uint8).cpu().numpy()
                            all_scores=torch.cat([r['scores'].float() for r in inst if len(r['masks'])]).cpu().numpy()
                            del all_masks
                        offset=0
                    for e,r in zip(selected,inst):
                        if len(r['masks'])==0:continue
                        if self.pack_masks_on_device:
                            nmask=len(r['masks']);packed=all_packed[offset:offset+nmask];ss=all_scores[offset:offset+nmask];offset+=nmask
                            rows=packed.any(axis=2);cols=np.unpackbits(np.bitwise_or.reduce(packed,axis=1),axis=1,count=1008)
                            nonempty=rows.any(axis=1);counts=self.bit_counts[packed].sum(axis=(1,2),dtype='uint32')
                        else:
                            mm=r['masks'].bool().cpu().numpy();ss=r['scores'].float().cpu().numpy()
                            mm &= valid[None]
                            rows=mm.any(axis=2);cols=mm.any(axis=1);nonempty=rows.any(axis=1)
                            packed=np.packbits(mm,axis=2);counts=mm.sum(axis=(1,2))
                        for i in np.flatnonzero(nonempty):
                            yy=np.flatnonzero(rows[i]);xx=np.flatnonzero(cols[i])
                            records.append({**e,'score':float(ss[i]),'bbox':[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],'pixels':int(counts[i]),'truncated':bool(xx.min()<3 or yy.min()<3 or xx.max()>1004 or yy.max()>1004)})
                            masks.append(packed[i])
                    if self.pack_masks_on_device and sum(lengths):del all_packed,all_scores
                else:
                    for e,s,r in zip(selected,sem,inst):
                        p=s.segmentation_scores[0].to(torch.float16).cpu().numpy();p[~valid]=np.nan;probs.append(p)
                        for mask,score in zip(r['masks'],r['scores']):
                            m=mask.bool().cpu().numpy()&valid
                            if not m.any():continue
                            yy=np.flatnonzero(m.any(axis=1));xx=np.flatnonzero(m.any(axis=0))
                            records.append({**e,'score':float(score),'bbox':[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],'pixels':int(m.sum()),'truncated':bool(xx.min()<3 or yy.min()<3 or xx.max()>1004 or yy.max()>1004)})
                            masks.append(np.packbits(m,axis=1))
                del expanded,inputs,output,sem,inst
        torch.cuda.synchronize()
        result={'probabilities':np.stack(probs),'semantic_base':np.stack(bases),'masks':np.stack(masks) if masks else np.empty((0,1008,126),'uint8'),'records':records,'presence':presence,'guidance':guidance,'seconds':time.perf_counter()-tick}
        if self.gpu_codec:result['probability_residual']=np.stack(residuals)
        return result

    def close(self):
        self.image_attention_cache.clear();self.text_cache.clear();self.coordinate_cache.clear();self.spatial_cache.clear()
        super().close()
