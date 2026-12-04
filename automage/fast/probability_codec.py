"""Lossless encoding of the complete float16 semantic probability grid.

An integer bilinear predictor uses the small SAM3 semantic map. A uint16
residual retains EVERY bit of the expanded grid, including invalid pixels.
This is compression, not a replacement of the dense probabilities by a
coarser map. Decoding requires only NumPy; neither SAM3 nor a GPU is needed.
"""
from math import gcd
import hashlib
import numpy as np

CODEC = 'sam3_probability_residual_v1'


def weights(source, target):
    divisor = gcd(gcd(2*source, abs(source-target)), 2*target)
    denominator = 2*target//divisor
    numerator = np.arange(target, dtype='int64')*(2*source//divisor)+(source-target)//divisor
    lower, fraction = np.divmod(numerator, denominator)
    return (np.clip(lower, 0, source-1), np.clip(lower+1, 0, source-1),
            fraction, denominator)


def predict(base, shape):
    base = np.asarray(base, dtype='float16')
    height, width = map(int, shape)
    x0, x1, fx, dx = weights(base.shape[-1], width)
    y0, y1, fy, dy = weights(base.shape[-2], height)
    dtype = 'uint32' if (1 << 24)*dx*dy <= np.iinfo('uint32').max else 'uint64'
    fx = fx.astype(dtype)
    fy = fy.astype(dtype)[:, None]
    result = np.empty((len(base), height, width), dtype='float16')
    # Work one band at a time to bound memory independently of dictionary size.
    for k, band in enumerate(base):
        fixed = (band.astype('float32')*(1 << 24)).astype(dtype)
        horizontal = fixed[:, x0]*(dx-fx)+fixed[:, x1]*fx
        numerator = horizontal[y0]*(dy-fy)+horizontal[y1]*fy
        result[k] = (numerator.astype('float64')/(dx*dy*(1 << 24))).astype('float16')
    return result


def predict_torch(base, shape):
    """The identical integer predictor, evaluated on the existing GPU tensors."""
    import torch
    height,width=map(int,shape)
    x0,x1,fx,dx=weights(base.shape[-1],width)
    y0,y1,fy,dy=weights(base.shape[-2],height)
    x0,x1,fx,y0,y1,fy=[torch.as_tensor(a,device=base.device,dtype=torch.int64) for a in [x0,x1,fx,y0,y1,fy]]
    fixed=(base.float()*(1<<24)).to(torch.int64)
    horizontal=fixed[:,:,x0]*(dx-fx)+fixed[:,:,x1]*fx
    numerator=horizontal[:,y0,:]*(dy-fy)[None,:,None]+horizontal[:,y1,:]*fy[None,:,None]
    # Avoid device double -> float -> half double rounding at half-way cases.
    # Quantize the exact rational value to a half ULP with integer ties-to-even.
    whole=torch.div(numerator,dx*dy,rounding_mode='floor').to(torch.float32)
    power=((whole.view(torch.int32)>>23)&255)-127
    shift=(power-10).clamp_min(0).to(torch.int64)
    denominator=(dx*dy)<<shift
    mantissa=torch.div(numerator,denominator,rounding_mode='floor')
    remainder=numerator-mantissa*denominator
    twice=2*remainder
    mantissa+=((twice>denominator)|((twice==denominator)&((mantissa&1)!=0))).to(torch.int64)
    return ((mantissa<<shift).to(torch.float32)/(1<<24)).to(torch.float16)


def encode(probabilities, base):
    probabilities = np.ascontiguousarray(probabilities, dtype='float16')
    base = np.ascontiguousarray(base, dtype='float16')
    if not np.isfinite(base).all() or base.min() < 0 or base.max() > 1:
        return {'probabilities': probabilities}
    predicted = predict(base, probabilities.shape[-2:])
    residual = np.subtract(probabilities.view('uint16'), predicted.view('uint16'), dtype='uint16')
    return {'codec': np.asarray(CODEC), 'semantic_base': base,
            'probability_residual': residual,
            'probability_sha256':np.asarray(hashlib.sha256(probabilities.tobytes()).hexdigest())}


def decode(arrays):
    if 'probabilities' in arrays:
        return arrays['probabilities']
    if str(arrays['codec']) != CODEC:
        raise ValueError('Unsupported probability codec')
    residual = arrays['probability_residual']
    predicted = predict(arrays['semantic_base'], residual.shape[-2:])
    decoded=np.add(predicted.view('uint16'), residual, dtype='uint16').view('float16')
    if 'probability_sha256' in arrays and hashlib.sha256(decoded.tobytes()).hexdigest()!=str(arrays['probability_sha256']):
        raise ValueError('Decoded probability bytes do not match the model-output checksum')
    return decoded


def read(path):
    with np.load(path, allow_pickle=False) as arrays:
        return decode(arrays)
