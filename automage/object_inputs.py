"""Prepare saved fast tiles for a parcel's standard object/feature export."""
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import time

import numpy as np
import pyogrio.raw
import rasterio
from rasterio.features import geometry_mask
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window, bounds as window_bounds
from rasterio.warp import transform_bounds
from pyproj import Transformer
import shapely
from shapely.geometry import box, MultiPolygon
from shapely.strtree import STRtree

from .config import load_dictionary, concepts, sha


def entries(path):
    path = Path(path)
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Classification manifest must be a nonempty list')
    result = []
    for i, row in enumerate(rows):
        product = Path(row['product'])
        if not product.is_absolute(): product = path.parent/product
        result.append({**row, 'id':str(row.get('id',i)), 'product':str(product.resolve())})
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('Duplicate source tile IDs in classification manifest')
    return result


def polygonal(geometry):
    if geometry.geom_type in ('Polygon','MultiPolygon'): return geometry
    parts=[];pending=[geometry]
    while pending:
        item=pending.pop()
        if item.geom_type=='Polygon': parts.append(item)
        elif hasattr(item,'geoms'): pending.extend(item.geoms)
    return MultiPolygon(parts)


def prepare(manifest, dictionary, src, project, footprint, work, bands):
    """Nearest-neighbour class mosaic; crop saved features without merging them."""
    if not dictionary: raise ValueError('--dictionary is required with --classification-manifest')
    started=time.monotonic()
    sources=entries(manifest)
    definition=load_dictionary(dictionary);types=concepts(definition)
    names={t['class_id']:t['class_name'] for t in types}
    cover=work/'prepared_classes.tif';rows=[];mapping=[];source_records=[]
    missing=0;pixel_counts=np.zeros(max(names)+1,dtype='int64')
    with ExitStack() as stack:
        rasters=[];bounds=[];palette=None
        for index, item in enumerate(sources):
            product=Path(item['product'])
            if not (product/'complete.json').exists():
                raise ValueError('Saved fast tile is incomplete: '+item['id'])
            raster=stack.enter_context(rasterio.open(product/'classes.tif'))
            if raster.count!=1 or not np.issubdtype(np.dtype(raster.dtypes[0]),np.integer):
                raise ValueError('Expected a single-band integer class raster')
            labels=json.loads(raster.tags().get('class_names','{}'))
            if any(names.get(int(k))!=v for k,v in labels.items() if int(k)):
                raise ValueError('Dictionary does not match source tile '+item['id'])
            if palette is None: palette=raster.colormap(1)
            bounds.append(box(*transform_bounds(raster.crs,src.crs,*raster.bounds,densify_pts=21)))
            vrt=stack.enter_context(WarpedVRT(raster,crs=src.crs,transform=src.transform,
                width=src.width,height=src.height,resampling=Resampling.nearest,
                add_alpha=True,warp_mem_limit=32))
            rasters.append(vrt)
            inverse=Transformer.from_crs(src.crs,raster.crs,always_xy=True)
            requested=shapely.transform(footprint,inverse.transform,interleaved=False)
            meta,_,geometries,columns=pyogrio.raw.read(product/'classification.gpkg',
                layer='observed_features',bbox=requested.bounds,
                columns=['object_id','class_id','score','observations'])
            if rasterio.crs.CRS.from_user_input(meta['crs'])!=raster.crs:
                raise ValueError('Saved feature/raster CRS differs: '+item['id'])
            values=dict(zip(meta['fields'],columns))
            geoms=shapely.from_wkb(geometries)
            if not shapely.is_valid(geoms).all():
                raise ValueError('Invalid saved feature geometry: '+item['id'])
            if raster.crs!=src.crs:
                converter=Transformer.from_crs(raster.crs,src.crs,always_xy=True)
                geoms=shapely.transform(geoms,converter.transform,interleaved=False)
            geoms=shapely.intersection(geoms,footprint)
            for k,geometry in enumerate(geoms):
                if geometry.is_empty or geometry.area<=0: continue
                geometry=polygonal(geometry)
                if not geometry.is_valid: raise ValueError('Invalid feature boundary clip')
                original=int(values['object_id'][k]);cid=int(values['class_id'][k])
                if not 0<original<2**32 or cid not in names:
                    raise ValueError('Invalid saved feature ID/class')
                feature_id=(index<<32)+original
                if feature_id>=2**53: raise ValueError('Feature ID exceeds exact float64 storage')
                rows.append(dict(feature_id=feature_id,class_id=cid,class_name=names[cid],
                    types='[]',concept_ids='[]',prompts='[]',score=float(values['score'][k]),
                    observation_count=int(values['observations'][k]),area_m2=project(geometry).area,
                    geometry=geometry))
                mapping.append((feature_id,item['id'],original))
            source_records.append({'id':item['id'],
                'product':item.get('original_product',item['product']),
                'classes_sha256':sha(product/'classes.tif'),
                'geopackage_sha256':sha(product/'classification.gpkg')})
        tree=STRtree(bounds)
        profile=dict(driver='GTiff',height=src.height,width=src.width,count=1,dtype='uint8',
            crs=src.crs,transform=src.transform,tiled=True,blockxsize=512,blockysize=512,
            compress='deflate',predictor=2,BIGTIFF='IF_SAFER',SPARSE_OK=True,nodata=None)
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),rasterio.open(cover,'w',**profile) as dst:
            dst.write_colormap(1,palette)
            dst.set_band_description(1,'Cover class')
            dst.update_tags(class_names=json.dumps({0:'unresolved',**names}),
                classification_axis='cover',dictionary_sha256=sha(dictionary),
                preparation='Nearest-neighbour saved-class mosaic; first valid source in manifest order')
            for _,window in dst.block_windows(1):
                shape=(int(window.height),int(window.width))
                inside=geometry_mask([footprint],out_shape=shape,transform=src.window_transform(window),invert=True)
                data=np.zeros(shape,'uint8');seen=np.zeros(shape,bool)
                if inside.any():
                    roi=box(*window_bounds(window,src.transform))
                    for index in sorted(tree.query(roi)):
                        vrt=rasters[int(index)]
                        valid=vrt.dataset_mask(window=window)>0
                        take=valid&~seen
                        if take.any():
                            values=vrt.read(1,window=window)
                            data[take]=values[take];seen|=take
                    rgb=src.read(bands,window=window,masked=True)
                    valid_rgb=(~np.ma.getmaskarray(rgb)).all(0)&np.isfinite(rgb.data).all(0)
                    wanted=inside&valid_rgb&(src.dataset_mask(window=window)>0)
                    missing+=int((wanted&~seen).sum())
                    valid=seen&wanted
                else: valid=seen
                data[~valid]=0
                pixel_counts+=np.bincount(data[valid],minlength=len(pixel_counts))
                dst.write(data,1,window=window)
                dst.write_mask(valid.astype('uint8')*255,window=window)
    if missing: raise ValueError(f'Saved classifications do not cover {missing} requested imagery pixels')
    with (work/'source_features.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['feature_id','source_scene','source_feature_id']);writer.writerows(mapping)
    info={'sources':source_records,'manifest_sha256':sha(manifest),
        'class_mosaic':'Nearest neighbour; first valid source in manifest order; existing zero classes retained',
        'feature_geometry':'Direct boundary intersection; no dissolve, reconstruction or geometry repair',
        'feature_id_namespace':'(zero-based source position << 32) + source feature ID',
        'class_pixel_counts':pixel_counts.tolist(),'seconds':time.monotonic()-started}
    return 'fast_manifest',definition,types,rows,cover,cover,info
