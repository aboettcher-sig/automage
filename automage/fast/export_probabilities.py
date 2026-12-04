"""Decode a retained view to a conventional georeferenced probability GeoTIFF."""
import argparse
import json
from pathlib import Path
import numpy as np
import rasterio
from affine import Affine
from .probability_codec import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('view', help='A raw/SCENE/VIEW directory')
    parser.add_argument('output', help='New GeoTIFF path')
    args = parser.parse_args()
    view = Path(args.view).resolve()
    output = Path(args.output)
    if output.exists():
        raise ValueError('Choose a new output file')
    meta = json.loads((view/'complete.json').read_text())
    observations = json.loads((view/'observations.json').read_text())
    root = view.parents[2]
    info = next(row for row in json.loads((root/'scenes.json').read_text()) if row['id'] == meta['scene'])
    probabilities = read(view/'scores.npz')
    x, y, w, h = meta['rect']
    transform = Affine(*info['transform'][:6])*Affine.translation(x, y)*Affine.scale(w/probabilities.shape[2], h/probabilities.shape[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, 'w', driver='GTiff', width=probabilities.shape[2],
                       height=probabilities.shape[1], count=len(probabilities), dtype='float32',
                       crs=info['crs'], transform=transform, nodata=np.nan,
                       compress='deflate', predictor=3, tiled=True, num_threads=4) as dst:
        dst.write(probabilities.astype('float32'))
        dst.update_tags(values='Exact retained float16 probabilities represented as float32', threshold='0')
        for i, entry in enumerate(observations['entries'], 1):
            dst.set_band_description(i, entry['prompt'])
            dst.update_tags(i, class_id=entry['class_id'], concept_id=entry['concept_id'])
    print(output)


if __name__ == '__main__':
    main()
