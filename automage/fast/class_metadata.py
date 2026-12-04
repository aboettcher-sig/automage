"""Dictionary labels and a standard GDAL class table for cover GeoTIFFs."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rasterio


def annotate_class_raster(path, dictionary, values=None, valid=None):
    path, dictionary = Path(path), Path(dictionary)
    dictionary_bytes = dictionary.read_bytes()
    classes = json.loads(dictionary_bytes)['classes']
    names = {0: 'unresolved'}
    names.update({i: c['name'] for i, c in enumerate(classes, 1)
                  if c.get('role', 'cover') == 'cover' and c.get('types')})
    with rasterio.open(path, 'r+') as ds:
        if values is None:
            values = ds.read(1)
        if valid is None:
            valid = ds.dataset_mask() > 0
        counts = np.bincount(values[valid].ravel(), minlength=max(names)+1)
        unexpected = set(np.flatnonzero(counts)) - set(names)
        if unexpected:
            raise ValueError(f'Cover values absent from the active dictionary: {unexpected}')
        colors = ds.colormap(1)
        ds.set_band_description(1, 'Cover class')
        ds.update_tags(TIFFTAG_IMAGEDESCRIPTION='Cover classification',
                       classification_axis='cover',
                       class_names=json.dumps(names, separators=(',', ':')),
                       class_id_origin='One-based dictionary positions; 0 unresolved',
                       dictionary_sha256=hashlib.sha256(dictionary_bytes).hexdigest(),
                       class_table=path.name+'.aux.xml',
                       invalid_pixels='dataset mask')
        ds.update_tags(1, LAYER_TYPE='thematic')

    # PAM is GDAL's standard auxiliary metadata format, also read by QGIS.
    # Sparse value rows omit reserved context-only slots and palette padding.
    auxiliary = Path(str(path)+'.aux.xml')
    root = ET.parse(auxiliary).getroot() if auxiliary.exists() else ET.Element('PAMDataset')
    band = root.find("PAMRasterBand[@band='1']")
    if band is None:
        band = ET.SubElement(root, 'PAMRasterBand', band='1')
    for tag in ['Description', 'CategoryNames', 'GDALRasterAttributeTable']:
        for old in list(band.findall(tag)):
            band.remove(old)
    ET.SubElement(band, 'Description').text = 'Cover class'
    categories = ET.SubElement(band, 'CategoryNames')
    for value in range(max(names)+1):
        ET.SubElement(categories, 'Category').text = names.get(value, '')
    table = ET.SubElement(band, 'GDALRasterAttributeTable', tableType='thematic')
    # GDAL field types: Integer=0, String=2. Usages: MinMax=5, Name=2,
    # PixelCount=1, Red/Green/Blue/Alpha=6/7/8/9.
    fields = [('Value', 0, 5), ('ClassName', 2, 2), ('PixelCount', 0, 1),
              ('Red', 0, 6), ('Green', 0, 7), ('Blue', 0, 8), ('Alpha', 0, 9)]
    for index, (name, kind, usage) in enumerate(fields):
        field = ET.SubElement(table, 'FieldDefn', index=str(index))
        for tag, value in [('Name', name), ('Type', kind), ('Usage', usage)]:
            ET.SubElement(field, tag).text = str(value)
    for index, (value, name) in enumerate(names.items()):
        row = ET.SubElement(table, 'Row', index=str(index))
        for cell in [value, name, int(counts[value]), *colors[value]]:
            ET.SubElement(row, 'F').text = str(cell)
    ET.indent(root)
    temporary = auxiliary.with_suffix('.writing')
    ET.ElementTree(root).write(temporary, encoding='utf-8', xml_declaration=False)
    temporary.replace(auxiliary)
    return auxiliary
