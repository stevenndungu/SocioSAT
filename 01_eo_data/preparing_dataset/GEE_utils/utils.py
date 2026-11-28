from textwrap import fill
import io
import os
import re
import zipfile

import ee

# =============================================================================

MS_BANDS = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']
# Bands stored per Landsat scene: reflectance as uint16 digital numbers, VALID (1 = usable
# in all six bands, 0 = not), and the original QA bands (65535 outside the scene footprint).
LANDSAT_EXPORT_BANDS = MS_BANDS + ['VALID', 'QA_PIXEL', 'QA_RADSAT']

# Prefixes the original toBands() call gave scene IDs after merging L5, L7 and L8
# (e.g. '1_1_LT05_...'). Kept so new files are named like existing ones; Landsat 9 gets '3_'.
SCENE_PREFIX = {'LT05': '1_1_', 'LE07': '1_2_', 'LC08': '2_', 'LC09': '3_'}

# QA_PIXEL bits 0 fill, 1 dilated cloud, 2 cirrus (always 0 for Landsat 5/7), 3 cloud, 4 shadow, 5 snow
BAD_QA_BITS = 0b111111


def landsat_valid_mask(img):
    """
    1 where a pixel is usable in all six bands, else 0 (masked where QA is missing).
    Expects bands renamed by LandsatExporter (BLUE ... SWIR2, QA_PIXEL, QA_RADSAT).
    QA_RADSAT == 0 is deliberately conservative: a saturation flag in any band
    invalidates the pixel in all bands.
    """
    sr = img.select(MS_BANDS)
    return (img.select('QA_PIXEL').bitwiseAnd(BAD_QA_BITS).eq(0)
            .And(img.select('QA_RADSAT').eq(0))
            .And(sr.mask().reduce(ee.Reducer.min()))
            .And(sr.reduce(ee.Reducer.min()).gt(0))
            .rename('VALID'))


# Generates function for counting fraction of bad pixels in bbox
def get_bad_px_frac_func(bbox):

    def _get_bad_px_frac(img):
        # Bad = not valid (see landsat_valid_mask). unmask(1, sameFootprint=False) extends
        # the image beyond the scene footprint with "bad", so area outside the scene counts.
        bad_px_mask = (landsat_valid_mask(img).Not()
                       .unmask(1, sameFootprint=False)
                       .rename('BAD_PX_FRAC'))

        date = img.date()
        img = img.set('YEAR', date.format('YYYY'))

        # Get percentage of bad pixels in bounding box
        bad_px_frac = bad_px_mask.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=bbox,
            scale=30).get('BAD_PX_FRAC')

        # If no pixels available (i.e. "None"), set bad_px_frac to 1.0
        bad_px_frac = ee.Algorithms.If(
          condition=ee.Algorithms.IsEqual(bad_px_frac, None), # Check if inputVariable is null
          trueCase=ee.Number(1.0), # Set to 1.0 if inputVariable is null
          falseCase=bad_px_frac # Keep the original value if it's not null
        )

        return img.set('BAD_PX_FRAC', bad_px_frac)

    return _get_bad_px_frac

def add_bad_px_frac(col, loc_bbox):
    get_bad_px_frac = get_bad_px_frac_func(loc_bbox)
    col = col.map(get_bad_px_frac)
    return col

def add_date_hour_to_bands(img):
    date = img.date()
    date = date.format('YYYY-MM-dd-')
    hour = ee.String(img.get('SCENE_CENTER_TIME')).slice(0, 2)
    date_hour = ee.String(date).cat(hour)

    # Add date and hour to image bands
    return img.rename(
        img.bandNames().map(lambda bandName: ee.String(date_hour).cat('_').cat(bandName))
    )

def add_bad_px_frac_to_bands(img):
    bad_px_frac = ee.Number(img.get('BAD_PX_FRAC'))
    bad_px_frac = ee.Number(bad_px_frac).multiply(100).int()
    bad_px_frac = ee.String(bad_px_frac.format('%d'))

    # Add bad_px_frac to image bands
    return img.rename(
        img.bandNames().map(lambda bandName: bad_px_frac.cat('_').cat(bandName))
    )


# =============================================================================
# Zip helpers for incremental downloads
# File names inside the zips are those Earth Engine writes: '<id>.<band name>.tif'.
# =============================================================================
LANDSAT_MEMBER = re.compile(
    r'^(?P<id>[^.]+)\.(?P<prefix>(?:\d+_)*)(?P<scene>L[CTE]0\d_\d{6}_\d{8})_'
    r'(?P<date_hour>\d{4}-\d{2}-\d{2}-\d{2})_(?P<band>[A-Z0-9_]+)\.tif$')


def zip_members(zip_path):
    """File names in a zip, or [] if it does not exist."""
    if not os.path.exists(zip_path):
        return []
    with zipfile.ZipFile(zip_path) as zf:
        return zf.namelist()


def landsat_scenes_in_zip(zip_path):
    """{scene ID: set of stored bands}, e.g. {'LC08_173057_20240210': {'BLUE', ..., 'VALID'}}."""
    scenes = {}
    for name in zip_members(zip_path):
        m = LANDSAT_MEMBER.match(name)
        if m:
            scenes.setdefault(m.group('scene'), set()).add(m.group('band'))
    return scenes


def items_in_zip(zip_path, bands):
    """{item: set of stored bands} for members named '<id>.<item>_<band>.tif' (night lights)."""
    items = {}
    for name in zip_members(zip_path):
        stem = name.split('.', 1)[-1][:-4]
        for band in sorted(bands, key=len, reverse=True):     # longest first: names share suffixes
            if stem.endswith('_' + band):
                items.setdefault(stem[:-len(band) - 1], set()).add(band)
                break
    return items


def zip_grid_params(zip_path, name):
    """
    getDownloadURL parameters that reproduce the grid of an existing zip (CRS, transform, size).
    Used when adding new items, so they land on exactly the same pixels as the stored ones.
    """
    from rasterio.io import MemoryFile

    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith('.tif'))
        with MemoryFile(zf.read(member)) as mem, mem.open() as src:
            t, crs, h, w = src.transform, src.crs.to_string(), src.height, src.width
    return {'name': name, 'crs': crs, 'crs_transform': [t.a, t.b, t.c, t.d, t.e, t.f],
            'dimensions': f'{w}x{h}', 'filePerBand': True}


def merge_zip_atomic(zip_path, new_zip_bytes, expected=None, replace=False, comment=None):
    """
    Add the GeoTIFFs of a downloaded zip to zip_path; returns the names added.

    expected: names the download must contain; an incomplete download is refused
        and the existing zip is left untouched.
    replace: start a new zip instead of keeping the existing members.
    Members with the same name are overwritten. The result is written to a
    temporary file and moved into place, so an interrupted run never leaves a
    half written zip.
    """
    with zipfile.ZipFile(io.BytesIO(new_zip_bytes)) as zf:
        new = {n: zf.read(n) for n in zf.namelist() if n.endswith('.tif')}
    if expected is not None:
        missing = set(expected) - set(new)
        if missing:
            raise ValueError(f'Incomplete download, {len(missing)} files missing, e.g. {sorted(missing)[:3]}')
    tmp = zip_path + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as out:
        if not replace and os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path) as old:
                for n in old.namelist():
                    if n not in new:
                        out.writestr(n, old.read(n))
        for n in sorted(new):
            out.writestr(n, new[n])
        if comment is not None:
            out.comment = comment.encode()
    os.replace(tmp, zip_path)
    return sorted(new)


def zip_comment(zip_path):
    """The zip comment ('' if none or no zip), used to record the buildings year."""
    if not os.path.exists(zip_path):
        return ''
    with zipfile.ZipFile(zip_path) as zf:
        return zf.comment.decode(errors='ignore')
