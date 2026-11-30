"""
Download Landsat, night light and Open Buildings patches from Google Earth Engine
for survey locations, one numbered folder per location:

    <DOWNLOAD_DIR>/<id>/landsat.zip      6 bands per scene, 224 x 224 pixels (~30 m)
    <DOWNLOAD_DIR>/<id>/nightlight.zip   radiance and cf_cvg per month, 7 x 7 cells (~960 m)
    <DOWNLOAD_DIR>/<id>/buildings.zip    3 building features, 224 x 224 on the Landsat grid

Output contract with preparing_dataset/create_dataset_utils/utils.py
---------------------------------------------------------------------
The dataset code reads these zips by file name and position, so the files must be
named, ordered and typed exactly as follows:

landsat.zip   '<id>.<prefix><scene>_<YYYY-MM-dd-HH>_<BAND>.tif', BAND in MS_BANDS.
              parse_landsat_file_name() takes the band after the last '_' and the date
              before it, and get_date_and_collection_frames() takes every len(MS_BANDS)th
              file as one scene. Hence: exactly the six MS_BANDS per scene, the six files
              of a scene stored together, scenes in chronological order, and no band name
              containing '_' (QA_PIXEL would be parsed as band 'PIXEL', date 'QA').
nightlight.zip '<id>.<YYYYMMDD>_<band>.tif'. get_img_series_from_nl_zip() stacks EVERY
              file as a frame, as the original toBands() export did (avg_rad, cf_cvg per
              month). Hence: the same two bands per month, in time order, no extra bands,
              and no sentinel values (unobserved cells are 0 with cf_cvg = 0).
buildings.zip '<id>.<band>.tif' with band in BUILDING_BANDS = building_presence,
              building_height, building_fractional_count. get_img_from_buildings_zip()
              silently fills a band whose name does not match with zeros.


"""

import io
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import requests
from retry import retry

from rasterio.io import MemoryFile
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from rasterio.warp import Resampling, reproject

from preparing_dataset.GEE_utils.landsat_exporter import LandsatExporter
from preparing_dataset.GEE_utils.nl_exporter import NightLightExporter
from preparing_dataset.GEE_utils.building_exporter import BuildingExporter
from preparing_dataset.GEE_utils.utils import (
    add_bad_px_frac, landsat_valid_mask, landsat_scenes_in_zip, items_in_zip, zip_grid_params,
    zip_members, merge_zip_atomic, zip_comment, LANDSAT_MEMBER, SCENE_PREFIX)


# =============================================================================
# Settings
# =============================================================================
IMAGE_WIDTH = 6720          # patch side in metres: 224 pixels x 30 m
PATCH_PX = 224              # Landsat and buildings pixels per side
NL_PX = 7                   # night light cells per side (~960 m each)

MS_BANDS = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']
# Bands written per Landsat scene. The dataset code relies on the order of MS_BANDS, and the names must match the original files.
LANDSAT_BANDS = MS_BANDS

# Bands written per night light item, in this order. 'valid_fraction' (observed share of
# each cell) is available for later; adding it adds one frame per month in the dataset code.
NL_BANDS = {
    'viirs': ['avg_rad', 'cf_cvg'],
    'dmsp': ['avg_vis', 'cf_cvg'],
}
NL_BANDS_ALL = ['avg_rad', 'avg_vis', 'cf_cvg']

SCENES_PER_REQUEST = 10     # Landsat scenes per download request
MONTHS_PER_REQUEST = 24     # night light items per download request

# Format records written to the zip comment. A zip with a different record is rebuilt.
LANDSAT_FORMAT = 'landsat;bands=' + ','.join(LANDSAT_BANDS) + ';invalid=0;format=3'
NL_FORMAT = 'nightlight;float32;bands=radiance,cf_cvg;unobserved=0;format=3'


# =============================================================================
# Earth Engine authentication (service account, non-interactive)
# The key path and project can be overridden with environment variables for a local run.
# =============================================================================
service_account = 'ee-xxxx.iam.gserviceaccount.com'
key_file = os.environ.get('SOCIOSAT_EE_KEY_FILE', "/dbfs/mnt/.../xxxx.json")
credentials = ee.ServiceAccountCredentials(service_account, key_file)
ee.Initialize(credentials, project=os.environ.get('SOCIOSAT_EE_PROJECT', 'rare-deployment-xxxxx-xx'))
print('Earth Engine authenticated!')


# =============================================================================
# Download helpers
# =============================================================================
class TransientDownloadError(Exception):
    """A failure worth retrying: rate limit, server busy, timeout."""


# Errors retried by the @retry decorators; any other error is printed and the location skipped.
RETRY_ON = (TransientDownloadError, requests.exceptions.ConnectionError, requests.exceptions.Timeout)
_TRANSIENT_TEXT = ('too many concurrent', 'rate limit', 'quota', 'timed out', 'internal error',
                   'unavailable', 'deadline')


def _is_transient(error):
    return any(t in str(error).lower() for t in _TRANSIENT_TEXT)


def download_zip(image, params, timeout=300):
    """getDownloadURL + GET; raises TransientDownloadError for failures worth retrying."""
    try:
        url = image.getDownloadURL(params)
    except ee.EEException as e:
        if _is_transient(e):
            raise TransientDownloadError(str(e)) from e
        raise
    r = requests.get(url, timeout=timeout)
    if r.status_code == 200:
        return r.content
    if r.status_code in (429, 500, 502, 503, 504):
        raise TransientDownloadError(f'{r.status_code}: {r.reason}')
    raise requests.exceptions.HTTPError(f'{r.status_code}: {r.text[:300]}')


def _batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _write_zip(zip_path, new_zip_bytes, expected, keep, order, replace=False, comment=''):
    """
    Merge a downloaded zip into zip_path and write the result atomically.

    expected: file names the download must contain; an incomplete download is refused
        and the existing zip is left unchanged.
    keep(name): whether an existing member is kept (members of other formats are dropped).
    order(name): sort key; members are written in this order (the dataset code relies on it).
    replace: start from an empty zip instead of the existing one.
    """
    with zipfile.ZipFile(io.BytesIO(new_zip_bytes)) as zf:
        new = {n: zf.read(n) for n in zf.namelist() if n.endswith('.tif')}
    missing = set(expected) - set(new)
    if missing:
        raise ValueError(f'Incomplete download, {len(missing)} files missing, e.g. {sorted(missing)[:3]}')

    members = {}
    if not replace and os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path) as old:
            members = {n: old.read(n) for n in old.namelist() if keep(n)}
    members.update({n: new[n] for n in expected})

    tmp = zip_path + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as out:
        for n in sorted(members, key=order):
            out.writestr(n, members[n])
        out.comment = comment.encode()
    os.replace(tmp, zip_path)


# =============================================================================
# Landsat
# =============================================================================
def _is_landsat_member(name):
    m = LANDSAT_MEMBER.match(name)
    return bool(m) and m.group('band') in LANDSAT_BANDS


def _landsat_order(name):
    """Chronological, then scene, then band order of LANDSAT_BANDS."""
    m = LANDSAT_MEMBER.match(name)
    return m.group('date_hour'), m.group('scene'), LANDSAT_BANDS.index(m.group('band'))


def _select_scenes(table):
    """
    {scene ID: date-hour tag} from rows (product ID, scene centre time, time, bad fraction).

    Keeps one scene per (date-hour, sensor), the one with the fewest bad pixels: a location
    covered by two adjacent WRS rows has two scenes with the same tag, which the dataset
    code would merge into one frame.
    """
    best = {}
    for product_id, centre_time, t, bad in table:
        p = product_id.split('_')                        # LC08_L2SP_173057_20240210_20240216_02_T1
        scene_id = f'{p[0]}_{p[2]}_{p[3]}'               # LC08_173057_20240210
        date = datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        date_hour = f'{date}-{centre_time[:2]}'          # same tag as utils.add_date_hour_to_bands
        key = (date_hour, p[0])
        if key not in best or bad < best[key][1]:
            best[key] = (scene_id, bad)
    return {scene_id: date_hour for (date_hour, _), (scene_id, _) in best.items()}


def _landsat_scene_image(scene_id, date_hour):
    """
    The LANDSAT_BANDS of one scene, named like the original files:
    '<prefix><scene ID>_<YYYY-MM-dd-HH>_<BAND>', e.g. '2_LC08_173057_20240210_2024-02-10-08_RED'.
    Pixels that are not valid (see utils.landsat_valid_mask) are 0 in all six bands.
    """
    sensor = scene_id[:4]
    img = LandsatExporter.rename(ee.Image(f'{LandsatExporter.COLLECTIONS[sensor]}/{scene_id}'), sensor)
    valid = landsat_valid_mask(img).unmask(0, sameFootprint=False)
    sr = img.select(MS_BANDS).updateMask(valid).unmask(0, sameFootprint=False)
    # For later (see LANDSAT_BANDS):
    # qa = img.select(['QA_PIXEL', 'QA_RADSAT']).unmask(65535, sameFootprint=False)
    # sr = ee.Image.cat([sr, valid, qa])
    out = sr.select(LANDSAT_BANDS)
    return out.rename([f'{SCENE_PREFIX[sensor]}{scene_id}_{date_hour}_{b}' for b in LANDSAT_BANDS])


@retry(exceptions=RETRY_ON, tries=10, delay=1, backoff=2)
def export_row_loc(row, DOWNLOAD_DIR, prev_size=None, start_date=None, end_date=None, bad_px_frac_thresh=0.20):
    """
    Downloads the Landsat scenes of one location (row) into <DOWNLOAD_DIR>/<id>/landsat.zip.

    - Collects Landsat 5/7/8/9 scenes over the patch in [start_date, end_date).
    - Keeps every scene with at most bad_px_frac_thresh bad pixels in the patch, one per
      date, hour and sensor.
    - Downloads only the scenes not yet in landsat.zip and adds them to it.

    Parameters:
    - row: pandas Series for one location, with 'lon' and 'lat'; row.name is the index.
    - DOWNLOAD_DIR: folder holding one subfolder per location.
    - prev_size: offset added to row.name for the folder ID (None: no offset).
    - start_date, end_date: 'YYYY-MM-DD'; end_date is exclusive.
    - bad_px_frac_thresh: largest accepted share of bad pixels in the patch (0 to 1).
    """
    loc_id = str(row.name + prev_size) if prev_size is not None else str(row.name)
    file_name = os.path.join(DOWNLOAD_DIR, loc_id, 'landsat.zip')
    Path(os.path.join(DOWNLOAD_DIR, loc_id)).mkdir(parents=True, exist_ok=True)

    # Point, patch and scenes passing the bad pixel threshold
    loc = ee.Geometry.Point([row['lon'], row['lat']])
    loc_bbox = loc.buffer(IMAGE_WIDTH / 2).bounds()
    loc_collection = add_bad_px_frac(LandsatExporter.get_collection(loc, start_date, end_date), loc_bbox)
    good_loc_collection = loc_collection.filter(ee.Filter.lte('BAD_PX_FRAC', bad_px_frac_thresh))

    try:
        table = good_loc_collection.reduceColumns(
            ee.Reducer.toList(4), ['LANDSAT_PRODUCT_ID', 'SCENE_CENTER_TIME', 'system:time_start', 'BAD_PX_FRAC']
        ).get('list').getInfo()
        scenes = _select_scenes(table)
        if not scenes:
            print(f'No Landsat scene for row {loc_id} passes the {bad_px_frac_thresh:.0%} bad pixel threshold')
            return

        # What is stored already; a zip in another format is rebuilt once
        rebuild = os.path.exists(file_name) and zip_comment(file_name) != LANDSAT_FORMAT
        stored = {} if rebuild else landsat_scenes_in_zip(file_name)
        tags = {} if rebuild else _stored_scene_tags(file_name)
        complete = {s for s, bands in stored.items() if set(LANDSAT_BANDS) <= bands}
        stored_keys = {(tags[s], s[:4]) for s in complete}        # (date-hour, sensor) already present
        todo = sorted((s for s in scenes if s not in complete and (scenes[s], s[:4]) not in stored_keys),
                      key=lambda s: (scenes[s], s))
        if not todo:
            return

        for k, batch in enumerate(_batches(todo, SCENES_PER_REQUEST)):
            fresh = (rebuild and k == 0) or not os.path.exists(file_name)
            if fresh:
                params = {'name': loc_id, 'region': loc_bbox, 'dimensions': [PATCH_PX, PATCH_PX], 'filePerBand': True}
            else:
                params = zip_grid_params(file_name, loc_id)          # same grid as the stored scenes
            dwnld_img = ee.Image.cat([_landsat_scene_image(s, scenes[s]) for s in batch]).toUint16()
            data = download_zip(dwnld_img, params)
            expected = {f'{loc_id}.{SCENE_PREFIX[s[:4]]}{s}_{scenes[s]}_{b}.tif' for s in batch for b in LANDSAT_BANDS}
            _write_zip(file_name, data, expected, keep=_is_landsat_member, order=_landsat_order,
                       replace=fresh, comment=LANDSAT_FORMAT)
    except (ee.EEException, requests.exceptions.HTTPError, ValueError) as e:
        if _is_transient(e):
            raise TransientDownloadError(str(e)) from e
        print(f'Error for row {loc_id} (Landsat): {str(e)[:300]}')


def _stored_scene_tags(zip_path):
    """{scene ID: date-hour tag} of the scenes stored in a landsat.zip."""
    tags = {}
    for n in zip_members(zip_path):
        m = LANDSAT_MEMBER.match(n)
        if m:
            tags[m.group('scene')] = m.group('date_hour')
    return tags


# =============================================================================
# Night lights
# =============================================================================
def _split_nl_member(name):
    """'<id>.<item>_<band>.tif' -> (item, band), or None."""
    stem = name.split('.', 1)[-1][:-4]
    for band in sorted(NL_BANDS_ALL, key=len, reverse=True):
        if stem.endswith('_' + band):
            return stem[:-len(band) - 1], band
    return None


def _is_nl_member(name):
    return name.endswith('.tif') and _split_nl_member(name) is not None


def _nl_order(name):
    """Item (month) order, radiance before cf_cvg, as in the original toBands() export."""
    item, band = _split_nl_member(name)
    return item, band == 'cf_cvg'


def _nightlight_month_image(product, index, grid):
    """
    One month (VIIRS) or year (DMSP) on the 7 x 7 grid.
    Radiance is averaged over the observed part of each cell only (cf_cvg > 0); a cell with
    no observation is 0, and its cf_cvg of 0 marks it as unobserved, not dark.
    """
    collection = NightLightExporter.DMSP_COLLECTION if product == 'dmsp' else NightLightExporter.VIIRS_COLLECTION
    rad_band = NightLightExporter.RADIANCE_BAND[product]
    src = ee.Image(f'{collection}/{index}')
    rad, cvg = src.select(rad_band), src.select('cf_cvg')
    valid = cvg.gt(0).And(cvg.mask()).And(rad.mask()).unmask(0, sameFootprint=False)
    stack = ee.Image.cat([rad.updateMask(valid).rename(rad_band),
                          cvg.unmask(0, sameFootprint=False).rename('cf_cvg')])
    # For later (see NL_BANDS): valid.toFloat().rename('valid_fraction'), the observed share of each cell.
    # Area weighted mean of the ~464 m (VIIRS) or ~928 m (DMSP) source pixels in each cell
    coarse = stack.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(
        crs=grid['crs'], crsTransform=grid['crs_transform'])
    out = ee.Image.cat([coarse.select(rad_band).unmask(0, sameFootprint=False), coarse.select('cf_cvg')])
    return out.rename([f'{index}_{b}' for b in NL_BANDS[product]]).toFloat()


@retry(exceptions=RETRY_ON, tries=10, delay=1, backoff=2)
def export_nl_row_loc(row, DOWNLOAD_DIR, prev_size=0, start_date=None, end_date=None):
    """
    Downloads the night lights of one location into <DOWNLOAD_DIR>/<id>/nightlight.zip.

    Dates are 'YYYY-MM-DD'; end_date is exclusive. Without dates the window is Jan 1 of
    the row's 'year' to Jan 1 of the next year. The product is chosen per date: DMSP
    before 2012, VIIRS from 2014 (neither covers 2012 and 2013).
    """
    # Row index as unique ID; prev_size keeps IDs continuous across folds or countries
    loc_id = str(row.name + prev_size)
    file_name = os.path.join(DOWNLOAD_DIR, loc_id, 'nightlight.zip')
    Path(os.path.join(DOWNLOAD_DIR, loc_id)).mkdir(parents=True, exist_ok=True)

    start_date_str = start_date or f"{int(row['year'])}-01-01"
    end_date_str = end_date or f"{int(row['year']) + 1}-01-01"
    if end_date_str <= '1992-01-01':                     # before any night light product
        return

    loc = ee.Geometry.Point([row['lon'], row['lat']])
    loc_bbox = loc.buffer(IMAGE_WIDTH / 2).bounds()

    try:
        items = []
        for product, col in NightLightExporter.get_collections(loc, start_date_str, end_date_str):
            items += [(product, i) for i in col.aggregate_array('system:index').getInfo()]
        if not items:
            print(f'Warning: No night light images for row {loc_id} between {start_date_str} and {end_date_str}. Skipping.')
            return

        # What is stored already; a zip in another format (e.g. uint16) is rebuilt once
        rebuild = os.path.exists(file_name) and zip_comment(file_name) != NL_FORMAT
        stored = {} if rebuild else items_in_zip(file_name, NL_BANDS_ALL)
        todo = [(p, i) for p, i in items if not set(NL_BANDS[p]) <= stored.get(i, set())]
        if not todo:
            return

        if os.path.exists(file_name) and not rebuild:
            params = zip_grid_params(file_name, loc_id)          # same grid as the stored months
        else:
            # The 7 x 7 grid of the original request: the patch's bounding box in degrees, in 7 x 7 cells
            ring = loc_bbox.coordinates().getInfo()[0]
            xs, ys = [c[0] for c in ring], [c[1] for c in ring]
            xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
            params = {'name': loc_id, 'crs': 'EPSG:4326', 'dimensions': f'{NL_PX}x{NL_PX}', 'filePerBand': True,
                      'crs_transform': [(xmax - xmin) / NL_PX, 0, xmin, 0, -(ymax - ymin) / NL_PX, ymax]}

        for k, batch in enumerate(_batches(todo, MONTHS_PER_REQUEST)):
            dwnld_img = ee.Image.cat([_nightlight_month_image(p, i, params) for p, i in batch])
            data = download_zip(dwnld_img, params)
            expected = {f'{loc_id}.{i}_{b}.tif' for p, i in batch for b in NL_BANDS[p]}
            _write_zip(file_name, data, expected, keep=_is_nl_member, order=_nl_order,
                       replace=(rebuild and k == 0), comment=NL_FORMAT)
    except (ee.EEException, requests.exceptions.HTTPError, ValueError) as e:
        if _is_transient(e):
            raise TransientDownloadError(str(e)) from e
        print(f'Error for row {loc_id} (night lights): {str(e)[:300]}')


# =============================================================================
# Buildings
# =============================================================================
@retry(exceptions=RETRY_ON, tries=10, delay=1, backoff=2)
def export_building_row_loc(row, DOWNLOAD_DIR, year=2023, prev_size=0, presence_threshold=0.5, source_m=4.0):
    """
    Downloads the Open Buildings features of one location into <DOWNLOAD_DIR>/<id>/buildings.zip,
    on the grid of the location's landsat.zip (run export_row_loc first).

    Bands: BuildingExporter.FEATURES (building_presence, building_height,
    building_fractional_count), the names read by create_dataset_utils.
    """
    loc_id = str(row.name + prev_size)
    file_name = os.path.join(DOWNLOAD_DIR, loc_id, 'buildings.zip')
    # What the zip holds; a zip with another year, band set or settings is rebuilt
    record = (f'buildings;year={year};bands=' + ','.join(BuildingExporter.FEATURES)
              + f';threshold={presence_threshold:g};source_m={source_m:g};format=3')
    if zip_comment(file_name) == record:
        return
    Path(os.path.join(DOWNLOAD_DIR, loc_id)).mkdir(parents=True, exist_ok=True)

    loc = ee.Geometry.Point([row['lon'], row['lat']])
    loc_bbox = loc.buffer(IMAGE_WIDTH / 2).bounds()

    try:
        if BuildingExporter.get_tiles(loc_bbox, year).size().getInfo() == 0:
            print(f'Skipping Buildings for {loc_id}: no Open Buildings data for {year}')
            return

        landsat_zip = os.path.join(DOWNLOAD_DIR, loc_id, 'landsat.zip')
        if os.path.exists(landsat_zip):
            # Same CRS, transform and 224 x 224 size as the Landsat patch: pixel for pixel
            params = zip_grid_params(landsat_zip, loc_id)
            target = ee.Projection(params['crs'], params['crs_transform'])
        else:
            print(f'Buildings for {loc_id}: no landsat.zip yet, using a 30 m grid of the buildings tile')
            params = {'name': loc_id, 'region': loc_bbox, 'dimensions': [PATCH_PX, PATCH_PX], 'filePerBand': True}
            target = BuildingExporter.default_target(loc_bbox, year)

        buildings_img = BuildingExporter.get_features(loc_bbox, year, target, presence_threshold, source_m)
        data = download_zip(buildings_img, params)
        expected = {f'{loc_id}.{b}.tif' for b in BuildingExporter.FEATURES}
        merge_zip_atomic(file_name, data, expected=expected, replace=True, comment=record)
    except (ee.EEException, requests.exceptions.HTTPError, ValueError) as e:
        if _is_transient(e):
            raise TransientDownloadError(str(e)) from e
        print(f'Skipping Buildings for {loc_id}: {str(e)[:300]}')


# =============================================================================
# Visualisation and alignment checks (read the zips only; no Earth Engine call)
# =============================================================================
UNHCR_BLUE = '#0072BC'
NO_OBS = '#9fd0f0'   # night light cells never observed cloud free


def _read_zip_tifs(zip_path, names):
    """{name: (array, transform, crs)} for the given members."""
    #from rasterio.io import MemoryFile
    out = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in names:
            with MemoryFile(zf.read(n)) as mem, mem.open() as src:
                out[n] = (src.read(1), src.transform, src.crs.to_string())
    return out


def _loc_id(loc_dir):
    """Folder name of a location ('12' for '.../images_A/12/')."""
    return os.path.basename(os.path.normpath(loc_dir))


def _extent(arr, t):
    """(left, right, bottom, top) for imshow, whatever the row order."""
    h, w = arr.shape
    xs, ys = (t.c, t.c + t.a * w), (t.f, t.f + t.e * h)
    return min(xs), max(xs), min(ys), max(ys)


def _to_grid(arr, t, crs, ref_t, ref_crs, shape):
    """Warp a layer onto the Landsat grid (nearest neighbour, values unchanged) for display."""
    # from rasterio.warp import Resampling, reproject
    dst = np.full(shape, np.nan, dtype='float32')
    reproject(arr.astype('float32'), dst, src_transform=t, src_crs=crs, src_nodata=np.nan,
              dst_transform=ref_t, dst_crs=ref_crs, dst_nodata=np.nan, resampling=Resampling.nearest)
    return dst


def landsat_scene_list(loc_dir):
    """Stored scenes, oldest first, as [(scene ID, date-hour tag)]."""
    return sorted(_stored_scene_tags(os.path.join(loc_dir, 'landsat.zip')).items(), key=lambda kv: kv[1])


def landsat_rgb(loc_dir, scene=None, bands=('RED', 'GREEN', 'BLUE')):
    """Stretched composite (rows, cols, 3), its transform and CRS, and the scene date."""
    path = os.path.join(loc_dir, 'landsat.zip')
    scenes = landsat_scene_list(loc_dir)
    scene, date_hour = (scene, dict(scenes)[scene]) if scene else scenes[-1]
    names = {m.group('band'): n for n in zip_members(path)
             if (m := LANDSAT_MEMBER.match(n)) and m.group('scene') == scene}
    data = _read_zip_tifs(path, [names[b] for b in bands])
    dn = np.stack([data[names[b]][0].astype('float32') for b in bands], axis=-1)
    valid = (dn > 0).all(-1)                             # invalid pixels are 0 in every band
    refl = dn * 2.75e-05 - 0.2
    lo, hi = np.percentile(refl[valid], (2, 98)) if valid.any() else (0.0, 0.3)
    rgb = np.clip((refl - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb[~valid] = 1.0                                    # not valid: white
    _, t, crs = data[names[bands[0]]]
    return rgb, t, crs, date_hour[:10]


def _nl_month(path, loc_id, item, bands):
    """Radiance of one item, NaN where cf_cvg == 0 (unobserved)."""
    rad_band = 'avg_rad' if 'avg_rad' in bands else 'avg_vis'
    names = [f'{loc_id}.{item}_{b}.tif' for b in (rad_band, 'cf_cvg')]
    d = _read_zip_tifs(path, names)
    rad, cvg = d[names[0]][0].astype('float32'), d[names[1]][0]
    return np.where(cvg > 0, rad, np.nan), d[names[0]][1], d[names[0]][2]


def nightlight_mean(loc_dir):
    """Mean radiance over stored months, using observed cells only (NaN where never observed)."""
    path = os.path.join(loc_dir, 'nightlight.zip')
    months = [_nl_month(path, _loc_id(loc_dir), item, bands)
              for item, bands in sorted(items_in_zip(path, NL_BANDS_ALL).items())]
    with np.errstate(all='ignore'):
        mean = np.nanmean(np.stack([m[0] for m in months]), axis=0)
    return mean, months[0][1], months[0][2], len(months)


def buildings_band(loc_dir, band):
    """One buildings band as float32, with its transform and CRS."""
    path = os.path.join(loc_dir, 'buildings.zip')
    name = f'{_loc_id(loc_dir)}.{band}.tif'
    arr, t, crs = _read_zip_tifs(path, [name])[name]
    return arr.astype('float32'), t, crs


def alignment_report(DOWNLOAD_DIR, ids):
    """
    Per location: CRS and pixel size of each layer, and the largest distance (m, in the
    Landsat CRS) between the corners of each layer and of the Landsat patch. Buildings
    should be on exactly the Landsat grid (offset 0); night lights come back in EPSG:4326,
    so an offset of some metres is expected.
    """
    #from pyproj import Transformer
    rows = []
    for i in ids:
        loc_dir = os.path.join(DOWNLOAD_DIR, str(i))
        rgb, lt, lcrs, _ = landsat_rgb(loc_dir)
        h, w = rgb.shape[:2]
        corners = np.array([(lt.c + lt.a * x, lt.f + lt.e * y) for x, y in ((0, 0), (w, 0), (w, h), (0, h))])
        row = {'id': i, 'landsat_crs': lcrs, 'landsat_px_m': round(abs(lt.a), 2)}
        for layer, (arr, t, crs) in (('nightlight', nightlight_mean(loc_dir)[:3]),
                                     ('buildings', buildings_band(loc_dir, 'building_presence'))):
            hh, ww = arr.shape
            pts = [(t.c + t.a * x, t.f + t.e * y) for x, y in ((0, 0), (ww, 0), (ww, hh), (0, hh))]
            if crs != lcrs:
                pts = list(zip(*Transformer.from_crs(crs, lcrs, always_xy=True).transform(*zip(*pts))))
            row[f'{layer}_crs'] = crs
            row[f'{layer}_offset_m'] = round(float(np.max(np.hypot(*(np.array(pts) - corners).T))), 1)
        row['buildings_on_landsat_grid'] = row['buildings_offset_m'] < 0.01
        rows.append(row)
    return pd.DataFrame(rows)


def plot_location(loc_dir, lon=None, lat=None, title='', overlay=False, alpha=0.6, save=None):
    """
    All layers of one location on the Landsat map axes (metres in the Landsat CRS).

    Panels: Landsat true colour; night lights (mean of stored months, greyscale: black dark,
    white bright, light blue never observed) with the 7 x 7 cells outlined; building presence;
    building height; all layers together; alignment check.
    overlay=True draws night lights and buildings semi transparent over the true colour image.
    """
    # import matplotlib.pyplot as plt
    # from matplotlib.colors import LinearSegmentedColormap, Normalize
    # from mpl_toolkits.axes_grid1 import make_axes_locatable
    # from pyproj import Transformer

    rgb, lt, lcrs, date = landsat_rgb(loc_dir)
    ext = _extent(rgb[..., 0], lt)
    shape = rgb.shape[:2]
    nl, nt, ncrs, n_months = nightlight_mean(loc_dir)
    nl_on = _to_grid(nl, nt, ncrs, lt, lcrs, shape)
    nl_inside = ~np.isnan(_to_grid(np.ones_like(nl), nt, ncrs, lt, lcrs, shape))
    presence, bt, bcrs = buildings_band(loc_dir, 'building_presence')
    height, _, _ = buildings_band(loc_dir, 'building_height')
    if bcrs != lcrs or bt != lt:                          # only if buildings are not on the Landsat grid
        presence = _to_grid(presence, bt, bcrs, lt, lcrs, shape)
        height = _to_grid(height, bt, bcrs, lt, lcrs, shape)

    cmap_night = plt.get_cmap('gray').with_extremes(bad=NO_OBS)
    cmap_build = LinearSegmentedColormap.from_list('buildings', ['#ffffff', '#8ec1e6', UNHCR_BLUE, '#00375e'])

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=110)
    a = axes.ravel()
    cax = []
    for ax in a[:5]:
        c = make_axes_locatable(ax).append_axes('right', size='4%', pad=0.08)   # keeps all maps the same size
        c.set_axis_off()
        cax.append(c)

    def style(ax, t):
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect('equal')
        ax.set_title(t, fontsize=9, loc='left')
        ax.tick_params(labelsize=6)
        ax.ticklabel_format(useOffset=False, style='plain')

    def colourbar(im, c, label):
        c.set_axis_on()
        cb = fig.colorbar(im, cax=c)
        cb.ax.tick_params(labelsize=6)
        cb.set_label(label, fontsize=7)

    def nl_cells(ax, colour):
        """Edges of the 7 x 7 night light cells, warped into the Landsat CRS."""
        tr = Transformer.from_crs(ncrs, lcrs, always_xy=True)
        h, w = nl.shape
        for k in range(w + 1):
            x, y = np.full(8, nt.c + nt.a * k), np.linspace(nt.f, nt.f + nt.e * h, 8)
            ax.plot(*tr.transform(x, y), color=colour, lw=0.6)
        for k in range(h + 1):
            x, y = np.linspace(nt.c, nt.c + nt.a * w, 8), np.full(8, nt.f + nt.e * k)
            ax.plot(*tr.transform(x, y), color=colour, lw=0.6)

    # 1 Landsat
    a[0].imshow(rgb, extent=ext, interpolation='nearest')
    style(a[0], f'Landsat true colour, {date}')

    # 2 Night lights
    if overlay:
        a[1].imshow(rgb, extent=ext, interpolation='nearest')
    vmax = float(np.nanmax(nl)) if np.isfinite(nl).any() and np.nanmax(nl) > 0 else 1.0
    shown = np.where(nl_inside, nl_on, np.nan)
    shown = np.ma.masked_invalid(shown) if overlay else np.ma.masked_where(~nl_inside, shown)
    im = a[1].imshow(shown, extent=ext, cmap=cmap_night, norm=Normalize(0, vmax),
                     alpha=alpha if overlay else 1, interpolation='nearest')
    nl_cells(a[1], '#7b8794')
    style(a[1], f'Night lights, mean of {n_months} months')
    colourbar(im, cax[1], 'nW/cm²/sr')

    # 3 Building presence, 4 building height
    h_pos = height[height > 0]
    panels = ((a[2], presence, cax[2], 'Building presence (mean confidence)', 'confidence', 1.0),
              (a[3], height, cax[3], 'Building height (built pixels)', 'metres',
               float(np.percentile(h_pos, 99)) if h_pos.size else 1.0))
    for ax, data, c, panel_title, label, vmax_ in panels:
        if overlay:
            ax.imshow(rgb, extent=ext, interpolation='nearest')
        shown = np.ma.masked_where(~(data > 0), data) if overlay or ax is a[3] else np.ma.masked_invalid(data)
        im = ax.imshow(shown, extent=ext, cmap=cmap_build, vmin=0, vmax=vmax_,
                       alpha=alpha if overlay else 1, interpolation='nearest')
        style(ax, panel_title)
        colourbar(im, c, label)

    # 5 Everything together
    a[4].imshow(rgb, extent=ext, interpolation='nearest')
    nl_cells(a[4], 'white')
    a[4].contour(np.nan_to_num(presence), levels=[0.1], extent=(ext[0], ext[1], ext[3], ext[2]),
                 colors=[UNHCR_BLUE], linewidths=0.9)
    style(a[4], 'Together: night light cells (white), buildings (blue)')

    if lon is not None:
        x, y = Transformer.from_crs('EPSG:4326', lcrs, always_xy=True).transform(lon, lat)
        for ax in a[:5]:
            ax.plot(x, y, marker='o', ms=6, mfc=UNHCR_BLUE, mec='white', mew=1.5, zorder=5)

    # 6 Alignment check
    rep = alignment_report(os.path.dirname(os.path.normpath(loc_dir)), [_loc_id(loc_dir)]).iloc[0]
    lines = [f'Landsat     {rep.landsat_crs}, {rep.landsat_px_m:g} m pixels',
             f'Night       {rep.nightlight_crs}',
             f'  footprint offset {rep.nightlight_offset_m:g} m',
             f'Buildings   {rep.buildings_crs}',
             f'  footprint offset {rep.buildings_offset_m:g} m',
             f'  on the Landsat grid: {"yes" if rep.buildings_on_landsat_grid else "NO"}',
             f'Scenes stored: {len(landsat_scene_list(loc_dir))}']
    a[5].set_axis_off()
    a[5].text(0, 1, '\n'.join(lines), va='top', fontsize=8, family='monospace', transform=a[5].transAxes)
    a[5].set_title('Alignment check', fontsize=9, loc='left')

    fig.suptitle(title or f'Location {_loc_id(loc_dir)}' + ('  (layers over true colour)' if overlay else ''),
                 fontsize=12, x=0.01, ha='left')
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200, bbox_inches='tight')
    return fig


def plot_nightlight_series(loc_dir, ncols=6, save=None):
    """Every stored month on one greyscale scale; light blue = no cloud free observation."""
    # import matplotlib.pyplot as plt
    # from matplotlib.colors import Normalize
    path = os.path.join(loc_dir, 'nightlight.zip')
    months = [(item, _nl_month(path, _loc_id(loc_dir), item, bands)[0])
              for item, bands in sorted(items_in_zip(path, NL_BANDS_ALL).items())]
    finite = np.concatenate([m[np.isfinite(m)] for _, m in months]) if months else np.array([])
    norm = Normalize(0, float(finite.max()) if finite.size and finite.max() > 0 else 1.0)
    cmap = plt.get_cmap('gray').with_extremes(bad=NO_OBS)
    nrows = max(1, int(np.ceil(len(months) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, 1.7 * nrows + 0.6), dpi=110, squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    im = None
    for ax, (item, m) in zip(axes.ravel(), months):
        im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, norm=norm, interpolation='nearest')
        ax.set_title(f'{item[:4]}-{item[4:6]}' if item[:6].isdigit() else item, fontsize=7)
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01).set_label('nW/cm²/sr', fontsize=7)
    fig.suptitle(f'Night lights, location {_loc_id(loc_dir)}', fontsize=10, x=0.01, ha='left')
    if save:
        fig.savefig(save, dpi=200, bbox_inches='tight')
    return fig
