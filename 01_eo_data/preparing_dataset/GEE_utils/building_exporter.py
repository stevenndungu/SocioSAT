import datetime as dt

import ee


class BuildingExporter:
    """
    Exports Google Open Buildings 2.5D Temporal features from Google Earth Engine.

    Source: GOOGLE/Research/open-buildings-temporal/v1, one set of rasters per year
    (2016 to 2023), stored at 0.5 m with an effective resolution of about 4 m.


    """

    COLLECTION = 'GOOGLE/Research/open-buildings-temporal/v1'
    SOURCE_BANDS = ['building_presence', 'building_height', 'building_fractional_count']

    # Bands exported, in this order. Same names as the source bands and as the dataset code expects.
    FEATURES = ['building_presence', 'building_height', 'building_fractional_count']
    # Available for later use (add to FEATURES and to BUILDING_BANDS in create_dataset_utils/utils.py):
    #   'built_fraction'   share of the 30 m pixel classified as built at source scale

    NODATA = 0   # value written where the source has no data

    @staticmethod
    def _year_filter(year: int) -> ee.Filter:
        """Images whose inference time falls in the calendar year."""
        start = int(dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc).timestamp())
        end = int(dt.datetime(year + 1, 1, 1, tzinfo=dt.timezone.utc).timestamp())
        return ee.Filter.And(ee.Filter.gte('inference_time_epoch_s', start),
                             ee.Filter.lt('inference_time_epoch_s', end))

    @staticmethod
    def get_tiles(filterpoly: ee.Geometry, year: int = 2023) -> ee.ImageCollection:
        """The source tiles of one year over the area."""
        return (ee.ImageCollection(BuildingExporter.COLLECTION)
                .filterBounds(filterpoly)
                .filter(BuildingExporter._year_filter(year)))

    @staticmethod
    def get_collection(filterpoly: ee.Geometry, year: int = 2023) -> ee.Image:
        """
        Mosaic of the year's tiles in the projection of the first tile.
        Kept for compatibility; downloads use get_features().
        """
        tiles = BuildingExporter.get_tiles(filterpoly, year)
        proj = ee.Image(tiles.first()).select('building_presence').projection()
        return tiles.mosaic().setDefaultProjection(proj)

    @staticmethod
    def default_target(filterpoly: ee.Geometry, year: int = 2023, scale_m: float = 30.0) -> ee.Projection:
        """A north up 30 m grid in the UTM zone of the source tiles (used only when no landsat.zip exists)."""
        tiles = BuildingExporter.get_tiles(filterpoly, year)
        crs = ee.Image(tiles.first()).select('building_presence').projection().crs()
        return ee.Projection(crs, [scale_m, 0, 0, 0, -scale_m, 0])

    @staticmethod
    def get_features(filterpoly: ee.Geometry, year: int, target: ee.Projection,
                     presence_threshold: float = 0.5, source_m: float = 4.0) -> ee.Image:
        """
        The FEATURES bands of one year, aggregated onto ``target``.

        target: projection (CRS and affine transform) of the output grid. download_eo_data
            passes the grid of the location's landsat.zip, so both layers match pixel for pixel.
        """
        tiles = BuildingExporter.get_tiles(filterpoly, year)
        tile_proj = ee.Image(tiles.first()).select('building_presence').projection()

        # 1. Mosaic, clipped to the patch plus a margin, read at source_m on the tiles' own grid.
        source = (tiles.mosaic().select(BuildingExporter.SOURCE_BANDS)
                  .clip(filterpoly.buffer(60))
                  .reproject(crs=tile_proj.atScale(source_m)))

        # 2. Built pixels, and height counted on built pixels only.
        built = source.select('building_presence').gte(presence_threshold).toFloat()
        height_x_built = source.select('building_height').unmask(0).multiply(built)
        stack = ee.Image.cat([
            source.select('building_presence').toFloat().rename('presence'),
            source.select('building_fractional_count').toFloat().rename('count'),
            built.rename('built'),
            height_x_built.rename('height_x_built')])

        # 3. Area weighted mean of the source_m pixels inside each output pixel.
        mean = stack.reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject(crs=target)
        built_share = mean.select('built')
        # mean(height x built) / mean(built) is the mean height of the built part; 0 / 0 gives 0.
        height = (mean.select('height_x_built').divide(built_share)
                  .unmask(0).updateMask(built_share.mask()))

        features = {
            'building_presence': mean.select('presence'),
            'building_height': height,
            'building_fractional_count': mean.select('count'),
            'built_fraction': built_share,            # not exported yet (see FEATURES)
        }
        return ee.Image.cat([features[b].unmask(BuildingExporter.NODATA, sameFootprint=False).rename(b)
                             for b in BuildingExporter.FEATURES]).toFloat()