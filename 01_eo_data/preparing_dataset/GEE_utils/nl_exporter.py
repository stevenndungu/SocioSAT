import ee

class NightLightExporter:
    """
    Night light collections: DMSP-OLS calibrated lights before 2012, VIIRS monthly from 2014.
    """

    DMSP_COLLECTION = 'NOAA/DMSP-OLS/CALIBRATED_LIGHTS_V4'
    VIIRS_COLLECTION = 'NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG'
    DMSP_END = '2012-01-01'      # DMSP used for dates before this (data end 2011-07)
    VIIRS_START = '2014-01-01'   # first VCMSLCFG month
    RADIANCE_BAND = {'dmsp': 'avg_vis', 'viirs': 'avg_rad'}   # cf_cvg exists in both

    @staticmethod
    def get_collections(filterpoly: ee.Geometry, start_date: str, end_date: str) -> list:
        """
        [(product, ee.ImageCollection), ...] covering [start_date, end_date), product 'dmsp' or 'viirs'.
        Dates are 'YYYY-MM-DD' strings; end_date is exclusive.
        """
        parts = []
        if start_date < NightLightExporter.DMSP_END:
            parts.append(('dmsp', NightLightExporter.DMSP_COLLECTION,
                          start_date, min(end_date, NightLightExporter.DMSP_END)))
        if end_date > NightLightExporter.VIIRS_START:
            parts.append(('viirs', NightLightExporter.VIIRS_COLLECTION,
                          max(start_date, NightLightExporter.VIIRS_START), end_date))
        out = []
        for product, name, s, e in parts:
            col = ee.ImageCollection(name).filterBounds(filterpoly).filterDate(s, e).sort('system:time_start')
            out.append((product, col))
        return out

    @staticmethod
    def get_collection(filterpoly: ee.Geometry, start_date: str,
                 end_date: str, collection: int = None) -> ee.ImageCollection:
        """
        Creates a standardised ee.ImageCollection containing all nightlight images of desired points
        between the desired start and end dates (kept for existing callers; product chosen per date).
        """
        parts = NightLightExporter.get_collections(filterpoly, str(start_date), str(end_date))
        if not parts:
            return ee.ImageCollection([])
        nl_col = parts[0][1]
        for _, col in parts[1:]:
            nl_col = nl_col.merge(col)
        return nl_col.sort('system:time_start')

#'NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG'
# 'NOAA/DMSP-OLS/NIGHTTIME_LIGHTS'
# def composite_nl(year: int) -> ee.Image:
#     '''Creates a median-composite nightlights (NL) image.

#     Args
#     - year: int, start year of survey

#     Returns: ee.Image, contains a single band named 'NIGHTLIGHTS'
#     '''
#     if year <= 2011:
#         img_col = ee.ImageCollection('NOAA/DMSP-OLS/CALIBRATED_LIGHTS_V4')
#     else:
#         img_col = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')

#     start_date, end_date = surveyyear_to_range(year, nl=True)
#     return img_col.filterDate(start_date, end_date).median().select([0], ['NIGHTLIGHTS'])