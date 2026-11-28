import ee

class VIIRSExporter:
    """
    Class for exporting VIIRS images from Google Earth Engine

    Updated: VCMSLCFG starts in January 2014 (earlier dates return
    an empty collection); end_date is exclusive. As the GEE documentation below
    says, use cf_cvg: a cell with cf_cvg = 0 had no cloud free observation that
    month, so its avg_rad is missing, not dark.
    """
    
    @staticmethod
    def get_collection(filterpoly: ee.Geometry, start_date: str,
                 end_date: str, collection: int = None) -> ee.ImageCollection:
        """
        Creates a standardised ee.ImageCollection containing all VIIRS images of desired points
        between the desired start and end dates.

        === Documentation from GEE ===
        Monthly average radiance composite images using nighttime data from the Visible Infrared 
        Imaging Radiometer Suite (VIIRS) Day/Night Band (DNB).

        As these data are composited monthly, there are many areas of the globe where it is 
        impossible to get good quality data coverage for that month. This can be due to cloud cover, 
        especially in the tropical regions, or due to solar illumination, as happens toward the 
        poles in their respective summer months. Therefore it is recommended that users of these 
        data utilize the 'cf_cvg' band and not assume a value of zero in the average radiance image 
        means that no lights were observed.

        Cloud cover is determined using the VIIRS Cloud Mask product (VCM). In addition, data near 
        the edges of the swath are not included in the composites (aggregation zones 29-32). 
        Version 1 has NOT been filtered to screen out lights from aurora, fires, boats, and other 
        temporal lights. This separation is under development and will be included in a later version 
        of this time series. Also in development is a method to separate lights from background 
        (non-light) values.

        Prior to averaging, the DNB data is filtered to exclude data impacted by stray light, lightning, 
        lunar illumination, and cloud-cover.
        """

        viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').filterBounds(filterpoly).filterDate(start_date, end_date) # 463.83 x 463.83 m/px
        viirs = viirs.sort('system:time_start')
        return viirs