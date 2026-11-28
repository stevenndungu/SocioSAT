import ee

class DMSPExporter:
    """
    Class for exporting DMSP images from Google Earth Engine

    
    """
    
    @staticmethod
    def get_collection(filterpoly: ee.Geometry, start_date: str,
                 end_date: str, collection: int = None) -> ee.ImageCollection:
        """
        Creates a standardised ee.ImageCollection containing all DMSP images of desired points
        between the desired start and end dates.
        
        === Documentation from GEE ===
        The Defense Meteorological Program (DMSP) Operational Line-Scan System (OLS) has a unique 
        capability to detect visible and near-infrared (VNIR) emission sources at night.
        
        Version 4 of the DMSP-OLS Nighttime Lights Time Series consists of cloud-free composites 
        made using all the available archived DMSP-OLS smooth resolution data for calendar years. 
        In cases where two satellites were collecting data, two composites were produced.

        Image and data processing by NOAA's National Geophysical Data Center. DMSP data collected 
        by US Air Force Weather Agency.
        """

        dmsp = ee.ImageCollection('NOAA/DMSP-OLS/NIGHTTIME_LIGHTS').filterBounds(filterpoly).filterDate(start_date, end_date) # 927.67 x 927.67 m/px
        dmsp = dmsp.sort('system:time_start')
        return dmsp