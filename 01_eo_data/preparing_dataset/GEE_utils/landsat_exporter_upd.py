import ee

class LandsatExporter:
    """
    Class for preparing Landsat image collections from Google Earth Engine.
    Fetches, renames, rescales, and masks clouds in data from Landsat 5, 7, 8 and 9.

    
    """
    
    MS_BANDS = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']  # Standard multispectral bands
    
    def get_collection(self, filterpoly: ee.Geometry, start_date: str = '1990-01-01',
                       end_date: str = '2021-01-01', collection: int = None,
                       cloud_cover_threshold: float = 20.0) -> ee.ImageCollection:
        """
        Creates a standardised ee.ImageCollection containing Landsat images within the polygon
        between start and end dates (default 1990-2020; end_date is exclusive). Applies cloud filtering, renaming, rescaling, and masking.
        
        Parameters:
        - filterpoly: ee.Geometry - Area to filter images by.
        - start_date, end_date: str - Date range (YYYY-MM-DD).
        - collection: int or None - 5 for Landsat 5, 7 for 7, 8 for 8, 9 for 9, None for all.
        - cloud_cover_threshold: float - Max cloud cover percentage (0-100) for initial filter.
        
        Returns: ee.ImageCollection - Filtered, processed, and sorted collection.
        """
        # Initialize individual collections
        landsat_9 = self.init_coll('LANDSAT/LC09/C02/T1_L2', filterpoly, start_date, end_date, cloud_cover_threshold)
        landsat_8 = self.init_coll('LANDSAT/LC08/C02/T1_L2', filterpoly, start_date, end_date, cloud_cover_threshold)
        landsat_7 = self.init_coll('LANDSAT/LE07/C02/T1_L2', filterpoly, start_date, end_date, cloud_cover_threshold)
        landsat_5 = self.init_coll('LANDSAT/LT05/C02/T1_L2', filterpoly, start_date, end_date, cloud_cover_threshold)
        
        if collection == 5:
            landsat = landsat_5
        elif collection == 7:
            landsat = landsat_7
        elif collection == 8:
            landsat = landsat_8
        elif collection == 9:
            landsat = landsat_9
        else:
            # Merge all collections
            landsat = landsat_5.merge(landsat_7).merge(landsat_8).merge(landsat_9)
        
        if landsat.size().getInfo() == 0:
            raise ValueError(f"No images found for the given parameters: {start_date} to {end_date}, collection={collection}")
        
        landsat = landsat.sort('system:time_start')
        
        return landsat
        
    def init_coll(self, name: str, filterpoly: ee.Geometry, start_date: str, end_date: str, cloud_threshold: float) -> ee.ImageCollection:
        """
        Initializes, filters, renames, rescales, and masks a single Landsat collection.
        """
        img_col = ee.ImageCollection(name).filterBounds(filterpoly).filterDate(start_date, end_date)\
                                          .filter(ee.Filter.lt('CLOUD_COVER', cloud_threshold))

        is_landsat_8 = name.startswith(('LANDSAT/LC08', 'LANDSAT/LC09'))  # Landsat 9 shares the Landsat 8 band layout
        if is_landsat_8:
            img_col = img_col.map(self.rename_l8).map(self.rescale_l8).map(self.mask_clouds_l8)
        else:
            img_col = img_col.map(self.rename_l57).map(self.rescale_l57).map(self.mask_clouds_l57)
        
        return img_col

    def rename_l8(self, img: ee.Image) -> ee.Image:
        """
        Renames bands for a Landsat 8 or 9 image.
        """
        newnames = ['AEROS', 'BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2', 'SR_QA_AEROSOL', 'TEMP1', 
                    'ST_ATRAN', 'ST_CDIST', 'ST_DRAD', 'ST_EMIS', 'ST_EMSD', 'ST_QA', 'ST_TRAD', 
                    'ST_URAD', 'QA_PIXEL', 'QA_RADSAT']
        return img.rename(newnames)

    def rescale_l8(self, img: ee.Image) -> ee.Image:
        """
        Rescales Landsat 8 bands to physical units.
        """
        opt = img.select(['AEROS', 'BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']).multiply(0.0000275).add(-0.2)
        therm = img.select(['TEMP1']).multiply(0.00341802).add(149)
        atmos_tran = img.select(['ST_ATRAN']).multiply(0.0001)
        cdist = img.select(['ST_CDIST']).multiply(0.01)
        radiance = img.select(['ST_DRAD', 'ST_TRAD', 'ST_URAD']).multiply(0.001)
        emissivity = img.select(['ST_EMIS', 'ST_EMSD']).multiply(0.0001)
        st_qa = img.select(['ST_QA']).multiply(0.01)
        masks = img.select(['SR_QA_AEROSOL', 'QA_PIXEL', 'QA_RADSAT'])
        
        scaled = ee.Image.cat([opt, therm, atmos_tran, cdist, radiance, emissivity, st_qa, masks]).copyProperties(img)
        scaled = scaled.set('system:time_start', img.get('system:time_start'))
        return scaled
    
    def mask_clouds_l8(self, img: ee.Image) -> ee.Image:
        """
        Masks fill, dilated cloud, cirrus, cloud, shadow and snow in Landsat 8/9 using QA_PIXEL.
        """
        qa = img.select('QA_PIXEL')
        fill_bit_mask = 1 << 0
        dilated_bit_mask = 1 << 1
        cloud_bit_mask = 1 << 3
        cirrus_bit_mask = 1 << 2
        shadow_bit_mask = 1 << 4
        snow_bit_mask = 1 << 5
        mask = qa.bitwiseAnd(cloud_bit_mask).eq(0) \
                 .And(qa.bitwiseAnd(cirrus_bit_mask).eq(0)) \
                 .And(qa.bitwiseAnd(shadow_bit_mask).eq(0)) \
                 .And(qa.bitwiseAnd(fill_bit_mask).eq(0)) \
                 .And(qa.bitwiseAnd(dilated_bit_mask).eq(0)) \
                 .And(qa.bitwiseAnd(snow_bit_mask).eq(0))
        return img.updateMask(mask)

    def rename_l57(self, img: ee.Image) -> ee.Image:
        """
        Renames bands for a Landsat 5/7 image.
        """
        newnames = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2', 'SR_ATMOS_OPACITY', 'SR_CLOUD_QA',
                    'TEMP1', 'ST_ATRAN', 'ST_CDIST', 'ST_DRAD', 'ST_EMIS', 'ST_EMSD', 'ST_QA', 'ST_TRAD',
                    'ST_URAD', 'QA_PIXEL', 'QA_RADSAT']
        return img.rename(newnames)

    def rescale_l57(self, img: ee.Image) -> ee.Image:
        """
        Rescales Landsat 5/7 bands to physical units.
        """
        opt = img.select(['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']).multiply(0.0000275).add(-0.2)
        atmos = img.select(['SR_ATMOS_OPACITY']).multiply(0.001)
        therm = img.select(['TEMP1']).multiply(0.00341802).add(149)
        atmos_tran = img.select(['ST_ATRAN']).multiply(0.0001)
        cdist = img.select(['ST_CDIST']).multiply(0.01)
        radiance = img.select(['ST_DRAD', 'ST_TRAD', 'ST_URAD']).multiply(0.001)
        emissivity = img.select(['ST_EMIS', 'ST_EMSD']).multiply(0.0001)
        st_qa = img.select(['ST_QA']).multiply(0.01)
        masks = img.select(['SR_CLOUD_QA', 'QA_PIXEL', 'QA_RADSAT'])
        
        scaled = ee.Image.cat([opt, atmos, therm, atmos_tran, cdist, radiance, emissivity, st_qa, masks]).copyProperties(img)
        scaled = scaled.set('system:time_start', img.get('system:time_start'))
        return scaled

    def mask_clouds_l57(self, img: ee.Image) -> ee.Image:
        """
        Masks fill, dilated cloud, cloud, shadow and snow in Landsat 5/7 using QA_PIXEL.
        (Bit 2, cirrus, is not set for Landsat 5 and 7.)
        """
        qa = img.select('QA_PIXEL')
        fill_bit_mask = 1 << 0
        dilated_bit_mask = 1 << 1
        cloud_bit_mask = 1 << 3
        shadow_bit_mask = 1 << 4
        snow_bit_mask = 1 << 5
        mask = qa.bitwiseAnd(cloud_bit_mask).eq(0) \
                 .And(qa.bitwiseAnd(shadow_bit_mask).eq(0)) \
                 .And(qa.bitwiseAnd(snow_bit_mask).eq(0)) \
                 .And(qa.bitwiseAnd(fill_bit_mask).eq(0)) \
                 .And(qa.bitwiseAnd(dilated_bit_mask).eq(0))
        return img.updateMask(mask)