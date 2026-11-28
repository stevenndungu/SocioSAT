import ee

class LandsatExporter:
    """
    Class for exporting Landsat images from Google Earth Engine

    """
    
    MS_BANDS = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']

    # Sensor code (start of the scene ID) -> Earth Engine collection
    COLLECTIONS = {
        'LT05': 'LANDSAT/LT05/C02/T1_L2',
        'LE07': 'LANDSAT/LE07/C02/T1_L2',
        'LC08': 'LANDSAT/LC08/C02/T1_L2',
        'LC09': 'LANDSAT/LC09/C02/T1_L2',
    }
    
    @staticmethod
    def get_collection(filterpoly: ee.Geometry, start_date: str,
                 end_date: str, collection: int = None) -> ee.ImageCollection:
        """
        Creates a standardised ee.ImageCollection containing all Landsat images of desired points
        between the desired start and end dates.
        Note: end_date is exclusive (Earth Engine convention): '2025-01-01' includes 31 December 2024.
        """
    
        landsat_9 = LandsatExporter.init_coll('LANDSAT/LC09/C02/T1_L2', filterpoly, start_date, end_date) # 30 x 30 m/px, from late 2021
        landsat_8 = LandsatExporter.init_coll('LANDSAT/LC08/C02/T1_L2', filterpoly, start_date, end_date) # 30 x 30 m/px
        landsat_7 = LandsatExporter.init_coll('LANDSAT/LE07/C02/T1_L2', filterpoly, start_date, end_date) # 30 x 30 m/px
        landsat_5 = LandsatExporter.init_coll('LANDSAT/LT05/C02/T1_L2', filterpoly, start_date, end_date) # 30 x 30 m/px
        
        if collection == 5:
            landsat = landsat_5
        elif collection == 7:
            landsat = landsat_7
        elif collection == 8:
            landsat = landsat_8
        elif collection == 9:
            landsat = landsat_9
        else:
            # All collections. Merging adds prefixes to system:index (e.g. '1_2_LC08_...');
            # the download code reads the scene ID from the image itself, not from these prefixes.
            landsat = landsat_5.merge(landsat_7).merge(landsat_8).merge(landsat_9)
            
        landsat = landsat.sort('system:time_start')
        
        return landsat
        
    @staticmethod
    def init_coll(name: str, filterpoly: ee.Geometry, start_date: str, end_date: str) -> ee.ImageCollection:
        """
        Creates a standardised ee.ImageCollection containing images of desired points
        between the desired start and end dates.
        :param name: str, name of collection
        :param filterpoly: ee.Geometry
        :param start_date: str, string representation of start date
        :param end_date: str, string representation of end date
        :return: ee.ImageCollection
        """
        img_col = ee.ImageCollection(name).filterBounds(filterpoly).filterDate(start_date, end_date)

        is_landsat_8 = name.startswith(('LANDSAT/LC08', 'LANDSAT/LC09'))  # Landsat 9 shares the Landsat 8 band layout
        if is_landsat_8:
            return img_col.map(LandsatExporter.rename_l8) #.map(LandsatExporter.rescale_l8)
        else:
            return img_col.map(LandsatExporter.rename_l57) #.map(LandsatExporter.rescale_l57)

    @staticmethod
    def rename(img: ee.Image, sensor: str) -> ee.Image:
        """
        Renames the bands of one scene by its sensor code ('LT05', 'LE07', 'LC08', 'LC09').
        """
        if sensor in ('LC08', 'LC09'):
            return LandsatExporter.rename_l8(img)
        return LandsatExporter.rename_l57(img)

    @staticmethod
    def rename_l8(img: ee.Image) -> ee.Image:
        """
        Renames bands for a Landsat 8 or 9 image
        :param img: ee.Image, Landsat 8 image
        :return: ee.Image, with bands renamed
        See: https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2
        Name          Scale      Offset Description
        SR_B1         2.75e-05   -0.2   Band 1 (Ultra Blue) surface reflectance, 0.435-0.451 um
        SR_B2         2.75e-05   -0.2   Band 2 (Blue) surface reflectance, 0.452-0.512 um
        SR_B3         2.75e-05   -0.2   Band 3 (Green) surface reflectance, 0.533-0.590 um
        SR_B4         2.75e-05   -0.2   Band 4 (Red) surface reflectance, 0.636-0.673 um
        SR_B5         2.75e-05   -0.2   Band 5 (Near Infrared) surface reflectance, 0.851-0.879 um
        SR_B6         2.75e-05   -0.2   Band 6 (Shortwave Infrared 1) surface reflectance, 1.566-1.651 um
        SR_B7         2.75e-05   -0.2   Band 7 (Shortwave Infrared 2) surface reflectance, 2.107-2.294 um
        SR_QA_AEROSOL                   Aerosol attributes, see Aerosol QA table
        ST_B10        0.00341802 149    Band 10 brightness temperature (Kelvin), 10.60-11.19 um
        ST_ATRAN      0.0001            Atmospheric Transmittance.
        ST_CDIST      0.01              Pixel distance to cloud.
        ST_DRAD       0.001             Downwelled Radiance.
        ST_EMIS       0.0001            Emissivity estimated from ASTER GED.
        ST_EMSD       0.0001            Emissivity standard deviation.
        ST_QA         0.01              Uncertainty of the Surface Temperature band.
        ST_TRAD       0.001             Thermal band converted to radiance.
        ST_URAD       0.001             Upwelled Radiance.
        QA_PIXEL                        Pixel quality attributes generated from the CFMASK algorithm,
                                            see Pixel QA table
        QA_RADSAT                       Radiometric saturation QA, see Radiometric Saturation QA table
        """

        newnames = ['AEROS', 'BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2', 'SR_QA_AEROSOL', 'TEMP1', 
                    'ST_ATRAN', 'ST_CDIST', 'ST_DRAD', 'ST_EMIS', 'ST_EMSD', 'ST_QA', 'ST_TRAD', 
                    'ST_URAD', 'QA_PIXEL', 'QA_RADSAT']
        return img.rename(newnames)

    @staticmethod
    def rescale_l8(img: ee.Image) -> ee.Image:
        """
        Rescales Landsat 8 image to common scale
        :param img: ee.Image, Landsat 8 image, with bands already renamed
            by rename_l8()
        :return: ee.Image, with bands rescaled
        """
        opt = img.select(['AEROS', 'BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2'])
        therm = img.select(['TEMP1'])
        atmos_tran = img.select(['ST_ATRAN'])
        cdist = img.select(['ST_CDIST'])
        radiance = img.select(['ST_DRAD', 'ST_TRAD', 'ST_URAD'])
        emissivity = img.select(['ST_EMIS', 'ST_EMSD'])
        st_qa = img.select(['ST_QA'])
        masks = img.select(['SR_QA_AEROSOL', 'QA_PIXEL', 'QA_RADSAT'])

        opt = opt.multiply(0.0000275).add(-0.2)
        therm = therm.multiply(0.00341802).add(149)
        atmos_tran = atmos_tran.multiply(0.0001)
        cdist = cdist.multiply(0.01)
        radiance = radiance.multiply(0.001)
        emissivity = emissivity.multiply(0.0001)
        st_qa = st_qa.multiply(0.01)

        scaled = ee.Image.cat([opt, therm, atmos_tran, cdist, radiance, emissivity, st_qa, masks]).copyProperties(img)
        # system properties are not copied
        scaled = scaled.set('system:time_start', img.get('system:time_start'))
        return scaled
    
    @staticmethod
    def rename_l57(img: ee.Image) -> ee.Image:
        """
        Renames bands for a Landsat 5/7 image
        :param img: ee.Image, Landsat 5/7 image
        :return: ee.Image, with bands renamed
        See: https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LT05_C02_T1_L2
             https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LE07_C02_T1_L2
        Name             Scale      Offset Description
        SR_B1            2.75e-05   -0.2   Band 1 (blue) surface reflectance, 0.45-0.52 um
        SR_B2            2.75e-05   -0.2   Band 2 (green) surface reflectance, 0.52-0.60 um
        SR_B3            2.75e-05   -0.2   Band 3 (red) surface reflectance, 0.63-0.69 um
        SR_B4            2.75e-05   -0.2   Band 4 (near infrared) surface reflectance, 0.77-0.90 um
        SR_B5            2.75e-05   -0.2   Band 5 (shortwave infrared 1) surface reflectance, 1.55-1.75 um
        SR_B7            2.75e-05   -0.2   Band 7 (shortwave infrared 2) surface reflectance, 2.08-2.35 um
        SR_ATMOS_OPACITY 0.001             Atmospheric opacity; < 0.1 = clear; 0.1 - 0.3 = average; > 0.3 = hazy
        SR_CLOUD_QA                    Cloud quality attributes, see SR Cloud QA table. Note:
                                           pixel_qa is likely to present more accurate results
                                           than sr_cloud_qa for cloud masking. See page 14 in
                                           the LEDAPS product guide.
        ST_B6            0.00341802 149 Band 6 brightness temperature (Kelvin), 10.40-12.50 um
        ST_ATRAN         0.0001        Atmospheric Transmittance.
        ST_CDIST         0.01          Pixel distance to cloud.
        ST_DRAD          0.001         Downwelled Radiance.
        ST_EMIS          0.0001        Emissivity estimated from ASTER GED.
        ST_EMSD          0.0001        Emissivity standard deviation.
        ST_QA            0.01          Uncertainty of the Surface Temperature band.
        ST_TRAD          0.001         Thermal band converted to radiance.
        ST_URAD          0.001         Upwelled Radiance.
        QA_PIXEL                       Pixel quality attributes generated from the CFMASK algorithm,
                                           see Pixel QA table
        QA_RADSAT                      Radiometric saturation QA, see Radiometric Saturation QA table
        """
        newnames = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2', 'SR_ATMOS_OPACITY', 'SR_CLOUD_QA',
                    'TEMP1', 'ST_ATRAN', 'ST_CDIST', 'ST_DRAD', 'ST_EMIS', 'ST_EMSD', 'ST_QA', 'ST_TRAD',
                    'ST_URAD', 'QA_PIXEL', 'QA_RADSAT']
        return img.rename(newnames)

    @staticmethod
    def rescale_l57(img: ee.Image) -> ee.Image:
        """
        Rescales Landsat 5/7 image to common scale
        :param img: ee.Image, Landsat 5/7 image, with bands already renamed
            by rename_l57()
        :return: ee.Image, with bands rescaled
        """
        opt = img.select(['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2'])
        atmos = img.select(['SR_ATMOS_OPACITY'])
        therm = img.select(['TEMP1'])
        atmos_tran = img.select(['ST_ATRAN'])
        cdist = img.select(['ST_CDIST'])
        radiance = img.select(['ST_DRAD', 'ST_TRAD', 'ST_URAD'])
        emissivity = img.select(['ST_EMIS', 'ST_EMSD'])
        st_qa = img.select(['ST_QA'])
        masks = img.select(['SR_CLOUD_QA', 'QA_PIXEL', 'QA_RADSAT'])

        opt = opt.multiply(0.0000275).add(-0.2)
        atmos = atmos.multiply(0.001)
        therm = therm.multiply(0.00341802).add(149)
        atmos_tran = atmos_tran.multiply(0.0001)
        cdist = cdist.multiply(0.01)
        radiance = radiance.multiply(0.001)
        emissivity = emissivity.multiply(0.0001)
        st_qa = st_qa.multiply(0.01)

        scaled = ee.Image.cat([opt, atmos, therm, atmos_tran, cdist, radiance, emissivity, st_qa, masks]).copyProperties(img)
        # system properties are not copied
        scaled = scaled.set('system:time_start', img.get('system:time_start'))
        return scaled
