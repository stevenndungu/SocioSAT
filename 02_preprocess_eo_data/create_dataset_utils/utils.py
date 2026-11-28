import os
import io
import zipfile
import numpy as np
import pandas as pd
import rasterio as rio
import multiprocessing as mp
from rasterio import MemoryFile
from typing import Tuple, Iterable
from time import time
from datetime import datetime 
from einops import rearrange
from mmap_ninja.ragged import RaggedMmap

MS_BANDS = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']
BUILDING_BANDS = ['building_presence', 'building_height', 'building_fractional_count']

def parse_landsat_file_name(file_path: str) -> Tuple[str, str, str]:
    """
    Parses the filename of an image file to extract the band, date, and collection information.
    
    Args:
        file_path (str): The path to the image file.
        
    Returns:
        Tuple[str, str, str]: A tuple containing the band, date, and collection information extracted from the filename.
    """
    
    # Only consider the last part of the file name
    # Otherwise, the indexing might be messed up by the file name
    file_path = file_path.split('.')[-2]
    
    # The collection is denoted by four characters staring with 'L'
    collection_i = file_path.find('L')
    collection = file_path[collection_i:collection_i+4]
    
    # find the date
    date = file_path.split('_')[-2]
    
    # find the band
    band = file_path.split('_')[-1]
    
    return band, date, collection

def get_img_series_from_landsat_zip(zip_file_path: str) -> np.array:
    
    sample = {}
    img_frames = []

    with zipfile.ZipFile(zip_file_path, 'r') as zip_file:
        
        # Read byte data for each band tiff-file into dict
        # Group band data by date-collection, i.e. by image frame
        for file_name in zip_file.namelist():
            band, date, collection = parse_landsat_file_name(file_name)
            
            image_frame_id = f'{date}.{collection}'
            image_frame_data_dict = sample.setdefault(image_frame_id, {})
            image_frame_data_dict[band] = zip_file.read(file_name)
        
        # Iterate over all frames in sample
        for image_frame_id, image_frame_data_dict in sample.items():
            # Get image frame as np.array with shape (width, heigh, n_channels)
            img_frame = get_landsat_frame(image_frame_data_dict)
            img_frames.append(img_frame)
            
            # Free memory (might be unnecessary)
            del(image_frame_data_dict)
    
    # Stack frames to an array and rearrange to shape (n_frames, n_channels, width, height)
    img_series = np.stack(img_frames)
    img_series = rearrange(img_series, 't h w c -> t c h w')
    return img_series

def get_landsat_frame(band_to_data_dict: dict) -> np.array:
    """
    Combines the data from the different bands of a Landsat image into a single tiff-file.

    Args:
        band_to_data_dict (dict): A dictionary mapping band names to the corresponding tiff-file data.

    Returns:
        bytes: The image data as bytes in tiff-format.
    """
    
    img_values = []
    
    for band in MS_BANDS:
        band_data = band_to_data_dict[band]
        with MemoryFile(band_data) as band_memfile:
            with band_memfile.open() as src:
                band_values = src.read(1)
                img_values.append(band_values)
    img = np.stack(img_values, axis=2)
    
    return img

def get_date_series_from_landsat_zip(zip_file_path: str) -> np.array:
    date_frames, collection_frames = get_date_and_collection_frames(zip_file_path)
    
    years, months, hours = [], [], []
    unique_date_cols = set()
    
    # Parse date strings for each frame
    for date_str, col_str in zip(date_frames, collection_frames):

        # Sometimes, the same image is included in multiple tiles on GEE
        # This wasn't discovered until after the data was exported
        # We only want to include each unique image once, so we skip duplicates
        if date_str + col_str in unique_date_cols:
            continue
        unique_date_cols.add(date_str + col_str)

        year, month, day, hour = [int(date) for date in date_str.split('-')]
        years.append(year)
        months.append(month)
        hours.append(hour)
        
    date_series = np.stack([years, months, hours], axis=-1)
    
    
    # Rescale to range 0-1
    # years: 1990 - 2020 -> 0 - 1
    # months: 0 - 12 -> 0 - 1
    # hours: 0 - 24 -> 0 - 1
    date_series = (date_series - np.asarray([2023, 0, 0])) / np.asarray([2, 12, 24])
    
    # Convert to float16 to save space
    return date_series.astype(np.float16)

def get_collection_series_from_zip(zip_file_path: str) -> np.array:
    _, collection_frames = get_date_and_collection_frames(zip_file_path)
    
    # Each frame is either 
    collection_frames = [int(frame[3]) for frame in collection_frames]
    return np.array(collection_frames, dtype=np.uint16) # Could use uint8, but keep for consistency
    
def get_date_and_collection_frames(zip_file_path: str) -> Tuple[Iterable[str], Iterable[str]]:
    
    date_frames, collection_frames = [], []

    with zipfile.ZipFile(zip_file_path, 'r') as zip_file:
            
        # Get all file names in zip archive
        file_names_with_bands = zip_file.namelist()
        
        # As each band is stored as it is own file, we only look
        # at every len(MS_BANDS)th file to avoid duplicates
        file_names = file_names_with_bands[::len(MS_BANDS)]
        
        for file_name in file_names:
            _, date, collection = parse_landsat_file_name(file_name)
            date_frames.append(date)
            collection_frames.append(collection)
        
    return date_frames, collection_frames

def get_img_series_from_nl_zip(zip_file_path: str) -> np.array:
    
    sample = {}
    img_frames = []

    with zipfile.ZipFile(zip_file_path, 'r') as zip_file:
        
        # Read byte data for each band tiff-file.
        # Each band represents a year
        for file_name in zip_file.namelist():
            frame_data = zip_file.read(file_name)
            img_frame = get_nl_frame(frame_data)
            img_frames.append(img_frame)
    
    # Stack frames to an array to shape (n_years, width, height)
    img_series = np.stack(img_frames)
    return img_series
    
def get_nl_frame(frame_data: bytes) -> np.array:
    """
    TODO: Write docs
    """
    
    with MemoryFile(frame_data) as frame_memfile:
        with frame_memfile.open() as src:
            frame = src.read(1)
    
    return frame

# def get_year_series_from_nl_zip(zip_file_path: str) -> np.array:
    
#     years = []
    
#     with zipfile.ZipFile(zip_file_path, 'r') as zip_file:
        
#         # Read byte data for each band tiff-file.
#         # Each band represents a year, which we wish to retrieve from the file name
#         for file_name in zip_file.namelist():
#             print(file_name)
#             frame_year = int(file_name.split('_')[-4][:4])
#             years.append(frame_year)
def get_year_series_from_nl_zip(zip_file_path: str) -> np.array:
    
    years = []
    
    with zipfile.ZipFile(zip_file_path, 'r') as zip_file:
        
        # Read byte data for each band tiff-file.
        # Each band represents a year, which we wish to retrieve from the file name
        for file_name in zip_file.namelist():
            frame_year = int(file_name.split('_')[0].split('.')[1][:4])
            years.append(frame_year)
            
    years = np.asarray(years)
    return years
         
    years = np.asarray(years)
    return years

def process_landsat_sample(args):
    cluster_id, get_objective_from_zip, download_dir = args
    # Get path to corresponding zip-file
    zip_file_path = os.path.join(download_dir, str(cluster_id), 'landsat.zip')
    return get_objective_from_zip(zip_file_path)

def process_nl_sample(args):
    cluster_id, get_objective_from_zip, download_dir = args
    # Get path to corresponding zip-file
    zip_file_path = os.path.join(download_dir, str(cluster_id), 'nightlight.zip')
    
    if not os.path.isfile(zip_file_path):
        # Some samples don't have any NL data
        # Return empty array if file is missing
        return []
    
    return get_objective_from_zip(zip_file_path)



def get_buildings_frame(band_to_data_dict: dict) -> np.array:
    """
    Combines the structural building bands into a single multi-channel array.
    """
    img_values = []
    
    for band in BUILDING_BANDS:
        if band in band_to_data_dict:
            band_data = band_to_data_dict[band]
            with MemoryFile(band_data) as band_memfile:
                with band_memfile.open() as src:
                    # Read the regridded band (should be 224x224)
                    band_values = src.read(1)
                    img_values.append(band_values)
        else:
            # Fallback: if a specific band is missing, add a zero array of size 224x224
            img_values.append(np.zeros((224, 224), dtype=np.float32))
            
    # Stack channels along the last axis
    img = np.stack(img_values, axis=2)
    return img

# Extraction Logic for Building ZIPs
def get_img_from_buildings_zip(zip_file_path: str) -> np.array:
    """
    Extracts the 2023 structural building features from the ZIP.
    Returns array shape: (1, n_channels, width, height)
    """
    sample = {}
    
    with zipfile.ZipFile(zip_file_path, 'r') as zip_file:
        for file_name in zip_file.namelist():
            # Identify the band name from the file (e.g., '0.building_height.tif')
            # Split by '.' and take the second to last part
            parts = file_name.split('.')
            if len(parts) >= 2:
                band = parts[-2]
                if band in BUILDING_BANDS:
                    sample[band] = zip_file.read(file_name)
    
    if not sample:
        return np.array([])

    # Get the single frame (structural snapshot)
    img_frame = get_buildings_frame(sample)
    
    # Add time dimension and rearrange to (t, c, h, w) for consistency
    img_series = np.expand_dims(img_frame, axis=0) # shape (1, h, w, c)
    img_series = rearrange(img_series, 't h w c -> t c h w')
    
    return img_series

#this wrapper function to handle the building extraction within the mp.Pool.
def process_buildings_sample(args):
    """
    Worker function for buildings to be used with imap.
    """
    cluster_id, get_objective_from_zip, download_dir = args
    # Path to the buildings.zip downloaded via GEE
    zip_file_path = os.path.join(download_dir, str(cluster_id), 'buildings.zip')
    
    if not os.path.isfile(zip_file_path):
        # Return empty list if building data is missing for this cluster
        return []
        
    return get_objective_from_zip(zip_file_path)





