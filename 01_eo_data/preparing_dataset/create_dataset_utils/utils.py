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
# def get_year_series_from_nl_zip(zip_file_path: str) -> np.array:
    
#     date = []
    
#     with zipfile.ZipFile(zip_file_path, 'r') as zip_file:
        
#         # Read byte data for each band tiff-file.
#         # Each band represents a year, which we wish to retrieve from the file name
#         for file_name in zip_file.namelist():
#             frame_date = datetime.strptime(file_name.split('_')[0].split('.')[1], '%Y%m%d').strftime('%Y-%m-%d')
#             date.append(frame_date)
            
#     nl_date_str = np.asarray(date)
#     years, months, days = [], [], []
#     for date_str in nl_date_str:
#         y, m, d = [int(part) for part in date_str.split('-')]
#         years.append(y)
#         months.append(m)
#         days.append(d)
        
#     date_series = np.stack([years, months, days], axis=-1)
#     date_series = (date_series - np.asarray([2023, 0, 0])) / np.asarray([1, 12, 30])
#     return date_series.astype(np.float16)


# def write_dataset(
#     data_folder_prefix: str,
#     export_objective: str,
#     batch_size: int,
#     experiment: str,
#     fold: str,
#     seed: int,
#     num_workers: int,
#     local_images_folder: str) -> None:
    
#     # Load Cluster IDs for the experiment-fold we wish to process
#     # with open(os.path.join(data_dir, 'folds.pkl'), 'rb') as f:
#     #     cluster_ids = pickle.load(f)[experiment][fold]
#     #df = pd.read_csv(os.path.join(data_dir, 'aligned_data_wealth_index/fds_rms_wealth_index_finetune_data.csv'))  
#     # df = pd.read_csv(os.path.join(data_dir, 'dhs_clusters.csv'))
#     # df = df.query('country == "cameroon"').reset_index(drop=True)
#     # df = df.query('year > 1991')
#     ################################################################################################################################################
#     # fds_rms_ssd
#     ################################################################################################################################################
#     # df = pd.read_csv(os.path.join('./aligned_data_wealth_index/fds_rms_wealth_index_with_complete.csv'))
#     # df = df.query("pop_groups=='refugee'")
#     # df['year.of.interview'] = pd.to_datetime(df['interviewdate'], errors='coerce').dt.year
#     # df['month.of.interview'] = pd.to_datetime(df['interviewdate'], errors='coerce').dt.month
#     # df_unique = df.drop_duplicates(subset=['grid_id']).reset_index(drop=True)[["grid_id",	"centroid_lon",	"centroid_lat",'year.of.interview', 'month.of.interview']]
#     # df_grids_average_comscore = df.groupby('grid_id').aggregate({'comscore': 'median'}).reset_index().rename(columns={'index': 'grid_id'})
#     # df_grids_average_comscore = pd.merge(df_grids_average_comscore, df_unique, on='grid_id')
#     # df_grids_average_comscore.rename(columns={'centroid_lon': 'lon', 'centroid_lat': 'lat'}, inplace=True)
#     # df = df_grids_average_comscore.copy()
#     # cluster_ids = np.array(list(df.index))
#     ################################################################################################################################################
#     # fds_cmr
#     ################################################################################################################################################
#     # df = pd.read_csv(os.path.join('./aligned_data_wealth_index/fds_wealth_index_cmr.csv'))
#     # df_unique = df.drop_duplicates(subset=['grid_id']).reset_index(drop=True)[["grid_id",	"centroid_lon",	"centroid_lat","interviewdate"]]
#     # df_unique['year.of.interview'] = pd.to_datetime(df_unique['interviewdate'], errors='coerce').dt.year
#     # df_unique['month.of.interview'] = pd.to_datetime(df_unique['interviewdate'], errors='coerce').dt.month
#     # df_grids_average_comscore = df.groupby('grid_id').aggregate({'comscore': 'mean'}).reset_index().rename(columns={'index': 'grid_id'})
#     # df_grids_average_comscore = pd.merge(df_grids_average_comscore, df_unique, on='grid_id')
#     # df_grids_average_comscore.rename(columns={'centroid_lon': 'lon', 'centroid_lat': 'lat'}, inplace=True)
#     # df = df_grids_average_comscore.copy()
#     # df = df.drop([1, 3]).reset_index(drop=True)
#     # cluster_ids = np.array(list(df.index))
#     ################################################################################################################################################
#     # fds_cmr
#     ################################################################################################################################################
#     # df = pd.read_csv(os.path.join('aligned_data_wealth_index/fds_wealth_index_ssd_cmr.csv'))
#     # df_split = pd.read_csv(os.path.join('aligned_data_wealth_index/train_valid_test_split_cmr.csv'))[['key_uuid','split']]
#     # df_split["split"] = np.where(df_split["split"] == "valid", "train", df_split["split"])
#     # df = pd.merge(df, df_split, on='key_uuid')
#     # df = df.query("country_left =='CMR'and split =='test'")
#     # df_unique = df.drop_duplicates(subset=['grid_id']).reset_index(drop=True)[["grid_id",	"centroid_lon",	"centroid_lat","interviewdate","split"]]
#     # df_unique['year.of.interview'] = pd.to_datetime(df_unique['interviewdate'], errors='coerce').dt.year
#     # df_unique['month.of.interview'] = pd.to_datetime(df_unique['interviewdate'], errors='coerce').dt.month
#     # df_grids_average_comscore = df.groupby('grid_id').aggregate({'comscore': 'mean'}).reset_index().rename(columns={'index': 'grid_id'})
#     # df_grids_average_comscore = pd.merge(df_grids_average_comscore, df_unique, on='grid_id')
#     # df_grids_average_comscore.rename(columns={'centroid_lon': 'lon', 'centroid_lat': 'lat'}, inplace=True)
#     # df_grids_average_comscore = df_grids_average_comscore.drop([3,4,6,7,8,9,15,30,31,32]).reset_index(drop=True) # drop indices as they do not have images
#     # df = df_grids_average_comscore.copy()
#     # cluster_ids = np.array(list(df.index))
#     # #cluster_ids = np.array(df.query("split == 'train'").index)

#     ################################################################################################################################################
#     # df = pd.read_csv(os.path.join(f'aligned_data_wealth_index/ssd_aug_aoi_grids_{fold}.csv'))
#     # df["split"] = np.where(df["split"] == "valid", "train", df["split"])
#     # df = df.query("split=='test'")
#     # df['year.of.interview'] = pd.to_datetime(df['interviewd'], errors='coerce').dt.year
#     # df['month.of.interview'] = pd.to_datetime(df['interviewd'], errors='coerce').dt.month
#     # df_unique = df.drop_duplicates(subset=['geometry']).reset_index(drop=True)[['geometry','interviewd','lon','lat','year.of.interview', 'month.of.interview','split']]
#     # df_grids_average_comscore = df.groupby('geometry').aggregate({'comscore': 'mean'})
#     # df_grids_average_comscore = pd.merge(df_grids_average_comscore, df_unique, on='geometry', how='inner')
#     # df = df_grids_average_comscore.copy()
#     # cluster_ids = np.array(list(df.index))
#     ################################################################################################################################################

#     # df = pd.read_csv(os.path.join(f'{data_folder_prefix}/ssd_aug_aoi_grids_size_20_fld_{fold}aug_3_and_above.csv'))
#     # df['year.of.interview'] = pd.to_datetime(df['interviewdate'], errors='coerce').dt.year
#     # df['month.of.interview'] = pd.to_datetime(df['interviewdate'], errors='coerce').dt.month
#     # df_unique = df.drop_duplicates(subset=['geometry']).reset_index(drop=True)[['geometry','interviewdate','lon','lat','year.of.interview', 'month.of.interview']]
#     # df_grids_average_comscore = df.groupby('geometry').aggregate({'comscore': 'mean'})
#     # df_grids_average_comscore = pd.merge(df_grids_average_comscore, df_unique, on='geometry', how='inner')
#     # #df_grids_average_comscore = df_grids_average_comscore.drop([25]).reset_index(drop=True) # drop indices as they do not have images
#     # df = df_grids_average_comscore.copy()
#     # cluster_ids = np.array(list(df.index))
#     ################################################################################################################################################
#     # ssd_aug_aoi_grids_size_30_fld_Aaug_5_and_above_11112025_contains.csv  
#     # ssd_aug_aoi_grids_size_30_fld_all_pops_A_11112025_contains.csv
#     # ssd_orig_aoi_grids_size_30_fld_all_pops_A_11112025_contains.csv 
#     df = pd.read_csv(os.path.join(f'{data_folder_prefix}/rms_fds_obs_in_ssd_aoi_grids_size_30_fld_all_pops_{fold}_11112025_contains/ssd_aug_aoi_grids_size_30_fld_{fold}aug_5_and_above_11112025_contains.csv')) 
#     df['year.of.interview']  = pd.to_datetime(df['interviewdate'], errors='coerce').dt.year
#     df['month.of.interview'] = pd.to_datetime(df['interviewdate'], errors='coerce').dt.month
#     df_unique = df.drop_duplicates(subset=['geometry']).reset_index(drop=True)[['geometry','interviewdate','lon','lat','year.of.interview', 'month.of.interview']]
#     df_grids_average_comscore = df.groupby('geometry').aggregate({'comscore': 'mean'})
#     df_grids_average_comscore = pd.merge(df_grids_average_comscore, df_unique, on='geometry', how='inner')
#     # df_grids_average_comscore = df_grids_average_comscore.drop([25]).reset_index(drop=True) # drop indices as they do not have images
#     df = df_grids_average_comscore.copy() 
#     cluster_ids = np.array(list(df.index))
#     ################################################################################################################################################
#     # Set up paths
#     datalake_dataset_folder = f'{local_images_folder}{fold}'
#     #datalake_dataset_folder = f'{local_images_folder}'
#     download_dir = f'/tmp/{datalake_dataset_folder}'
#     print(download_dir)
#     dest_dir = os.path.join('/tmp/', f'{datalake_dataset_folder}_dataset', experiment, fold, export_objective)
#     print(dest_dir)
#     if not os.path.exists(dest_dir):
#         os.makedirs(dest_dir)
        
#     if export_objective in ['targets', 'target_dates']:
#         # This is a special case where we read data from the csv and not the downloaded images
#         df.rename(columns={'comscore': 'iwi'}, inplace=True)
#         df.iwi = df.iwi.astype(float)
#         # df.loc[6313, "interviewdate"] = '8/10/2023' # temp fix -  replace with a date before row
#         # df['year'] = pd.to_datetime(df['interviewdate']).dt.year.astype(float).astype('Int64')
        
#         #df = pd.read_csv(os.path.join(data_dir, 'dhs_clusters.csv'))
#         df['ClusterID'] = cluster_ids # Temp, generate a simple auto-incrementing ID
#         df['HouseholdID'] = cluster_ids # same to household id
        

#         if export_objective == 'targets':
#             columns = ['iwi']
#         elif export_objective == 'target_dates':
#             columns = ['year.of.interview']
#         sample_generator = targets_generator(cluster_ids, df, columns, num_workers)
#     else:
#         sample_generator = input_generator(cluster_ids, export_objective, download_dir, num_workers)
    
#     start = time()

#     # Write MMap dataset
#     RaggedMmap.from_generator(
#         out_dir=dest_dir,
#         sample_generator=sample_generator,
#         batch_size=batch_size,
#         verbose=True
#     )

#     print(f'Processed {len(cluster_ids)} samples in {time() - start} seconds')
    
# def targets_generator(cluster_ids, df, columns, num_workers):
#     # Iterate over all rows and turn them into samples
#     # Yield samples as they are processed
#     for cluster_id in cluster_ids:
#         yield process_target_sample(df, cluster_id, columns)

# def process_target_sample(df, cluster_id, columns):

#     cluster_df = df[df['ClusterID'] == cluster_id]
#     return_values = []

#     if 'iwi' in columns:
#         # Get the IWI value
#         person_iwis = cluster_df[['HouseholdID', 'iwi']].dropna()
#         if person_iwis.empty:
#             # About handful of samples have no iwi values
#             # If this is the case, set to zero for now
#             print(f'No iwi values for cluster {cluster_id}')
#             cluster_iwi = 0
#         else:
#             household_iwis = person_iwis.groupby('HouseholdID')['iwi'].mean()
#             cluster_iwi = household_iwis.mean()
#         return_values.append(cluster_iwi)

#     # if 'rural' in columns:
#     #     # Get whether the cluster is rural or urban
#     #     rural_or_urban = cluster_df['rural'].values[0]
#     #     #rural = 1 if rural_or_urban == 'Rural' else 0
#     #     rural = 1 if rural_or_urban == 1 else 0
#     #     return_values.append(rural)
    
#     if 'year.of.interview' in columns:
#         # Get the year of the interview
#         year_of_interview = cluster_df['year.of.interview'].min()
#         return_values.append(year_of_interview)
    
#     if 'month.of.interview' in columns:
#         # Get the month of the interview
#         month_of_interview = cluster_df['month.of.interview'].min()
#         month_of_interview = min(1, month_of_interview)
#         return_values.append(month_of_interview)
    
#     return np.asarray(return_values, dtype=float)
            
# def input_generator(cluster_ids, export_objective, download_dir, num_workers):
    
#     # Set export function
#     if export_objective == 'landsat':
#         get_objective_from_zip = get_img_series_from_landsat_zip
#         process_sample = process_landsat_sample
#     elif export_objective == 'landsat_dates':
#         get_objective_from_zip = get_date_series_from_landsat_zip
#         process_sample = process_landsat_sample
#     elif export_objective == 'nl':
#         get_objective_from_zip = get_img_series_from_nl_zip
#         process_sample = process_nl_sample
#     elif export_objective == 'nl_years':
#         get_objective_from_zip = get_year_series_from_nl_zip
#         process_sample = process_nl_sample
#     else:
#         raise ValueError("export_objective needs to be 'landsat', 'landsat_dates', 'nl', 'nl_years', 'targets' or 'target_dates'")
    
#     # Iterate over all rows and turn them into samples
#     # Yield samples as they are processed
#     with mp.Pool(num_workers) as pool:
#         yield from pool.imap(process_sample, ((cluster_id, get_objective_from_zip, download_dir) for cluster_id in cluster_ids))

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


