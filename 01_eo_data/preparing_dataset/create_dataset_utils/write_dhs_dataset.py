#%%
import os
import argparse
import pickle
import pandas as pd
import numpy as np
import multiprocessing as mp
from time import time
from mmap_ninja.ragged import RaggedMmap
from utils import  get_img_series_from_landsat_zip, get_date_series_from_landsat_zip, get_img_series_from_nl_zip, get_year_series_from_nl_zip
#%%
def write_dataset(
    data_dir: str,
    export_objective: str,
    batch_size: int,
    experiment: str,
    fold: str,
    seed: int,
    num_workers: int) -> None:
    
    # Load Cluster IDs for the experiment-fold we wish to process
    with open(os.path.join(data_dir, 'folds.pkl'), 'rb') as f:
        cluster_ids = pickle.load(f)[experiment][fold]
    
    # Set up paths
    download_dir = os.path.join(data_dir, 'dhs_images')
    dest_dir = os.path.join(data_dir, 'dhs_dataset', experiment, fold, export_objective)
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        
    if 'target' in export_objective:
        # This is a special case where we read data from the csv and not the downloaded images
        df = pd.read_csv(os.path.join(data_dir, 'dhs_data.csv'))
        columns = ['iwi', 'rural'] if export_objective == 'targets' else ['year.of.interview', 'month.of.interview']
        sample_generator = targets_generator(cluster_ids, df, columns, num_workers)
    else:
        sample_generator = input_generator(cluster_ids, export_objective, download_dir, num_workers)
    
    start = time()

    # Write MMap dataset
    RaggedMmap.from_generator(
        out_dir=dest_dir,
        sample_generator=sample_generator,
        batch_size=batch_size,
        verbose=True
    )

    print(f'Processed {len(cluster_ids)} samples in {time() - start} seconds')
    
def targets_generator(cluster_ids, df, columns, num_workers):
    # Iterate over all rows and turn them into samples
    # Yield samples as they are processed
    for cluster_id in cluster_ids:
        yield process_target_sample(df, cluster_id, columns)

def process_target_sample(df, cluster_id, columns):

    cluster_df = df[df['ClusterID'] == cluster_id]
    return_values = []

    if 'iwi' in columns:
        # Get the IWI value
        person_iwis = cluster_df[['HouseholdID', 'iwi']].dropna()
        if person_iwis.empty:
            # About handful of samples have no iwi values
            # If this is the case, set to zero for now
            print(f'No iwi values for cluster {cluster_id}')
            cluster_iwi = 0
        else:
            household_iwis = person_iwis.groupby('HouseholdID')['iwi'].mean()
            cluster_iwi = household_iwis.mean()
        return_values.append(cluster_iwi)

    if 'rural' in columns:
        # Get wheter the cluster is rural or urban
        rural_or_urban = cluster_df['rural'].values[0]
        rural = 1 if rural_or_urban == 'Rural' else 0
        return_values.append(rural)
    
    if 'year.of.interview' in columns:
        # Get the year of the interview
        year_of_interview = cluster_df['year.of.interview'].min()
        return_values.append(year_of_interview)
    
    if 'month.of.interview' in columns:
        # Get the month of the interview
        month_of_interview = cluster_df['month.of.interview'].min()
        month_of_interview = min(1, month_of_interview)
        return_values.append(month_of_interview)
    
    return np.asarray(return_values, dtype=float)
            
def input_generator(cluster_ids, export_objective, download_dir, num_workers):
    
    # Set export function
    if export_objective == 'landsat':
        get_objective_from_zip = get_img_series_from_landsat_zip
        process_sample = process_landsat_sample
    elif export_objective == 'landsat_dates':
        get_objective_from_zip = get_date_series_from_landsat_zip
        process_sample = process_landsat_sample
    elif export_objective == 'nl':
        get_objective_from_zip = get_img_series_from_nl_zip
        process_sample = process_nl_sample
    elif export_objective == 'nl_years':
        get_objective_from_zip = get_year_series_from_nl_zip
        process_sample = process_nl_sample
    else:
        raise ValueError("export_objective needs to be 'landsat', 'landsat_dates', 'nl', 'nl_years' or 'targets'")
    
    # Iterate over all rows and turn them into samples
    # Yield samples as they are processed
    with mp.Pool(num_workers) as pool:
        yield from pool.imap(process_sample, ((cluster_id, get_objective_from_zip, download_dir) for cluster_id in cluster_ids))

def process_landsat_sample(args):
    cluster_id, get_objective_from_zip, download_dir = args
    # Get path to corresponding zip-file
    zip_file_path = os.path.join(download_dir, cluster_id, 'landsat.zip')
    return get_objective_from_zip(zip_file_path)

def process_nl_sample(args):
    cluster_id, get_objective_from_zip, download_dir = args
    # Get path to corresponding zip-file
    zip_file_path = os.path.join(download_dir, cluster_id, 'nightlight.zip')
    
    if not os.path.isfile(zip_file_path):
        # Some samples don't have any NL data
        # Return empty array if file is missing
        return []
    
    return get_objective_from_zip(zip_file_path)

def _parse_args() -> argparse.Namespace:
    """Parses arguments."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Create webdataset shards from zips exported from GEE')

    # Paths
    parser.add_argument(
        '--data_dir', default='C:\Users\NDUNGUST\OneDrive - UNHCR\work\TemporalViT',
        help='path to data directory')

    # Data splits
    parser.add_argument(
        '--experiment', type=str, choices=['out-of-area', 'out-of-country', 'out-of-time-span'],
        help='Which experiment to create data for')

    parser.add_argument(
        '--fold', type=str, choices=['0', 'A', 'B', 'C', 'D', 'E'],
        help='Which fold to create data for')

    # Batch size
    parser.add_argument(
        '--batch_size', type=int, default=64,
        help='Batch size')

    # Export objective
    parser.add_argument(
        '--export_objective', choices=['landsat', 'landsat_dates', 'nl', 'nl_years', 'targets', 'target_dates'], default='landsat',
        help='What value to export for each sample')

    # Misc
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Seed for random initialization and shuffling')
    parser.add_argument(
        '--num_workers', type=int, default=8,
        help='Number of workers for multiprocessing. The higher the faster, but the more memory is used.')
    
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    write_dataset(**vars(args))


# python write_dhs_dataset.py --export_objective landsat_dates --fold B
# python write_dhs_dataset.py --export_objective landsat_dates --fold A
# python write_dhs_dataset.py --export_objective landsat_dates --fold C
# python write_dhs_dataset.py --export_objective landsat_dates --fold D
# python write_dhs_dataset.py --export_objective landsat_dates --fold E

# python write_dhs_dataset.py --export_objective nl_years --fold A
# python write_dhs_dataset.py --export_objective nl_years --fold B
# python write_dhs_dataset.py --export_objective nl_years --fold C 
# python write_dhs_dataset.py --export_objective nl_years --fold D
# python write_dhs_dataset.py --export_objective nl_years --fold E
