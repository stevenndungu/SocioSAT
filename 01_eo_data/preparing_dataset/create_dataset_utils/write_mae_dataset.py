import os
import io
import zipfile
import argparse
import pandas as pd
import numpy as np
import rasterio as rio
import multiprocessing as mp
from rasterio import MemoryFile
from typing import Tuple, Iterable
from time import time
from einops import rearrange
from mmap_ninja.ragged import RaggedMmap
from utils import get_img_series_from_landsat_zip, get_date_series_from_landsat_zip, get_collection_series_from_zip

MS_BANDS = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']

def write_dataset(
    data_dir: str,
    export_objective: str,
    batch_size: int,
    train_or_val: str,
    seed: int,
    num_workers: int) -> None:
    
    # Read data about samples
    df = pd.read_csv(os.path.join(data_dir, 'exported_sample_locs.csv'))
    df = df.sample(frac=1.0, random_state=seed)

    # Drop samples that failed to export (due to no good images)
    df = df[df['landsat']]

    # Split into train and val/test if necessary
    if train_or_val == 'train':
        df = df.iloc[:int(0.8 * len(df))]
    elif train_or_val == 'val':
        df = df.iloc[int(0.8 * len(df)):]
    
    # Set up paths
    download_dir = os.path.join(data_dir, 'mae_images')
    dest_dir = os.path.join(data_dir, 'mae_dataset', train_or_val, export_objective)
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
    
    start = time()

    # Write MMap dataset
    RaggedMmap.from_generator(
        out_dir=dest_dir,
        sample_generator=samples_generator(df, export_objective, download_dir, num_workers),
        batch_size=batch_size,
        verbose=True
    )

    print(f'Processed {len(df)} samples in {time() - start} seconds')
            
def samples_generator(df, export_objective, download_dir, num_workers):
    
    # Set export function
    if export_objective == 'imgs':
        get_objective_from_zip = get_img_series_from_landsat_zip
    elif export_objective == 'dates':
        get_objective_from_zip = get_date_series_from_landsat_zip
    elif export_objective == 'collections':
        get_objective_from_zip = get_collection_series_from_zip
    else:
        raise ValueError("export_objective needs to be 'imgs', 'dates' or 'collections'")
    
    # Iterate over all rows and turn them into samples
    # Yield samples as they are processed
    with mp.Pool(num_workers) as pool:
        yield from pool.imap(process_row, ((j, row, get_objective_from_zip, download_dir) for j, row in df.iterrows()))

def process_row(args):
    j, row, get_objective_from_zip, download_dir = args
    # Get path to corresponding zip-file
    sample_id = str(j)
    zip_file_path = os.path.join(download_dir, sample_id, 'landsat.zip')
    return get_objective_from_zip(zip_file_path)    

def _parse_args() -> argparse.Namespace:
    """Parses arguments."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Create webdataset shards from zips exported from GEE')

    # Paths
    parser.add_argument(
        '--data_dir', default='/data',
        help='path to data directory')

    # Data splits
    parser.add_argument(
        '--train_or_val', type=str, default='train',
        help='Whether to create shards for train or val/test data')

    # Batch size
    parser.add_argument(
        '--batch_size', type=int, default=64,
        help='Batch size')

    # Export objective
    parser.add_argument(
        '--export_objective', choices=['imgs', 'dates', 'collections'], default='imgs',
        help='What value to export for each sample. NOTE: only \'imgs\' and \'dates\' were used in this project')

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
