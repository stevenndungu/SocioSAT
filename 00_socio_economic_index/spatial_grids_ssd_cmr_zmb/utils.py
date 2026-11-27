import geopandas as gpd
import pandas as pd
from shapely.geometry import box
from typing import Dict, Tuple, Callable, Optional
from pathlib import Path
import random
import uuid
import logging
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Check if pyarrow is available for Parquet support
try:
    import pyarrow  # noqa: F401
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False
    logger.warning("pyarrow not installed — Parquet disabled, falling back to CSV. "
                    "Install with: conda install pyarrow   OR   pip install pyarrow")

seed = 42


def load_or_create_geodata(
    gpkg_path: Path,
    shp_path: Optional[Path] = None,
    create_func: Callable[[], gpd.GeoDataFrame] = None,
    force_recreate: bool = False
) -> gpd.GeoDataFrame:
    """
    Load cached geodata if it exists, otherwise create and save it.
    Prioritizes GeoPackage format (preserves column names).

    Args:
        gpkg_path: Path to GeoPackage file (preferred format)
        shp_path: Path to Shapefile (legacy fallback, optional)
        create_func: Function that creates the GeoDataFrame when cache doesn't exist
        force_recreate: If True, regenerate even if cache exists

    Returns:
        GeoDataFrame loaded from cache or newly created

    Example:
        >>> def create_data():
        ...     return augment_grids_with_observations(grids, obs, grid_size=2)
        >>> gdf = load_or_create_geodata(
        ...     gpkg_path=Path('data/grids_A.gpkg'),
        ...     create_func=create_data,
        ...     force_recreate=False
        ... )
    """
    gpkg_path = Path(gpkg_path)

    if not force_recreate and gpkg_path.exists():
        logger.info(f"Loading cached data from: {gpkg_path.name}")
        return gpd.read_file(gpkg_path)

    if shp_path is not None:
        shp_path = Path(shp_path)
        if not force_recreate and shp_path.exists():
            logger.info(f"Loading legacy shapefile from: {shp_path.name}")
            gdf = gpd.read_file(shp_path)
            # Save as GeoPackage - avoids column name truncation
            gdf.to_file(gpkg_path, driver='GPKG')
            logger.info(f"Converted to GeoPackage for future use: {gpkg_path.name}")
            return gdf

    if create_func is None:
        raise ValueError("No cached data found and no create_func provided")

    logger.info(f"Creating new geodata (no cache found or force_recreate=True)")
    gdf = create_func()

    # Ensure parent directory exists
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    # Save as GeoPackage (preserves full column names)
    gdf.to_file(gpkg_path, driver='GPKG')
    logger.info(f"Saved to: {gpkg_path.name}")

    return gdf


def save_dataframe(
    df: pd.DataFrame,
    output_path: Path,
    use_parquet: bool = True
) -> Path:
    """
    Save a DataFrame to Parquet (preferred) or CSV format.
    Falls back to CSV automatically if pyarrow is not installed.

    Args:
        df: DataFrame to save
        output_path: Path for output file (extension will be adjusted)
        use_parquet: If True and pyarrow available, save as Parquet; otherwise CSV

    Returns:
        Path to the saved file
    """
    output_path = Path(output_path)

    if use_parquet and HAS_PYARROW:
        parquet_path = output_path.with_suffix('.parquet')
        df.to_parquet(parquet_path, index=False)
        logger.info(f"Saved DataFrame to: {parquet_path.name}")
        return parquet_path
    else:
        if use_parquet and not HAS_PYARROW:
            logger.info("pyarrow not available, saving as CSV instead")
        csv_path = output_path.with_suffix('.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved DataFrame to: {csv_path.name}")
        return csv_path


def load_dataframe(
    file_path: Path,
    prefer_parquet: bool = True
) -> pd.DataFrame:
    """
    Load a DataFrame from Parquet or CSV, with automatic format detection.
    Falls back between formats based on availability (both file and library).

    Args:
        file_path: Path to file (can be without extension)
        prefer_parquet: If True and pyarrow available, try Parquet first

    Returns:
        Loaded DataFrame
    """
    file_path = Path(file_path)
    parquet_path = file_path.with_suffix('.parquet')
    csv_path = file_path.with_suffix('.csv')

    if prefer_parquet and HAS_PYARROW:
        if parquet_path.exists():
            logger.info(f"Loading DataFrame from: {parquet_path.name}")
            return pd.read_parquet(parquet_path)
        elif csv_path.exists():
            logger.info(f"Loading DataFrame from: {csv_path.name}")
            return pd.read_csv(csv_path)
    else:
        if csv_path.exists():
            logger.info(f"Loading DataFrame from: {csv_path.name}")
            return pd.read_csv(csv_path)
        elif HAS_PYARROW and parquet_path.exists():
            logger.info(f"Loading DataFrame from: {parquet_path.name}")
            return pd.read_parquet(parquet_path)

    raise FileNotFoundError(f"No Parquet or CSV file found at: {file_path}")

def split_regions_by_counts_balanced(
    region_counts: Dict[str, int],
    ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    labels: Tuple[str, str, str] = ("train", "valid", "test"),
    seed: int = seed,
    overshoot_tol: float = 0.10,  # allow up to 10% overshoot per bucket if needed
) -> Dict[str, str]:
    """
    Assign whole regions to train/valid/test so bucket totals ≈ target ratios.
    Strategy: sort regions by count (desc) and repeatedly place each region
    into the bucket with the largest remaining need (target - current).
    Buckets that have reached target*(1+overshoot_tol) are deprioritized.
    Guarantees: every label appears at least once (post-fix if needed).
    """
    assert len(ratios) == len(labels) == 3 and abs(sum(ratios)-1) < 1e-6
    rng = random.Random(seed)

    items = list(region_counts.items())
    # deterministic tie-breaking
    rng.shuffle(items)
    items.sort(key=lambda kv: kv[1], reverse=True)

    total = sum(region_counts.values())
    t0 = round(total * ratios[0])
    t1 = round(total * ratios[1])
    targets = [t0, t1, total - t0 - t1]
    caps = [int(targets[i] * (1 + overshoot_tol)) for i in range(3)]

    sums = [0, 0, 0]
    assignment: Dict[str, str] = {}

    for region, cnt in items:
        # compute remaining need; if over cap, treat need as very small to avoid picking it
        needs = []
        for i in range(3):
            over_cap = sums[i] >= caps[i]
            need = targets[i] - sums[i]
            needs.append((-1e12 if over_cap else need, i))
        # pick bucket with largest (most positive) remaining need; ties broken by index
        _, best = max(needs, key=lambda x: (x[0], -x[1]))
        sums[best] += cnt
        assignment[region] = labels[best]

    # --- Guarantee each label appears at least once (rare edge case) ---
    used = {assignment[r] for r in assignment}
    missing = [lbl for lbl in labels if lbl not in used]
    if missing:
        # move the smallest regions from the biggest bucket into missing buckets
        # find bucket with largest sum
        biggest_idx = max(range(3), key=lambda i: sums[i])
        biggest_lbl = labels[biggest_idx]
        # candidates to move: regions currently in biggest bucket, sorted by count asc
        cand = sorted([r for r, lbl in assignment.items() if lbl == biggest_lbl],
                      key=lambda r: region_counts[r])
        for m in missing:
            if not cand:
                break
            r = cand.pop(0)
            # update sums and assignment
            sums[biggest_idx] -= region_counts[r]
            assignment[r] = m
            sums[labels.index(m)] += region_counts[r]

    return assignment


def summarize_split(region_counts: Dict[str, int], assignment: Dict[str, str],
                    labels: Tuple[str, str, str] = ("train","valid","test")):
    out = {lbl: {"count": 0, "regions": []} for lbl in labels}
    for region, lbl in assignment.items():
        out[lbl]["count"] += region_counts[region]
        out[lbl]["regions"].append(region)
    for lbl in out:
        out[lbl]["regions"].sort()
    out["TOTAL"] = sum(region_counts.values())
    return out




def load_vector_data(file_path: str, aoi: gpd.GeoDataFrame, columns: list = None) -> gpd.GeoDataFrame:
    """
    Load and filter vector data within AOI.
    
    Parameters:
    -----------
    file_path : str
        Path to shapefile
    aoi : GeoDataFrame
        Area of interest
    columns : list, optional
        Columns to select
        
    Returns:
    --------
    GeoDataFrame
        Filtered vector data
    """
    gdf = gpd.read_file(file_path)
    if columns:
        gdf = gdf[columns]
    gdf = gdf.to_crs(aoi.crs)
    return gpd.sjoin(gdf, aoi, how='inner', predicate='intersects')[columns or gdf.columns].reset_index(drop=True)


def load_aoi(aoi_shapefile: str) -> gpd.GeoDataFrame:
    """
    Load and filter AOI shapefile.
    
    Returns:
    --------
    GeoDataFrame
        Filtered AOI data
    """
    gdf = gpd.read_file(aoi_shapefile)
    # if aoi_provided:
    #     gdf[gdf['NAME_3'] == aoi_name][['GID_0', 'NAME_1', 'NAME_2', 'NAME_3', 'geometry']]

    return gdf



def filter_grids_containing_points(grids: gpd.GeoDataFrame, points: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Filter grids to keep only those that contain points within an area of interest.
    
    Parameters:
    -----------
    grids : GeoDataFrame
        Grid polygons to filter
    points : GeoDataFrame
        Point data to check for containment
    aoi : GeoDataFrame
        Area of interest boundary
        
    Returns:
    --------
    GeoDataFrame
        Filtered grids that contain points within the AOI
    """
    # Ensure consistent CRS
    if grids.crs != aoi.crs:
        grids = grids.to_crs(aoi.crs)
    if points.crs != aoi.crs:
        points = points.to_crs(aoi.crs)
    
    # Filter grids within AOI
    grids_in_aoi = gpd.sjoin(grids, aoi, how='inner', predicate='intersects')
    grids_in_aoi = grids_in_aoi[['id', 'geometry']].drop_duplicates().reset_index(drop=True)
    
    # Filter points within AOI
    points_in_aoi = gpd.sjoin(points, aoi, how='inner', predicate='intersects')
    points_in_aoi = points_in_aoi[['geometry']].drop_duplicates().reset_index(drop=True)
    
    # Find grids that contain points
    grids_with_points = gpd.sjoin(grids_in_aoi, points_in_aoi, how='inner', predicate='contains')
    
    # Get unique grids
    filtered_grids = grids_in_aoi.loc[grids_with_points.index.unique()].copy()
    
    return filtered_grids




def create_grid_from_polygon(polygon, grid_size=3):
    """
    Create a grid of equal squares from a polygon geometry.
    
    Parameters:
    -----------
    polygon : shapely.geometry.Polygon
        Input polygon in EPSG:4326 (WGS84)
    grid_size : int
        Number of divisions per side (e.g., 3 for 3x3 grid = 9 squares)
        
    Returns:
    --------
    GeoDataFrame in EPSG:4326 with grid squares
    """
    # Create GeoDataFrame from polygon
    poly_wgs = gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:4326")
    
    # Get centroid to determine UTM zone
    centroid = polygon.centroid
    lon, lat = centroid.x, centroid.y
    
    # Calculate UTM zone
    zone = int((lon + 180) // 6) + 1
    epsg_utm = (32600 if lat >= 0 else 32700) + zone
    
    # Convert to UTM
    poly_utm = poly_wgs.to_crs(epsg=epsg_utm)
    bounds_utm = poly_utm.geometry.iloc[0].bounds  # (minx, miny, maxx, maxy)
    
    minx, miny, maxx, maxy = bounds_utm
    width = maxx - minx
    height = maxy - miny
    
    cell_width = width / grid_size
    cell_height = height / grid_size
    
    geometries = []
    attributes = []
    
    # Create grid cells
    for i in range(grid_size):
        for j in range(grid_size):
            # Calculate cell boundaries
            x_min = minx + (i * cell_width)
            x_max = x_min + cell_width
            y_min = miny + (j * cell_height)
            y_max = y_min + cell_height
            
            # Create box
            cell = box(x_min, y_min, x_max, y_max)
            geometries.append(cell)
            attributes.append({
                "grid_id": f"{i}_{j}",
                "row": i,
                "col": j,
                "cell_width_km": cell_width / 1000,
                "cell_height_km": cell_height / 1000
            })
    
    # Create GeoDataFrame in UTM
    grid_utm = gpd.GeoDataFrame(attributes, geometry=geometries, crs=f"EPSG:{epsg_utm}")
    
    # Convert back to WGS84
    grid_wgs = grid_utm.to_crs(epsg=4326)
    
    return grid_wgs



def augment_grids_with_observations(aoi_grids_df, obs_dat_df, grid_size):
    """
    Create sub-grids from original grids and spatially join with observations.
    
    Parameters:
    -----------
    aoi_grids_df : GeoDataFrame
        Original grids with 'grid_id' and 'geometry' columns
    observations : GeoDataFrame
        Point observations to join with grids
    grid_size : int
        Size of sub-grid (e.g., 3 for 3x3 grid = 9 cells)
        
    Returns:
    --------
    GeoDataFrame with observations joined to sub-grid cells
    """
    augmented_obs = []

    for idx, row in tqdm(aoi_grids_df.iterrows(), total=len(aoi_grids_df), desc="Augmenting grids"):
        # Create sub-grid for current polygon
        grid = (
            create_grid_from_polygon(row.geometry, grid_size=grid_size)
            .assign(grid_id=row.grid_id)
            [['grid_id', 'geometry']]
        )

        # Iterate through each sub-grid cell
        for sub_idx, sub_row in grid.iterrows():
            # Create single-row GeoDataFrame for this sub-grid cell
            single_grid_cell = gpd.GeoDataFrame([sub_row], crs=grid.crs)

            # Spatial join with observations for this specific cell
            obs_in_grid = gpd.sjoin(
                single_grid_cell,
                obs_dat_df,
                how='inner',
                predicate='intersects'
            )

            # Keep only if there are intersecting observations
            if not obs_in_grid.empty:
                obs_in_grid['grid_cell_id'] = uuid.uuid4().hex
                augmented_obs.append(obs_in_grid)
    
   
    return pd.concat(augmented_obs, ignore_index=True)



# Helper function to create count (percentage) format
def format_count_percentage(series):
    counts = series.value_counts().sort_index()
    percentages = series.value_counts(normalize=True).sort_index() * 100
    
    # Combine count and percentage in the desired format
    formatted = {}
    for group in counts.index:
        count = counts[group]
        pct = percentages[group]
        formatted[group] = f"{count} ({pct:.1f}%)"
    
    return pd.Series(formatted)


def crosstab_with_percentages(df, row_col, col_col, col_order=None, include_total=True):
    """
    Create a crosstab showing counts and column-wise percentages.
    
    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame.
    row_col : str
        Column to use for rows (e.g., 'pop_groups').
    col_col : str
        Column to use for columns (e.g., 'split').
    col_order : list, optional
        Order of columns to display (e.g., ['train', 'valid', 'test']).
    include_total : bool
        Whether to include a 'Original' (total) column.
    
    Returns
    -------
    pd.DataFrame
        Crosstab with counts and percentages in the format "count (xx.x%)".
    """
    # Base crosstab counts
    ct = pd.crosstab(df[row_col], df[col_col])
    
    # Optional column ordering
    if col_order:
        ct = ct.reindex(columns=col_order, fill_value=0)
    
    # Add total column if requested
    if include_total:
        ct['Original'] = ct.sum(axis=1)
        # Move Original to the first column
        cols = ['Original'] + [c for c in ct.columns if c != 'Original']
        ct = ct[cols]
    
    # Calculate column totals
    col_totals = ct.sum(axis=0)
    
    # Format function
    def format_count_percent(x, total):
        pct = (x / total * 100) if total > 0 else 0
        return f"{x} ({pct:.1f}%)"
    
    # Format counts + percentages
    formatted = ct.copy()
    for col in ct.columns:
        formatted[col] = [format_count_percent(x, col_totals[col]) for x in ct[col]]
    
    return formatted


def process_fold(
    fold_name: str,
    df_fold: gpd.GeoDataFrame,
    orig_grids: gpd.GeoDataFrame,
    ssd_aoi_grids: gpd.GeoDataFrame,
    base_data_path: Path,
    num_grids: int,
    threshold: int,
    key_variables: list,
    version: str,
    force_recreate: bool = False
) -> dict:
    """
    Process a single cross-validation fold: augment grids, filter, and save outputs.

    Args:
        fold_name: Name of the fold (e.g., 'A', 'B', 'C', 'D')
        df_fold: GeoDataFrame of observations for this fold
        orig_grids: Original grids for this fold (before augmentation)
        ssd_aoi_grids: All AOI grids for spatial operations
        base_data_path: Base path for data storage
        num_grids: Grid size for augmentation
        threshold: Minimum observations per grid to include
        key_variables: List of columns to keep in output
        version: Version string for output files
        force_recreate: If True, regenerate even if cache exists

    Returns:
        Dictionary with summary statistics and output paths
    """
    logger.info(f"Processing fold {fold_name}...")

    # Setup output directory
    output_dir = Path(base_data_path / f'fds_obs_in_ssd_aoi_grids_fold_{fold_name}_{version}')
    output_dir.mkdir(exist_ok=True)

    # GeoPackage path (preferred format)
    geopackage_path = output_dir / f'augmented_grids_{fold_name}.gpkg'
    # Legacy shapefile path (fallback)
    shapefile_path = output_dir / f'fds_obs_in_ssd_aoi_grids_size_{num_grids}_fld_all_pops_{fold_name}_02032026_contains.shp'

    # Define creation function
    def create_augmented_grids():
        return augment_grids_with_observations(ssd_aoi_grids, df_fold, grid_size=num_grids)

    # Load or create augmented grids
    augmented_grids = load_or_create_geodata(
        gpkg_path=geopackage_path,
        shp_path=shapefile_path,
        create_func=create_augmented_grids,
        force_recreate=force_recreate
    )

    # Filter to key variables (handle missing columns gracefully)
    available_vars = [v for v in key_variables if v in augmented_grids.columns]
    augmented_grids = augmented_grids[available_vars]

    # Combine original and augmented grids
    combined_grids = pd.concat([orig_grids, augmented_grids], ignore_index=True)

    # Save combined data using Parquet
    save_dataframe(combined_grids, output_dir / f'ssd_aug_grids_{fold_name}_{version}', use_parquet=True)
    save_dataframe(orig_grids, output_dir / f'ssd_orig_grids_{fold_name}_{version}', use_parquet=True)

    # Filter grids with observations below threshold
    df_distrib = augmented_grids.geometry.value_counts()
    df_distrib = df_distrib.to_frame().reset_index().query('count >= @threshold').copy()
    df_aug_filtered = pd.merge(df_distrib, augmented_grids, on='geometry', how='left')
    combined_filtered = pd.concat([orig_grids, df_aug_filtered], ignore_index=True)

    # Save filtered data
    save_dataframe(
        combined_filtered,
        output_dir / f'ssd_aug_grids_{fold_name}_thresh{threshold}_{version}',
        use_parquet=True
    )

    # Summary statistics
    summary = {
        'fold': fold_name,
        'original_grids': len(orig_grids.geometry.unique()),
        'augmented_grids': len(augmented_grids.geometry.unique()),
        'augmented_filtered': len(df_aug_filtered.geometry.unique()),
        'combined_grids': len(combined_grids.geometry.unique()),
        'combined_filtered': len(combined_filtered.geometry.unique()),
        'output_dir': str(output_dir),
    }

    logger.info(f"Fold {fold_name} complete: {summary['combined_grids']} total grids")

    return {
        'summary': summary,
        'augmented_grids': augmented_grids,
        'combined_grids': combined_grids,
        'combined_filtered': combined_filtered,
        'output_dir': output_dir
    }


def process_all_folds(
    fold_config: dict,
    df_data: gpd.GeoDataFrame,
    orig_grids_dict: dict,
    ssd_aoi_grids: gpd.GeoDataFrame,
    base_data_path: Path,
    num_grids: int,
    threshold: int,
    key_variables: list,
    version: str,
    force_recreate: bool = False
) -> dict:
    """
    Process all cross-validation folds in a loop.

    Args:
        fold_config: Dictionary mapping fold names to region lists
        df_data: GeoDataFrame with all observations (must have 'NAME_3' column)
        orig_grids_dict: Dictionary mapping fold names to original grids GeoDataFrames
        ssd_aoi_grids: All AOI grids for spatial operations
        base_data_path: Base path for data storage
        num_grids: Grid size for augmentation
        threshold: Minimum observations per grid to include
        key_variables: List of columns to keep in output
        version: Version string for output files
        force_recreate: If True, regenerate even if cache exists

    Returns:
        Dictionary with results for each fold
    """
    results = {}
    summaries = []

    for fold_name, config in fold_config.items():
        regions = config['regions']
        df_fold = df_data[df_data['NAME_3'].isin(regions)].copy()

        if 'index_right' in df_fold.columns:
            df_fold = df_fold.drop(columns='index_right')

        orig_grids = orig_grids_dict.get(fold_name)
        if orig_grids is None:
            logger.warning(f"No original grids found for fold {fold_name}, skipping")
            continue

        result = process_fold(
            fold_name=fold_name,
            df_fold=df_fold,
            orig_grids=orig_grids,
            ssd_aoi_grids=ssd_aoi_grids,
            base_data_path=base_data_path,
            num_grids=num_grids,
            threshold=threshold,
            key_variables=key_variables,
            version=version,
            force_recreate=force_recreate
        )

        results[fold_name] = result
        summaries.append(result['summary'])

    # Create summary DataFrame
    summary_df = pd.DataFrame(summaries)
    logger.info(f"All folds processed. Total folds: {len(results)}")

    return {
        'results': results,
        'summary': summary_df
    }
