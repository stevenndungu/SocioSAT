# helper_utils.py
# Infrastructure for parsing configs, generating hyperparameter grids, and logging losses to CSV.
import os
import itertools
import pandas as pd
from configparser import ConfigParser

def parse_config(config_path: str) -> ConfigParser:
    """Loads and parses the configuration file."""
    config = ConfigParser()
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    config.read(config_path)
    return config

def generate_hparam_combinations(config: ConfigParser) -> list[dict]:
    """Generates a list of hyperparameter combinations from the config file."""
    grid = config['hyperparameter_grid']
    
    # Parse comma-separated strings into lists of the correct type.
    # Note: 'tau' and 'lr_head' is now removed since we are using a unified learning rate and SQR handles tau dynamically.
    # Simultaneous Quantile Regression (SQR) handles tau dynamically.
    # Unified learning rate (lr_temporal) is now used for the entire architecture.
    param_lists = {
        'batch_size': [int(v) for v in grid['batch_sizes'].split(',')],
        'lr_temporal': [float(v) for v in grid['learning_rates_temporal'].split(',')],
        'lr_head': [float(v) for v in grid.get('learning_rates_head', '1e-4').split(',')],
        'max_epochs': [int(v) for v in grid['max_epochs'].split(',')],
        'patience': [int(v) for v in grid['early_stop_patience'].split(',')],
        'num_freeze': [int(v) for v in grid['num_layers_to_freeze'].split(',')],
        'gradient_clip_val': [float(v) for v in grid['gradient_clip_val'].split(',')],
        'dropout_rate': [float(v) for v in grid['dropout_rate'].split(',')],
        'scheduler_patience': [int(v) for v in grid.get('scheduler_patience', '5').split(',')],
        # Use .get() with a default for weight_decay so old config.ini files don't crash the script
        'weight_decay': [float(v) for v in grid.get('weight_decay', '1e-2').split(',')]
    }

    # Generate all combinations using itertools.product
    keys, values = zip(*param_lists.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    # Add a unique run ID to each combination
    for i, combo in enumerate(combinations):
        combo['run_id'] = f'run_{i+1:03d}'
        
    print(f"Generated {len(combinations)} hyperparameter combinations for the grid search.")
    return combinations

def initialize_results_df(file_path: str) -> pd.DataFrame:
    """Loads an existing results CSV or creates a new DataFrame if it doesn't exist."""
    if os.path.exists(file_path):
        print(f"Loading existing results from {file_path}")
        return pd.read_csv(file_path)
    else:
        print(f"Creating new results DataFrame at {file_path}")
        
        columns = [
            'run_id', 'experiment', 'train_folds', 'val_folds', 'test_folds', 
            'batch_size', 'learning_rate_temporal', 'learning_rate_head', 'weight_decay',  
            'max_epochs', 'early_stop_patience', 'num_layers_to_freeze', 
            'scheduler_patience', 'dropout_rate', 'MAE', 'MSE', 'RMSE', 
            'R-squared', 'Corr', 'best_model_path'
        ]
        return pd.DataFrame(columns=columns).sort_values(by='R-squared', ascending=False)