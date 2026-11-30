# python socio_sat_sqr_debias.py --config config.ini
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import gc
import sys
import argparse
import pandas as pd
import numpy as np # Added for SQR handling
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
#  Local Imports 
from data.fds import FdsDataModule
from data.fds_inf import FdsDataModule as FdsDataModuleInf
from finetune_model_setup import configure_model_for_finetuning
from evaluation import get_ground_truth, denormalize, calculate_metrics, save_loss_curves, save_regression_plots, save_sqr_uncertainty_plots#, save_debiasing_comparison_plot, prepare_calibration_data, apply_debiasers
from helper_utils import parse_config, generate_hparam_combinations, initialize_results_df
from callbacks import LossCSVLogger
#from unshrink import TweedieDebiaser, LccDebiaser

model_date = "10252026"   

#  Initial Setup 
# By setting workers=True in seed_everything(), Lightning derives unique seeds across all dataloader workers and processes for torch,
#  numpy and stdlib random number generators. When turned on, it ensures that e.g. data augmentations are not repeated across workers.
torch.set_float32_matmul_precision('medium')
pl.seed_everything(42, workers=True) 
sys.setrecursionlimit(100000)

def main(config_path: str):
    """
    Main function to run the hyperparameter tuning experiment.
    """
    # Load Configuration
    config = parse_config(config_path)
    paths = config['paths']
    data_cfg = config['data']
    train_cfg = config['training_settings']
    global model_date
    model_date = train_cfg.get('run_date', model_date)
    
    # Create necessary directories
    os.makedirs(paths['log_dir'], exist_ok=True)
    os.makedirs(paths['results_dir'], exist_ok=True)
    os.makedirs(f"{paths['results_dir']}/plots", exist_ok=True)
    os.makedirs(f"{paths['results_dir']}/loss_curves", exist_ok=True)
    os.makedirs(f"{paths['results_dir']}/performance", exist_ok=True)

    #   Setup Hyperparameter Grid and Results Tracking
    hparam_combinations = generate_hparam_combinations(config)
    results_path_train = os.path.join(paths['results_dir'], 'performance', f'hyperparam_results_train_allpops_{model_date}.csv')
    results_path_valid = os.path.join(paths['results_dir'], 'performance', f'hyperparam_results_valid_allpops_{model_date}.csv')
    results_path_test = os.path.join(paths['results_dir'], 'performance', f'hyperparam_results_test_allpops_{model_date}.csv')
    results_df_train = initialize_results_df(results_path_train)
    results_df_valid = initialize_results_df(results_path_valid)
    results_df_test = initialize_results_df(results_path_test)

    #   Filter out completed runs 
    executed_run_ids = set()
    # Create a set of run_ids that are already in the results CSV
    if 'run_id' in results_df_valid.columns:
        executed_run_ids = set(results_df_valid['run_id'].astype(str))
    
    if executed_run_ids:
        print(f"Found {len(executed_run_ids)} completed runs in {results_path_valid}.")
    # Pre-filter the list of combinations to run
    original_run_count = len(hparam_combinations)
    
    #  Using your filter logic 
    hparam_combinations = [
        h for h in hparam_combinations 
        if (str(h['run_id']) + '_all_pops') not in executed_run_ids
    ]
    
    new_run_count = len(hparam_combinations)
    skipped_count = original_run_count - new_run_count
    
    if skipped_count > 0:
        print(f"Skipping {skipped_count} already completed runs.")
    print(f"Starting {new_run_count} new runs...")
    

    mean, std = float(data_cfg['mean']), float(data_cfg['std']) 
    
    # 3. Iterate Over *Remaining* Hyperparameter Combinations
    for hparams in hparam_combinations:
        #   Consistent run_id 
        run_id = str(hparams['run_id']) + '_all_pops'
        # Seed every run, so each run is reproducible on its own (before, the seed was set
        # once, and a run's random state depended on all runs executed before it).
        pl.seed_everything(42, workers=True)
        
        print(f"\n{'='*50}\n Starting Run: {run_id} | Hyperparameters: {hparams}\n{'='*50}")

        #  Data Module 
        #   Pass the explicit fold lists 
        # The config file stores lists as comma-separated strings (e.g., "A, B, C").
        # We need to split them into actual Python lists (e.g., ['A', 'B', 'C']).
        try:
            train_folds_list = [f.strip() for f in train_cfg['train_folds'].split(',')]
            val_folds_list = [f.strip() for f in train_cfg['val_folds'].split(',')]
            test_folds_list = [f.strip() for f in train_cfg['test_folds'].split(',')]
        except KeyError as e:
            print(f"Error: Missing fold configuration in config.ini [training_settings].")
            print(f"Please ensure 'train_folds', 'val_folds', and 'test_folds' are set.")
            raise e

        datamodule = FdsDataModule(
            dataset_dir=paths['dataset_path'],
            batch_size=hparams['batch_size'],
            num_workers=int(data_cfg['num_workers']),
            train_folds=train_folds_list,
            val_folds=val_folds_list,
            test_folds=test_folds_list,
            target_mean=mean, target_std=std   # IWI normalisation
        )

        datamodule.setup(stage='fit') # Sets up train/val datasets
        n_train, n_val = len(datamodule.train_dataset), len(datamodule.val_dataset)
        print(f"--> Samples: train {n_train} ({train_folds_list}), validation {n_val} ({val_folds_list})")
        if n_train < 4 * hparams['batch_size']:
            print(f"WARNING: only {n_train} training samples ({-(-n_train // hparams['batch_size'])} batches per epoch). "
                  f"Check the fold folders written by the dataset notebook.")
        
        #  Model Configuration 
        #  Updated call signature to match finetune_model_setup.py
        model = configure_model_for_finetuning(
            checkpoint_path=paths['checkpoint_path'],
            lr_temporal=hparams['lr_temporal'], # Unified LR
            num_layers_to_freeze=hparams['num_freeze'],
            dropout_rate=hparams['dropout_rate'],  
            scheduler_patience=hparams['scheduler_patience'],
            weight_decay=hparams['weight_decay'],
            lr_head=hparams['lr_head']            # learning rate of the new building head
        )
        
        #  Callbacks & Logger 
        log_path = os.path.join(paths['log_dir'], f"{train_cfg['experiment_name']}_{run_id}")
        tb_logger = TensorBoardLogger(save_dir=paths['log_dir'], name=f"{train_cfg['experiment_name']}_{run_id}", version="")
        
        checkpoint_cb = ModelCheckpoint(
            monitor='val_loss', mode='min', save_top_k=1,
            dirpath=os.path.join(log_path, 'checkpoints'),
            filename='best-model-{epoch:02d}-{val_loss:.4f}'+ f'-{model_date}'
        )
        early_stop_cb = EarlyStopping(monitor='val_loss', patience=hparams['patience'], mode='min')
        loss_csv_cb = LossCSVLogger(csv_path=os.path.join(f"{paths['results_dir']}/loss_curves", f'loss_history_{run_id}_{model_date}.csv'))

        #  Trainer 
        trainer = pl.Trainer(
            accelerator=train_cfg['accelerator'],
            devices=train_cfg['devices'],
            strategy=train_cfg['strategy'],
            max_epochs=hparams['max_epochs'],
            logger=tb_logger,
            callbacks=[checkpoint_cb, early_stop_cb, loss_csv_cb, LearningRateMonitor(logging_interval='step')],
            gradient_clip_val=float(hparams['gradient_clip_val']),
            enable_progress_bar=train_cfg.getboolean('enable_progress_bar', False)
        )
        
        #  Training & Prediction 
        trainer.fit(model, datamodule=datamodule)
        
        # Load best model for prediction
        best_model_path = checkpoint_cb.best_model_path
        if best_model_path is None or not os.path.exists(best_model_path):
             print(f" Warning: No best model path found for {run_id}. Using last model state.")
        else:
             print(f"Loading best model from: {best_model_path}")
             # 
             model = type(model).load_from_checkpoint(best_model_path, dropout_rate=hparams['dropout_rate'], strict=True) 

        # UPDATED FOR SQR 
        # Extract ground truth
        # Training metrics on the training folds in fixed order without augmentation
        # (train_eval_*). The shuffled, augmented train_dataloader is used for fitting only.
        train_gt = denormalize(get_ground_truth(datamodule.train_eval_dataset), mean, std)
        val_gt = denormalize(get_ground_truth(datamodule.val_dataset), mean, std)
        
        # Predict loops now return shape (Batch, 3) because of SQR [tau=0.1, 0.5, 0.9]
        train_preds_all = torch.cat(trainer.predict(model, datamodule.train_eval_dataloader())).numpy()
        val_preds_all = torch.cat(trainer.predict(model, datamodule.val_dataloader())).numpy()

        # Setup predict stage for test set 
        datamodule.setup(stage='predict') # Sets up test/predict dataset
        test_preds_all = torch.cat(trainer.predict(model, datamodule.predict_dataloader())).numpy()
        test_gt = denormalize(get_ground_truth(datamodule.predict_dataset), mean, std)
        print(f"--> Samples: test {len(test_gt)} ({test_folds_list})")   

        #  Extract and Denormalize SQR Components 
        # We extract Index 1 (tau=0.5) for standard point-estimate tracking
        train_preds_median = denormalize(train_preds_all[:, 1], mean, std)

        val_preds_lower = denormalize(val_preds_all[:, 0], mean, std)
        val_preds_median = denormalize(val_preds_all[:, 1], mean, std)
        val_preds_upper = denormalize(val_preds_all[:, 2], mean, std)
        val_uncertainty = val_preds_upper - val_preds_lower
        
        test_preds_lower = denormalize(test_preds_all[:, 0], mean, std)
        test_preds_median = denormalize(test_preds_all[:, 1], mean, std)
        test_preds_upper = denormalize(test_preds_all[:, 2], mean, std)

        # Calculate Aleatoric Uncertainty for the Test Set (80% Prediction Interval Width)
        test_uncertainty = test_preds_upper - test_preds_lower

        
        # Unshrink / Debiasing Phase 
        # print("Applying post-hoc debiasing corrections...")
        
        # 1. Fit the debiasers strictly on the Training Set predictions vs Ground Truth
        # lcc = LccDebiaser().fit(train_preds_median, train_gt)
        # tweedie = TweedieDebiaser().fit(train_preds_median, train_gt)

        df_val = pd.DataFrame({"predictions": val_preds_median, "ground_truth": val_gt})
        df_test =  pd.DataFrame({"predictions": test_preds_median, 'ground_truth': test_gt})
        #df_cal, size_before, size_after = prepare_calibration_data(df_val, filt_num=10)
        #df_test = apply_debiasers(df_cal, df_test)
        
                
        # # 2. Apply the corrections to the Validation Set
        # val_preds_lcc = lcc.debiased_predictions(val_preds_median)
        # val_preds_tweedie = tweedie.debiased_predictions(val_preds_median)
        
        # 3. Apply the corrections to the Test Set
        #test_preds_lcc = lcc.debiased_predictions(test_preds_median)
        #test_preds_tweedie = tweedie.debiased_predictions(test_preds_median)
        #--
        
        #  Evaluation 
        # Evaluate standard performance strictly against the median estimate
        train_metrics = calculate_metrics(train_gt, train_preds_median)
        val_metrics = calculate_metrics(val_gt, val_preds_median)
        test_metrics = calculate_metrics(test_gt, test_preds_median)
    
        #  Logging Results 
        
        base_results = {
            'run_id': run_id, 'experiment': train_cfg['experiment_name'], 
            'train_folds': train_cfg['train_folds'],
            'val_folds': train_cfg['val_folds'],
            'test_folds': train_cfg['test_folds'],
            'batch_size': hparams['batch_size'],
            'learning_rate_temporal': hparams['lr_temporal'], 
            'learning_rate_head': hparams['lr_head'],   
            'weight_decay': hparams['weight_decay'], 
            'max_epochs': hparams['max_epochs'], 
            'early_stop_patience': hparams['patience'],
            'num_layers_to_freeze': hparams['num_freeze'], 
            'dropout_rate': hparams['dropout_rate'],
            'scheduler_patience': hparams['scheduler_patience'],
            'best_model_path': best_model_path
        }
        
        results_df_train.loc[len(results_df_train)] = {**base_results, **train_metrics}
        results_df_valid.loc[len(results_df_valid)] = {**base_results, **val_metrics}
        results_df_test.loc[len(results_df_test)] = {**base_results, **test_metrics}
        
        results_df_train.to_csv(results_path_train, index=False)
        results_df_valid.to_csv(results_path_valid, index=False)
        results_df_test.to_csv(results_path_test, index=False)
        
        #  Plotting 
        # Use the median predictions for the standard regression plots
        df_train_plot = pd.DataFrame({'ground_truth': train_gt, 'predictions': train_preds_median})
        df_valid_plot = pd.DataFrame({'ground_truth': val_gt, 'predictions': val_preds_median})
        print(f"Train Metrics for {run_id}: {train_metrics}")
        print(f"Validation Metrics for {run_id}: {val_metrics}")
        print(f"Test Metrics for {run_id}: {test_metrics}")
        
        # For the test set, we now also export the full uncertainty bounds so you have them saved!

        df_valid_plot = pd.DataFrame({
            'ground_truth': val_gt, 
            'pred_lower_0.1': val_preds_lower,
            'predictions': val_preds_median, 
            'pred_upper_0.9': val_preds_upper,
            'aleatoric_uncertainty': val_uncertainty,
            #'pred_lcc': val_preds_lcc,
            #'pred_tweedie': val_preds_tweedie
        })

        df_test_plot = pd.DataFrame({
            'ground_truth': test_gt, 
            'pred_lower_0.1': test_preds_lower,
            'predictions': test_preds_median, 
            'pred_upper_0.9': test_preds_upper,
            'aleatoric_uncertainty': test_uncertainty,
            #'pred_lcc': test_preds_lcc,
            #'tweedie_corr': df_test["tweedie_corr"]
        })
        
        
        plot_path = os.path.join(f"{paths['results_dir']}/plots", f'plot_{run_id}_{model_date}.png')
        df_train_plot.to_csv(f"{paths['results_dir']}/plots/train_data_{run_id}_{model_date}.csv", index=False)
        df_valid_plot.to_csv(f"{paths['results_dir']}/plots/val_data_{run_id}_{model_date}.csv", index=False)
        df_test_plot.to_csv(f"{paths['results_dir']}/plots/test_data_{run_id}_{model_date}.csv", index=False)
        
        save_regression_plots(df_train_plot, df_valid_plot, df_test_plot, plot_path)

        val_uncertainty_plot_path = os.path.join(f"{paths['results_dir']}/plots", f'sqr_uncertainty_val_{run_id}_{model_date}.png')
        #save_sqr_uncertainty_plots(df_valid_plot, val_uncertainty_plot_path)

        test_uncertainty_plot_path = os.path.join(f"{paths['results_dir']}/plots", f'sqr_uncertainty_test_{run_id}_{model_date}.png')
        #save_sqr_uncertainty_plots(df_test_plot, test_uncertainty_plot_path)

        #debias_plot_path = os.path.join(f"{paths['results_dir']}/plots", f'debias_comparison_{run_id}_{model_date}.png')
        #save_debiasing_comparison_plot(df_test_plot, debias_plot_path)
        
        loss_csv_path = os.path.join(f"{paths['results_dir']}/loss_curves", f'loss_history_{run_id}_{model_date}.csv')
        loss_plot_path = os.path.join(paths['results_dir'], 'loss_curves', f'loss_plot_{run_id}_{model_date}.png') 
        save_loss_curves(loss_csv_path=loss_csv_path, output_path=loss_plot_path)

        #  Cleanup 
        del model, trainer, datamodule
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n All {new_run_count} new hyperparameter runs completed successfully!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run a fine-tuning experiment with hyperparameter search.")
    parser.add_argument(
        '--config',
        type=str,
        default='config.ini',
        help='Path to the configuration file.'
    )
    args = parser.parse_args()
    main(args.config)