# evaluation.py
# Utilities for calculating metrics (MAE, RMSE, R², Pearson Corr) and generating regression/loss plots.
import os
import torch
import pandas as pd
import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from unshrink import TweedieDebiaser, LccDebiaser
# Constants
UNHCR_PALETTE = {
    "blue": "#0072BC",
    "dark_blue": "#003A63",
    "grey": "#6D6E71",
    "light_grey": "#D9D9D6",
    "orange": "#F7941D"
}

# Function to get ground-truth IWI values
def get_ground_truth(dataset: torch.utils.data.Dataset) -> np.ndarray:
    targets = []
    for i in range(len(dataset)):
        
        _, _, _, _, _, target = dataset[i]
        targets.append(target[0].numpy())  
   
    return np.array(targets)

def denormalize(data: np.ndarray, Mean: float, Std: float) -> np.ndarray:
    """Denormalizes data using the provided Mean and standard deviation."""
    return (data * Std) + Mean



# def save_regression_plots(df_train: pd.DataFrame, df_valid: pd.DataFrame, df_test: pd.DataFrame, output_path: str):
#     """Generates and saves a side-by-side regression plot for train, validation, and test sets."""
    
#     # Updated to 1 row, 3 columns. Increased width to 24 to maintain aspect ratio.
#     fig, axes = plt.subplots(1, 3, figsize=(24, 6), sharex=True, sharey=True)
    
#     sns.set_theme(style="white")

#     # Train Plot (axes[0])
#     sns.regplot(x='ground_truth', y='predictions', data=df_train,
#                 line_kws={'color': 'red', 'lw': 2}, ax=axes[0])
#     axes[0].set_title('Training Set Performance', fontsize=14, fontweight='bold')
#     axes[0].set_xlabel('Ground Truth', fontsize=12)
#     axes[0].set_ylabel('Predicted', fontsize=12) # Y-label kept for the leftmost plot

#     # Validation Plot (axes[1])
#     sns.regplot(x='ground_truth', y='predictions', data=df_valid,
#                 line_kws={'color': 'red', 'lw': 2}, ax=axes[1])
#     axes[1].set_title('Validation Set Performance', fontsize=14, fontweight='bold')
#     axes[1].set_xlabel('Ground Truth', fontsize=12)
#     axes[1].set_ylabel('') # Remove Y-label as it shares with the first plot

#     # Test Plot (axes[2])
#     sns.regplot(x='ground_truth', y='predictions', data=df_test,
#                 line_kws={'color': 'red', 'lw': 2}, ax=axes[2])
#     axes[2].set_title('Test Set Performance', fontsize=14, fontweight='bold')
#     axes[2].set_xlabel('Ground Truth', fontsize=12)
#     axes[2].set_ylabel('') # Remove Y-label
    
#     # Layout adjustments
#     plt.tight_layout()
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"Plot saved to {output_path}")

def save_regression_plots(df_train: pd.DataFrame, df_valid: pd.DataFrame, df_test: pd.DataFrame, plot_path: str):
    """Generates and saves a side-by-side regression plot for train, validation and test sets."""
    
    # 1. subplots to 1 row, 3 columns
    fig, axes = plt.subplots(1, 3, figsize=(24, 10), sharex=True, sharey=True)
    
    sns.set_theme(style="white")

    #  Train Plot (axes[0]) 
    sns.regplot(x='ground_truth', y='predictions', data=df_train, fit_reg=True, ax=axes[0])
    axes[0].set_title('Training Set Performance', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Ground Truth', fontsize=12)
    axes[0].set_ylabel('Predicted', fontsize=12)

    # Validation Plot (axes[1]) 
    sns.regplot(x='ground_truth', y='predictions', data=df_valid, fit_reg=True, ax=axes[1])
    axes[1].set_title('Validation Set Performance', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Ground Truth', fontsize=12)
    axes[1].set_ylabel('') 

    #  Test Plot (axes[2]) 
    sns.regplot(x='ground_truth', y='predictions', data=df_test, fit_reg=True, ax=axes[2])
    axes[2].set_title('Test Set Performance', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Ground Truth', fontsize=12)
    axes[2].set_ylabel('') 

    #  Add diagonal y=x line to all plots 

    # 2. Determine the global min and max across ALL data (train + valid + test)
    combined_data = pd.concat([
        df_train[['ground_truth', 'predictions']],
        df_valid[['ground_truth', 'predictions']],
        df_test[['ground_truth', 'predictions']]
    ])
    
    min_val = np.min(combined_data.values)
    max_val = np.max(combined_data.values)
    
    # 3. Plot the y=x line on all axes
    for ax in axes:
        ax.plot([min_val, max_val], [min_val, max_val], 
                color='black', linestyle='--', linewidth=1.2, label='Ideal (y=x line)')
        ax.legend() 

    plt.tight_layout() 
    plt.savefig(plot_path)
    plt.close() # Good practice to close the figure to free memory
    print(f"Plot saved to {plot_path}")

def save_loss_curves(loss_csv_path: str, output_path: str):
    """
    Generates and saves a plot of training and validation loss curves from a CSV file.

    Args:
        loss_csv_path (str): Path to the input loss history CSV file.
        output_path (str): Path to save the output plot image.
    """
    if not os.path.exists(loss_csv_path):
        print(f"Warning: Loss history file not found at {loss_csv_path}. Skipping plot generation.")
        return

    # Read the data
    loss_df = pd.read_csv(loss_csv_path)
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="white")
    
    plt.plot(loss_df["epoch"], loss_df["train_loss"], label="Train Loss")
    plt.plot(loss_df["epoch"], loss_df["val_loss"], label="Validation Loss")
    
    plt.title("Training & Validation Loss", fontsize=16, fontweight='bold')
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(False)
    
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save and close the plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Loss curve plot saved to {output_path}")


def save_sqr_uncertainty_plots(df_test: pd.DataFrame, output_path: str):
    """
    Generates a 3-panel plot to visualize Aleatoric Uncertainty from SQR predictions.
    
    Expected columns in df_test:
    - 'ground_truth'
    - 'predictions' (the median, tau=0.5)
    - 'pred_lower_0.1'
    - 'pred_upper_0.9'
    - 'aleatoric_uncertainty' (width of the interval)
    """
    # Create a figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    sns.set_theme(style="whitegrid")

    # -------------------------------------------------------------------------
    # Plot 1: Shaded Prediction Intervals (Sorted by Predicted Wealth)
    # -------------------------------------------------------------------------
    # Sorting makes the interval look like a smooth, readable band
    df_sorted = df_test.sort_values('predictions').reset_index(drop=True)
    
    ax1 = axes[0]
    # Plot the uncertainty band (80% confidence interval)
    ax1.fill_between(df_sorted.index, 
                     df_sorted['pred_lower_0.1'], 
                     df_sorted['pred_upper_0.9'], 
                     color='dodgerblue', alpha=0.3, label='80% Prediction Interval (Aleatoric)')
    
    # Plot the median prediction
    ax1.plot(df_sorted.index, df_sorted['predictions'], color='navy', lw=2, label='Median Prediction (\u03C4=0.5)')
    
    # Scatter the actual ground truth over the top
    ax1.scatter(df_sorted.index, df_sorted['ground_truth'], color='crimson', s=8, alpha=0.6, label='Ground Truth')
    
    ax1.set_title("Prediction Intervals vs. Ground Truth", fontsize=14, fontweight='bold')
    ax1.set_xlabel("Villages (Sorted by Predicted Wealth)", fontsize=12)
    ax1.set_ylabel("Wealth Index (IWI)", fontsize=12)
    ax1.legend(loc='upper left')

    # -------------------------------------------------------------------------
    # Plot 2: Error Bars on a Random Sample (To see individual predictions clearly)
    # -------------------------------------------------------------------------
    ax2 = axes[1]
    # Take a random sample of 50 points to avoid overcrowding, sort by ground truth
    sample_size = min(50, len(df_test))
    df_sample = df_test.sample(sample_size, random_state=42).sort_values('ground_truth').reset_index(drop=True)
    
    # Calculate asymmetric error bar lengths relative to the median
    yerr_lower = df_sample['predictions'] - df_sample['pred_lower_0.1']
    yerr_upper = df_sample['pred_upper_0.9'] - df_sample['predictions']
    
    # Plot the ideal 1:1 line
    min_val = min(df_sample['ground_truth'].min(), df_sample['pred_lower_0.1'].min())
    max_val = max(df_sample['ground_truth'].max(), df_sample['pred_upper_0.9'].max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1.5, alpha=0.7, label='Perfect Prediction (1:1)')
    
    # Plot the error bars
    ax2.errorbar(df_sample['ground_truth'], df_sample['predictions'], 
                 yerr=[yerr_lower, yerr_upper], fmt='o', color='teal', 
                 ecolor='teal', elinewidth=1.5, capsize=3, alpha=0.8, label='Median \pm Aleatoric Uncertainty')
    
    ax2.set_title(f"Individual Uncertainties (Sample of {sample_size})", fontsize=14, fontweight='bold')
    ax2.set_xlabel("True Wealth Index (IWI)", fontsize=12)
    ax2.set_ylabel("Predicted Wealth Index (IWI)", fontsize=12)
    ax2.legend(loc='upper left')

    # -------------------------------------------------------------------------
    # Plot 3: Model Calibration (Uncertainty vs. Absolute Error)
    # -------------------------------------------------------------------------
    ax3 = axes[2]
    # Calculate the actual absolute error of the median prediction
    abs_error = np.abs(df_test['predictions'] - df_test['ground_truth'])
    
    sns.regplot(x=df_test['aleatoric_uncertainty'], y=abs_error, ax=ax3, 
                scatter_kws={'alpha':0.4, 's':20, 'color':'indigo'}, 
                line_kws={'color':'darkorange', 'lw':2})
    
    # Calculate the Empirical Coverage (What % of ground truths actually fell inside the bounds?)
    coverage = ((df_test['ground_truth'] >= df_test['pred_lower_0.1']) & 
                (df_test['ground_truth'] <= df_test['pred_upper_0.9'])).mean() * 100

    ax3.set_title("Is the Model Properly Calibrated?", fontsize=14, fontweight='bold')
    ax3.set_xlabel("Aleatoric Uncertainty (Interval Width)", fontsize=12)
    ax3.set_ylabel("Absolute Error of Median", fontsize=12)
    
    # Add a text box with the coverage metric
    textstr = f"Target Coverage: 80.0%\nEmpirical Coverage: {coverage:.1f}%"
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    ax3.text(0.05, 0.95, textstr, transform=ax3.transAxes, fontsize=12,
             verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved SQR Uncertainty plots to: {output_path}")

   
def prepare_calibration_data(df, filt_num=10):
    """
    Prepare validation/calibration data and filter by absolute prediction error.
    """
    df["diff"] = (df["predictions"] - df["ground_truth"]).abs()
    size_before = len(df)

    df = df.query("diff <= @filt_num").drop(columns="diff")
    size_after = len(df)

    return df, size_before, size_after


def apply_debiasers(df_cal, df_test):
    """
    Fit debiasers on calibration data and apply Tweedie debiasing to test data.
    """
    cal_predictions = df_cal["predictions"].to_numpy()
    cal_targets = df_cal["ground_truth"].to_numpy()

    # LCC fit kept here in case needed later, though not used in final output
    #debiaser_tweedie = LccDebiaser()
    #debiaser_tweedie.fit(cal_predictions, cal_targets)

    # Tweedie fit
    debiaser_tweedie = TweedieDebiaser(delta=1e-10)
    debiaser_tweedie.fit(cal_predictions, cal_targets)

    # Apply to test predictions
    test_predictions = df_test["predictions"].to_numpy()

    tweedie_corr = debiaser_tweedie.debiased_predictions(test_predictions)
    
    df_test = df_test.copy()
    df_test["tweedie_corr"] = tweedie_corr
    df_test["tweedie_corr"] = np.where(df_test["tweedie_corr"] <= 0, df_test["predictions"].mean(), df_test["tweedie_corr"])
    
    return df_test



def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculates a set of regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    return {'MAE': float(mae), 'MSE': float(mse), 'RMSE': float(rmse), 'R-squared': float(r2), 'Corr': float(corr)}

def save_debiasing_comparison_plot(df, output_path=""):
    """
    Professional validation scatter plot for:
    - ground_truth vs predictions
    - ground_truth vs tweedie_corr

    Expected columns:
    - ground_truth
    - predictions
    - tweedie_corr
    """

    sns.set_theme(style="whitegrid", context="talk")

    # UNHCR-inspired palette
    unhcr_blue = "#0072BC"
    unhcr_dark_blue = "#003A63"
    unhcr_grey = "#6D6E71"
    unhcr_light_grey = "#D9D9D6"
    unhcr_orange = "#F7941D"

    x = df["ground_truth"].to_numpy()
    y_raw = df["predictions"].to_numpy()
    y_tweedie = df["tweedie_corr"].to_numpy()

    # Linear regression for Tweedie
    slope, intercept, r_value, p_value, std_err = linregress(x, y_tweedie)

    # Metrics for Tweedie
    test_metrics = calculate_metrics(
        df["ground_truth"],
        df["tweedie_corr"]
    )

    mae = test_metrics["MAE"]
    rmse = test_metrics["RMSE"]
    mse = test_metrics["MSE"]
    rsquared = test_metrics["R-squared"]
    corr = test_metrics["Corr"]

    # Common plotting range
    min_val = min(np.nanmin(x), np.nanmin(y_raw), np.nanmin(y_tweedie))
    max_val = max(np.nanmax(x), np.nanmax(y_raw), np.nanmax(y_tweedie))
    pad = (max_val - min_val) * 0.05
    min_plot = min_val - pad
    max_plot = max_val + pad

    # Sort x for clean regression line
    order = np.argsort(x)
    x_sorted = x[order]
    y_fit = intercept + slope * x_sorted

    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Scatter: raw predictions
    ax.scatter(
        x, y_raw,
        s=36,
        alpha=0.45,
        color=unhcr_orange,
        edgecolor="white",
        linewidth=0.4,
        label="Raw predictions",
        zorder=2
    )

    # Scatter: Tweedie corrected predictions
    ax.scatter(
        x, y_tweedie,
        s=42,
        alpha=0.75,
        color=unhcr_blue,
        edgecolor="white",
        linewidth=0.5,
        label="Tweedie-corrected predictions",
        zorder=3
    )

    # 1:1 ideal line
    ax.plot(
        [min_plot, max_plot],
        [min_plot, max_plot],
        linestyle="--",
        color=unhcr_grey,
        linewidth=2,
        label="1:1 ideal line",
        zorder=1
    )

    # Regression line for Tweedie
    ax.plot(
        x_sorted,
        y_fit,
        color=unhcr_dark_blue,
        linewidth=2.5,
        label=f"Tweedie regression fit (slope = {slope:.2f})",
        zorder=4
    )

    # Metrics annotation
    metrics_text = (
        f"MAE = {mae:.2f}\n"
        f"RMSE = {rmse:.2f}\n"
        f"MSE = {mse:.2f}\n"
        f"R-squared = {rsquared:.2f}\n"
        f"Corr = {corr:.2f}\n"
        f"Slope = {slope:.2f}"
    )

    ax.text(
        0.04, 0.96,
        metrics_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor=unhcr_light_grey,
            linewidth=1.2,
            alpha=0.95
        )
    )

    # Labels and title
    #ax.set_title(title, fontsize=16, fontweight="bold", color="black", pad=12)
    ax.set_xlabel("Ground truth", fontsize=13)
    ax.set_ylabel("Prediction", fontsize=13)

    # Equal axis scaling for calibration interpretation
    ax.set_xlim(min_plot, max_plot)
    ax.set_ylim(min_plot, max_plot)

    # Legend inside plot
    leg = ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=10
    )
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor(unhcr_light_grey)
    leg.get_frame().set_alpha(0.95)

    # Styling
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, color=unhcr_grey)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(unhcr_grey)
    ax.spines["bottom"].set_color(unhcr_grey)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")

    plt.close()

    return slope, intercept, r_value, p_value, std_err