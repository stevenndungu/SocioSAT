
import pandas as pd
import pytorch_lightning as pl
import torch

class LossCSVLogger(pl.Callback):
    """
    A custom PyTorch Lightning callback that logs training and validation loss
    for each epoch to a CSV file.
    """
    def __init__(self, csv_path: str):
        """
        Args:
            csv_path (str): The full path to the output CSV file.
        """
        super().__init__()
        self.csv_path = csv_path
        self._rows = []

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """
        Called at the end of the validation epoch to log metrics.
        """
        metrics = trainer.callback_metrics
        row = {
            "epoch": trainer.current_epoch,
            "train_loss": metrics.get("train_loss_epoch", torch.tensor(float('nan'))).item(),
            "val_loss": metrics.get("val_loss", torch.tensor(float('nan'))).item(),
        }
        self._rows.append(row)
        pd.DataFrame(self._rows).to_csv(self.csv_path, index=False)