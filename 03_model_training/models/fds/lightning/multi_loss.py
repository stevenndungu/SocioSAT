from einops import rearrange, repeat
from typing import Any
from pytorch_lightning.utilities import grad_norm
import pytorch_lightning as pl
import torch
import torch.nn as nn

from models.mae import vit
from models.fds import LandsatNlTemporal
from models.fds.components import FDS_loss

class QuantileLoss(torch.nn.Module):
    def __init__(self):
        super(QuantileLoss, self).__init__()

    def forward(self, yhat, y, tau):

        # Ensure no extra dimensions
        yhat = yhat.squeeze()
        y = y.squeeze()
        
        diff = yhat - y
        mask = (diff.ge(0).float() - tau).detach()
        return (mask * diff).mean()

class LitLandsatNlTemporalMulti(pl.LightningModule):
    def __init__(self, size: str='base', num_outputs: int=2, backbone_path: str=None, 
                 freeze_backbone: bool=False, mask_ratio: float=0, predict_tau: float=0.9,
                 *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

        """
        TODO: Dropout on the temporal transformer blocks?
        TODO: Activation function on the MLP head?
        TODO: Add nightlights
        """

        self.mask_ratio = mask_ratio

        # Use MSE loss for now
        self.loss = DHS_loss()

        # Default Landsat values
        self.channels = 6

        # Set the model based on the size
        if size == 'base':
            backbone = vit.mae_vit_base_patch16(in_chans=self.channels)
            embed_dim = 768
            depth = 12//4
            num_heads = 12
        elif size == 'large':
            backbone = vit.mae_vit_large_patch16(in_chans=self.channels)
            embed_dim = 1024
            depth = 24//4
            num_heads = 16
        elif size == 'huge':
            backbone = vit.mae_vit_huge_patch14(in_chans=self.channels)
            embed_dim = 1280
            depth = 32//4
            num_heads = 16
        else:
            raise ValueError(f"Invalid size: {size}")

        if backbone_path:
            backbone = self._get_backbone_from_checkpoint(backbone, backbone_path)

        # Remove decoder part of the backbone
        del(backbone.mask_token)
        del(backbone.decoder_embed)
        del(backbone.decoder_pos_embed)
        del(backbone.decoder_blocks)
        del(backbone.decoder_norm)
        del(backbone.decoder_pred)

        # Freeze the backbone
        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False

        self.model = LandsatNlTemporal(backbone=backbone, embed_dim=embed_dim, depth=depth, 
                                 num_heads=num_heads, num_outputs=num_outputs)

        self.predict_tau = predict_tau

        # For multi-task learning
        self.log_var_iwi = nn.Parameter(torch.zeros(1,))
        self.log_var_rural = nn.Parameter(torch.zeros(1,))

    def _get_backbone_from_checkpoint(self, backbone: nn.Module, backbone_path: str) -> nn.Module:
        """
        Load backbone weights from checkpoint
        """
        # Load the backbone
        backbone_chkpt = torch.load(backbone_path)

        # Modify keys in the checkpoint
        state_dict = {}
        for key, value in backbone_chkpt['state_dict'].items():
            # Remove the "model." prefix from the keys
            new_key = key.replace("model.", "")
            state_dict[new_key] = value

        # Load modified checkpoint to the model
        backbone.load_state_dict(state_dict)

        return backbone

    def training_step(self, batch, batch_idx):
        landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, targets = batch

        # Randomly sample tau for quantile prediction
        tau = torch.rand(len(targets), device=targets.device)

        pred = self.model(landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, tau)

        # Compute the losses
        iwi_loss, rural_loss = self.loss(pred, targets, tau)

        self.log('train_iwi_loss', iwi_loss, on_epoch=True, sync_dist=True)
        self.log('train_rural_loss', rural_loss, on_epoch=True, sync_dist=True)

        # Compute the scaling factor for the losses
        precision_iwi = torch.exp(-self.log_var_iwi)
        precision_rural = torch.exp(-self.log_var_rural)

        # Compute scaled losses with regularization
        iwi_loss = torch.sum(precision_iwi * iwi_loss + self.log_var_iwi, -1)
        rural_loss = torch.sum(precision_rural * rural_loss + self.log_var_rural, -1)

        # Compute the total loss
        loss = torch.mean(iwi_loss + rural_loss)

        self.log("train_loss", loss, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, targets = batch

        # Randomly sample tau for quantile prediction
        tau = torch.rand(len(targets), device=targets.device)

        pred = self.model(landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, tau)

        # Compute the losses
        iwi_loss, rural_loss = self.loss(pred, targets, tau)

        self.log('val_iwi_loss', iwi_loss, on_epoch=True, sync_dist=True)
        self.log('val_rural_loss', rural_loss, on_epoch=True, sync_dist=True)

        # Compute the scaling factor for the losses
        precision_iwi = torch.exp(-self.log_var_iwi)
        precision_rural = torch.exp(-self.log_var_rural)

        # Compute scaled losses with regularization
        iwi_loss = torch.sum(precision_iwi * iwi_loss + self.log_var_iwi, -1)
        rural_loss = torch.sum(precision_rural * rural_loss + self.log_var_rural, -1)

        # Compute the total loss
        loss = torch.mean(iwi_loss + rural_loss)

        self.log("val_loss", loss, on_epoch=True, sync_dist=True)
        return loss

    def on_validation_epoch_end(self):
        self.log("std_iwi", torch.exp(self.log_var_iwi) ** 0.5)
        self.log("std_rural", torch.exp(self.log_var_rural) ** 0.5)

    def predict_step(self, batch, batch_idx, dataloader_idx=None):
        # Remove the target from the batch if it exists
        if len(batch) == 5:
            batch = batch[:-1]
        
        landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps = batch

        tau = torch.ones(len(landsat_frames), device=landsat_frames[0].device) * self.predict_tau
        return self.model(landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, tau)

    def on_before_optimizer_step(self, optimizer):
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        norms = grad_norm(self, norm_type=2)
        self.log_dict(norms)

    def forward(self, batch, tau=None):
        # Remove the target from the batch if it exists
        if len(batch) == 5:
            batch = batch[:-1]
        
        landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps = batch
        tau = torch.ones(len(landsat_frames), device=landsat_frames[0].device) * tau

        return self.model(landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, tau)