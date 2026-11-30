# models/fds/lightning/iwi.py

# Updated to implement Simultaneous Quantile Regression (SQR) for Aleatoric Uncertainty 
# estimation in the IWI prediction task. This includes:
# - A new QuantileLoss class that implements the pinball loss function for quantile regression.
# - Random sampling of tau ~ U during training.
# - A modified configure_optimizers method using AdamW and custom weight decay.
# - Robust layer freezing for the ViT backbone to prevent overconfidence.

from einops import rearrange, repeat
from typing import Any
# Import grad_norm utility to log gradient norms, a useful debugging tool
from pytorch_lightning.utilities import grad_norm 
# Import the core PyTorch Lightning class
import pytorch_lightning as pl
import torch
import torch.nn as nn

# Import the backbone model (Masked Autoencoder Vision Transformer)
from models.mae import vit
# Import the actual temporal transformer model definition
from models.fds import LandsatNlTemporal


class QuantileLoss(torch.nn.Module):
    """
    Implements the Quantile Loss function, also known as the "pinball loss".
    
    This loss is used for quantile regression. Instead of predicting the mean 
    (like MSE), the model predicts a specific quantile `tau`.
    - tau=0.5 predicts the median.
    - tau=0.9 predicts the 90th percentile (upper bound).
    
    The loss is asymmetric:
    - It penalizes under-predictions (yhat < y) with a weight of `tau`.
    - It penalizes over-predictions (yhat > y) with a weight of `1 - tau`.
    """
    def __init__(self):
        super(QuantileLoss, self).__init__()

    def forward(self, yhat, y, tau):
        """
        Calculates the quantile loss.

        Args:
            yhat (torch.Tensor): The predictions from the model.
            y (torch.Tensor): The true target values.
            tau (torch.Tensor): The target quantile(s), as a tensor.
        """
        # Ensure predictions and targets are 1D
        yhat = yhat.squeeze()
        y = y.squeeze()
        
        # Calculate the residual (error)
        diff = yhat - y
        
        # Create the asymmetric weighting mask. This is the core of the loss.
        # .ge(0) checks if (yhat - y) >= 0 (i.e., over-prediction).
        # - If over-prediction: mask = (1.0 - tau)
        # - If under-prediction: mask = (0.0 - tau) = -tau
        # We .detach() the mask because we don't want to backpropagate gradients
        # through the *condition* itself, only through the `diff`.
        mask = (diff.ge(0).float() - tau).detach()
        
        # Apply the weighted loss and take the mean over the entire batch.
        return (mask * diff).mean()


#  Deep Architecture Component 
class DeepFeatureHead(nn.Module):
    """
    A multi-layer bottleneck MLP to extract deeper features from the 
    Transformer output fused with structural geofeatures (Buildings).
    """
    def __init__(self, embed_dim, building_dim=3, dropout_rate=0.5):
        super().__init__()
        # Input dimension is embed_dim (from Transformer) + building_dim (Presence, Height, Density)
        input_dim = embed_dim + building_dim 
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, embed_dim), # Initial fusion layer
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim // 2, 1) 
        )
        self.apply(self._init_weights)
        
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.01)
    
    def forward(self, x):
        return self.layers(x)

class LitLandsatNlTemporal(pl.LightningModule):
    """
    The PyTorch Lightning "wrapper" for the LandsatNlTemporal model.
    
    This class handles the training, validation, prediction loops,
    model initialization, loss calculation, and logging using Simultaneous 
    Quantile Regression (SQR) for Aleatoric Uncertainty estimation.
    """
    def __init__(self, size: str='base', backbone_path: str=None, 
                 num_layers_to_freeze: int=0, mask_ratio: float=0, predict_tau: float=0.9,
                 train_tau: float = 0.5, dropout_rate: float = 0.5, 
                 lr_temporal: float = 1e-5, lr_head: float = 1e-3, 
                 weight_decay: float = 1e-2, scheduler_patience: int = 15,
                 temporal_depth: int = None,
                 lr_temporal_mult: float = 1.0,
                 *args: Any, **kwargs: Any):
        """
        Initializes the entire system.

        Args:
            size (str): The size of the ViT backbone ('base', 'large', 'huge').
            backbone_path (str, optional): Path to a pre-trained backbone checkpoint.
            num_layers_to_freeze (int): Number of early ViT blocks to freeze (e.g., 0 or 6).
            mask_ratio (float): Masking ratio for the MAE backbone during training.
            predict_tau (float): Legacy config parameter (overridden by SQR in predict_step).
            train_tau (float): Legacy config parameter (overridden by SQR in training_step).
            dropout_rate (float): The dropout rate to pass to the temporal model.
            lr_temporal (float): Learning rate for the transformer backbone.
            lr_head (float): Learning rate for the final MLP prediction head.
            weight_decay (float): AdamW weight decay to prevent SQR overconfidence.
            scheduler_patience (int): Epochs to wait before reducing LR on plateau.
            temporal_depth (int, optional): Layers of the temporal transformer. Default (None):
                1/4 of the backbone depth (3 for 'base'), the depth of the pretrained checkpoint.
            lr_temporal_mult (float):  Learning rate of the temporal transformer
        """
        super().__init__(*args, **kwargs)

        # Save all hyperparameters so they can be accessed via self.hparams in optimizers
        self.save_hyperparameters()

        self.mask_ratio = mask_ratio

        # Initialize the Simultaneous Quantile Regression loss function
        self.loss = QuantileLoss() 
        
        # Note: predict_tau and train_tau are kept in the signature to avoid breaking 
        # config parsers (like finetune_model_setup.py), but SQR logic overrides them internally.
        self.predict_tau = predict_tau 
        self.train_tau = train_tau 

        #  Model Configuration 
        self.channels = 6 # Landsat has 6 channels
        num_outputs = 1  # We are predicting one value (IWI)

        #  1. Set up the Spatial Backbone (ViT) 
        if size == 'base':
            backbone = vit.mae_vit_base_patch16(in_chans=self.channels)
            embed_dim = 768
            
            depth = 12 // 4
            num_heads = 12
        elif size == 'large':
            backbone = vit.mae_vit_large_patch16(in_chans=self.channels)
            embed_dim = 1024
            depth = 24 // 4
            num_heads = 16
        elif size == 'huge':
            backbone = vit.mae_vit_huge_patch14(in_chans=self.channels)
            embed_dim = 1280
            depth = 32 // 4
            num_heads = 16
        else:
            raise ValueError(f"Invalid size: {size}")
        if temporal_depth is not None:          
            depth = temporal_depth

        #  2. Load pre-trained weights if a path is provided 
        if backbone_path:
            backbone = self._get_backbone_from_checkpoint(backbone, backbone_path)

        #  3. Prune the Backbone 
        # The MAE model includes a decoder for pre-training. We don't need it
        # for this downstream task. Deleting it saves memory.
        del(backbone.mask_token)
        del(backbone.decoder_embed)
        del(backbone.decoder_pos_embed)
        del(backbone.decoder_blocks)
        del(backbone.decoder_norm)
        del(backbone.decoder_pred)

        #  4. Freeze Specific Layers of the Backbone 
        # Instead of freezing the whole model, we freeze the early foundational 
        # spatial layers to act as a powerful regularizer against overfitting.
        if num_layers_to_freeze > 0:
            # First, freeze the foundational embeddings
            backbone.patch_embed.requires_grad_(False)
            backbone.cls_token.requires_grad = False
            backbone.pos_embed.requires_grad = False
            
            # Then, freeze the specified number of transformer blocks
            # (e.g., if num_layers_to_freeze = 6, freeze the first 6 blocks)
            blocks_to_freeze = min(num_layers_to_freeze, len(backbone.blocks))
            for i in range(blocks_to_freeze):
                for param in backbone.blocks[i].parameters():
                    param.requires_grad = False
            print(f"--> Partially Froze ViT Backbone: Embeddings + First {blocks_to_freeze} Blocks.")

        #  5. Initialize the Final Temporal Model 
        self.model = LandsatNlTemporal(
            backbone=backbone, 
            embed_dim=embed_dim, 
            depth=depth, 
            num_heads=num_heads, 
            num_outputs=num_outputs,
            dropout_rate=dropout_rate 
        )

        
        self.model.fusion_head = DeepFeatureHead(embed_dim, building_dim=3, dropout_rate=dropout_rate)

    def _get_backbone_from_checkpoint(self, backbone: nn.Module, backbone_path: str) -> nn.Module:
        """
        Helper function to load backbone weights from a checkpoint file.
        This strips the "model." prefix added by PyTorch Lightning.
        """
        backbone_chkpt = torch.load(backbone_path)
        # state_dict = {}
        # for key, value in backbone_chkpt['state_dict'].items():
        #     new_key = key.replace("model.", "") 
        #     state_dict[new_key] = value
        state_dict = {k.replace("model.", ""): v for k, v in backbone_chkpt['state_dict'].items()}

        backbone.load_state_dict(state_dict)
        return backbone
    
    def _process_building_features(self, building_frames):
        """
        Applies Global Average Pooling (GAP) to building structural maps.
        Input shape: (Batch, 3, 224, 224) -> Output: (Batch, 3)
        """
        return building_frames.mean(dim=[-2, -1])

    def configure_optimizers(self):
        """
        Configures the AdamW optimizer with distinct learning rates for the 
        backbone and the final MLP head, along with weight decay to prevent SQR overconfidence.
        """
        # Three parameter groups instead of two. The spatial ViT was pretrained on
        # images and needs only small updates; the temporal transformer, NL embedding and
        # mlp_head must adapt to new countries and years, so they may take a larger rate
        # (lower rates for earlier, more general layers, as in MAE fine-tuning, He et al. 2022).
        #   group 0  ViT backbone (unfrozen blocks)                  lr_temporal
        #   group 1  temporal transformer, NL embedding, mlp_head    lr_temporal x lr_temporal_mult
        #   group 2  fusion head (new, zero initialised)             lr_head
        # With lr_temporal_mult = 1.0 this equals the previous two-group setup.
        vit_params, temporal_params, head_params = [], [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith('fusion_head.'):
                head_params.append(param)
            elif name.startswith('backbone.'):
                vit_params.append(param)
            else:
                temporal_params.append(param)
        lr_temporal_mult = self.hparams.get('lr_temporal_mult', 1.0)
        groups = [{'params': vit_params, 'lr': self.hparams.lr_temporal},
                  {'params': temporal_params, 'lr': self.hparams.lr_temporal * lr_temporal_mult},
                  {'params': head_params, 'lr': self.hparams.lr_head}]
        optimizer = torch.optim.AdamW(
            [g for g in groups if g['params']],  # skip a group left empty, e.g. a fully frozen ViT
            weight_decay=self.hparams.weight_decay
        )

        # Learning Rate Scheduler based on SQR validation loss
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=self.hparams.scheduler_patience,
            min_lr=1e-8
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "monitor": "val_loss",
                "frequency": 1
            }
        }

    def training_step(self, batch, batch_idx):
        # Unpack the 6-item batch from updated FdsDataModule
        ls_f, ls_t, nl_f, nl_t, bld_f, targets = batch
        targets = targets[:,0]

        # Simultaneous Quantile Regression (SQR) random sampling
        tau = torch.rand(len(targets), device=targets.device) 
        
        # Calculate structural features via GAP
        bld_feats = self._process_building_features(bld_f)

        # Pass structural features to model (requires LandsatNlTemporal to accept extra head feats)
        pred = self.model(ls_f, ls_t, nl_f, nl_t, tau, 
                          building_feats=bld_feats, mask_ratio=self.mask_ratio)

        loss = self.loss(pred, targets, tau) 
        
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True,
                 batch_size=len(targets))
        return loss

    def validation_step(self, batch, batch_idx):
        ls_f, ls_t, nl_f, nl_t, bld_f, targets = batch
        targets = targets[:,0]

        bld_feats = self._process_building_features(bld_f)

        
        losses = {}
        for t in (0.1, 0.5, 0.9):
            tau_t = torch.full((len(targets),), t, device=targets.device)
            pred_t = self.model(ls_f, ls_t, nl_f, nl_t, tau_t, building_feats=bld_feats)
            losses[t] = self.loss(pred_t, targets, tau_t)
        loss_sqr = torch.stack(list(losses.values())).mean()
        loss_med = losses[0.5]

        
        self.log("val_loss", loss_sqr, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True,
                 batch_size=len(targets))
        self.log("val_loss_median", loss_med, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True,
                 batch_size=len(targets))
        return loss_sqr

    def predict_step(self, batch, batch_idx, dataloader_idx=None):
        if len(batch) == 6: 
            ls_f, ls_t, nl_f, nl_t, bld_f, _ = batch
        else:
            ls_f, ls_t, nl_f, nl_t, bld_f = batch

        bld_feats = self._process_building_features(bld_f)
        taus_to_predict = [0.1, 0.5, 0.9]
        predictions = []
        
        for t in taus_to_predict:
            
            tau_tensor = torch.ones(len(ls_f), device=bld_f.device) * t
            pred = self.model(ls_f, ls_t, nl_f, nl_t, tau_tensor, building_feats=bld_feats)
            predictions.append(pred.view(-1))

        return torch.stack(predictions, dim=1)

    def forward(self, batch, tau=None):
        if len(batch) == 6:
            ls_f, ls_t, nl_f, nl_t, bld_f, _ = batch
        else:
            ls_f, ls_t, nl_f, nl_t, bld_f = batch
        
        bld_feats = self._process_building_features(bld_f)
        
        if tau is None:
            taus_to_predict = [0.1, 0.5, 0.9]
            predictions = []
            for t in taus_to_predict:
               
                tau_tensor = torch.ones(len(ls_f), device=bld_f.device) * t
                pred = self.model(ls_f, ls_t, nl_f, nl_t, tau_tensor, building_feats=bld_feats)
                predictions.append(pred.view(-1))
            return torch.stack(predictions, dim=1)
        else:
            
            tau_tensor = torch.ones(len(ls_f), device=bld_f.device) * tau
            return self.model(ls_f, ls_t, nl_f, nl_t, tau_tensor, building_feats=bld_feats)

    def on_before_optimizer_step(self, optimizer):
        norms = grad_norm(self, norm_type=2)
        
        if 'grad_2.0_norm_total' in norms:
            self.log('grad_2.0_norm_total', norms['grad_2.0_norm_total'], logger=True)