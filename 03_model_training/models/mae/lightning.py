from einops import rearrange, repeat
from typing import Any
from pytorch_lightning.utilities import grad_norm
import pytorch_lightning as pl

from models.mae import vit

class LitMaskedAutoEncoder(pl.LightningModule):
    def __init__(self, size: str='base', mask_ratio: float=0.75, filter_bad_px: bool=False, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

        self.mask_ratio = mask_ratio

        # Default Landsat values
        self.channels = 6
        self.img_size = 224
        self.filter_bad_px = filter_bad_px

        # Set the model based on the size
        if size == 'base':
            self.model = vit.mae_vit_base_patch16(in_chans=self.channels, filter_bad_px=self.filter_bad_px)
            self.patch_size = 16
        elif size == 'large':
            self.model = vit.mae_vit_large_patch16(in_chans=self.channels, filter_bad_px=self.filter_bad_px)
            self.patch_size = 16
        elif size == 'huge':
            self.model = vit.mae_vit_huge_patch14(in_chans=self.channels, filter_bad_px=self.filter_bad_px)
            self.patch_size = 16 # Unclear why this is not 14
        else:
            raise ValueError(f"Invalid size: {size}")

    def unpatchify(self, img):
            """
            Reconstructs the image from patches.

            Args:
                img (Tensor): The input image tensor. Shape: (B, num_patches, (C * patch_size * patch_size))

            Returns:
                Tensor: The reconstructed image tensor. Shape: (B, C, H, W)
            """
            return self.model.unpatchify(img, self.patch_size, self.channels)

    def unpatchify_mask(self, mask):
            """
            Unpatchifies a mask by rearranging the patches and repeating the values to obtain the original mask shape.

            Args:
                mask (Tensor): The input mask tensor. Shape: (B, (H=n_patches W=n_patches))

            Returns:
                Tensor: The unpatchified mask tensor. Shape: (B, C, H, W)
            """
            n_patches = self.img_size // self.patch_size
            unpatchified_mask = rearrange(mask, 'B (H W) -> B H W', H=n_patches, W=n_patches)
            unpatchified_mask = unpatchified_mask.repeat_interleave(self.patch_size, dim=1)
            unpatchified_mask = unpatchified_mask.repeat_interleave(self.patch_size, dim=2)
            return repeat(unpatchified_mask, 'B H W -> B C H W', C=self.channels)

    def training_step(self, batch, batch_idx):
        loss = self.step(batch)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.step(batch)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        loss = self.step(batch)
        self.log("test_loss", loss, sync_dist=True)

    def step(self, batch):
        loss, pred, mask = self.model(batch, mask_ratio=self.mask_ratio)
        return loss

    def on_before_optimizer_step(self, optimizer):
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        norms = grad_norm(self, norm_type=2)
        self.log_dict(norms)

    def forward(self, batch):
        return self.model(batch, mask_ratio=self.mask_ratio)