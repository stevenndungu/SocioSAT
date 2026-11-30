import pytorch_lightning as pl
import os
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
from mmap_ninja.ragged import RaggedMmap
from typing import List, Optional 
from einops import rearrange

# Scaling of the Landsat year written by create_dataset_utils.get_date_series_from_landsat_zip:
# stored value = (year - 2023) / 2. Used to recover the acquisition year. Keep in sync with that function.
LANDSAT_YEAR_OFFSET, LANDSAT_YEAR_SCALE = 2023, 2

# --- DATA AUGMENTATION ---

class RandomFlips:
    """
    Custom data augmentation class for random horizontal and vertical flips.
    Updated to ensure Landsat, Nightlights, and Building structural maps 
    are flipped identically to preserve spatial alignment.
    Also rotates by a random multiple of 90 degrees. Satellite images have no
    natural "up", so flips plus rotations give all 8 orientations of a patch instead of 4.
    All layers are square (224 x 224, NL 7 x 7) and centred on the same point, so they
    stay aligned. Applied to the training set only (both_transform), as before.
    """
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, landsat_img, nl_img, bld_img):
        # Apply Horizontal Flip
        if torch.rand(1) < self.p:
            landsat_img = transforms.functional.hflip(landsat_img)
            if bld_img is not None and len(bld_img) > 0:
                bld_img = transforms.functional.hflip(bld_img)
            if len(nl_img) > 0:
                nl_img = transforms.functional.hflip(nl_img)
                
        # Apply Vertical Flip
        if torch.rand(1) < self.p:
            landsat_img = transforms.functional.vflip(landsat_img)
            if bld_img is not None and len(bld_img) > 0:
                bld_img = transforms.functional.vflip(bld_img)
            if len(nl_img) > 0:
                nl_img = transforms.functional.vflip(nl_img)

        # Random rotation by 0, 90, 180 or 270 degrees, identical for all three layers.
        k = int(torch.randint(0, 4, (1,)))
        if k:
            landsat_img = torch.rot90(landsat_img, k, dims=(-2, -1))
            if bld_img is not None and len(bld_img) > 0:
                bld_img = torch.rot90(bld_img, k, dims=(-2, -1))
            if len(nl_img) > 0:
                nl_img = torch.rot90(nl_img, k, dims=(-2, -1))
                
        return landsat_img, nl_img, bld_img

class DropFrames:
    """
    Custom class for randomly dropping frames from sequences to improve 
    temporal robustness. This is applied to Landsat and Nightlight sequences.
    """
    def __init__(self, drop_prob=0.5, always_keep_one=False):
        if type(drop_prob) == float:
            self.drop_prob = lambda x: drop_prob
        else:
            self.drop_prob = drop_prob
        self.always_keep_one = always_keep_one

    def __call__(self, frames, time_stamps):
        n_frames = frames.shape[0]
        if n_frames <= 1:
            return frames, time_stamps
        mask = torch.rand(n_frames) < self.drop_prob(n_frames)
        if self.always_keep_one and (~mask).sum() == 0:
            mask[-1] = False
        frames = frames[~mask]
        time_stamps = time_stamps[~mask]
        return frames, time_stamps

# --- DATASET DEFINITION ---

class FdsDataset(torch.utils.data.Dataset):
    """
    Dataset class for the Fds dataset.
    Updated to support the 'buildings' RaggedMmap stream representing
    structural building features (presence, height, count).
    """
    def __init__(self, samples_dir, folds, landsat_transform=None, nl_transform=None, 
                 bld_transform=None, both_transform=None, landsat_drop_prob=None, nl_drop_prob=None,
                 target_mean=19.0, target_std=10.0):
        self.landsat_mmaps = []
        self.landsat_dates_mmaps = []
        self.nl_mmaps = []
        self.nl_years_mmaps = []
        self.buildings_mmaps = [] # New MMap stream for structural features
        self.targets_mmaps = []
        self.target_dates_mmaps = []
        self.mmap_lens = []

        # Load MMAPs for each specified fold (e.g., ['A', 'B'])
        for fold in folds:
            fold_path = os.path.join(samples_dir, fold)
            print(f"Loading MMAPs from: {fold_path}")
            
            # Verify all required modalities exist in the fold
            required_types = ['landsat', 'landsat_dates', 'nl', 'nl_years', 'buildings', 'targets', 'target_dates']
            for data_type in required_types:
                mmap_path = os.path.join(fold_path, data_type)
                if not os.path.exists(mmap_path):
                    raise FileNotFoundError(f"Directory not found: {mmap_path}")
            
            self.landsat_mmaps.append(RaggedMmap(os.path.join(fold_path, 'landsat')))
            self.landsat_dates_mmaps.append(RaggedMmap(os.path.join(fold_path, 'landsat_dates')))
            self.nl_mmaps.append(RaggedMmap(os.path.join(fold_path, 'nl')))
            self.nl_years_mmaps.append(RaggedMmap(os.path.join(fold_path, 'nl_years')))
            self.buildings_mmaps.append(RaggedMmap(os.path.join(fold_path, 'buildings'))) 
            self.targets_mmaps.append(RaggedMmap(os.path.join(fold_path, 'targets')))
            self.target_dates_mmaps.append(RaggedMmap(os.path.join(fold_path, 'target_dates')))
            self.mmap_lens.append(len(self.landsat_mmaps[-1]))

            # Ensure all MMAPs in the fold have matching sample counts
            assert len(self.landsat_mmaps[-1]) == len(self.landsat_dates_mmaps[-1]) == \
                   len(self.nl_mmaps[-1]) == len(self.nl_years_mmaps[-1]) == \
                   len(self.buildings_mmaps[-1]) == len(self.targets_mmaps[-1]) == \
                   len(self.target_dates_mmaps[-1]), \
                   f'MMAPs in fold {fold} contain different amount of samples'

        self.landsat_transform = landsat_transform
        self.nl_transform = nl_transform
        self.bld_transform = bld_transform # Transform for structural features
        self.both_transform = both_transform
        # IWI normalisation passed in (from config [data] mean/std) instead of hard-coded here,
        # so the values used to normalise and to denormalise come from one place.
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        
        # Configure sequence dropping
        self.landsat_drop = DropFrames(drop_prob=landsat_drop_prob, always_keep_one=True) if landsat_drop_prob else None
        self.nl_drop = DropFrames(drop_prob=nl_drop_prob, always_keep_one=True) if nl_drop_prob else None

    def __getitem__(self, i):
        mmap_idx, i = self.get_mmap_indices(i)
        
        # 1. Load Primary Modalities
        landsat_frames = torch.from_numpy(self.landsat_mmaps[mmap_idx][i].astype(np.float32))
        landsat_time_stamps = torch.from_numpy(self.landsat_dates_mmaps[mmap_idx][i].astype(np.float16))
        nl_frames = torch.from_numpy(self.nl_mmaps[mmap_idx][i].astype(np.float32))
        nl_years = torch.from_numpy(self.nl_years_mmaps[mmap_idx][i].astype(np.float16))
        
        # 2. Load Buildings frame (Shape: 1, 3, 224, 224)
        buildings_frame = torch.from_numpy(self.buildings_mmaps[mmap_idx][i].astype(np.float32))
        
        # building transform (IndexError). Use zeros (no buildings) of the expected shape instead.
        if buildings_frame.numel() == 0:
            buildings_frame = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
        
        # 3. Load Targets and Metadata
        targets = torch.tensor(self.targets_mmaps[mmap_idx][i].astype(np.float32))
        target_time_stamp = torch.tensor(self.target_dates_mmaps[mmap_idx][i].astype(np.float16))
        
        # Sequence integrity checks
        assert len(landsat_frames) == len(landsat_time_stamps)
        assert len(nl_frames) == len(nl_years)
        
        # 4. Normalize Targets (IWI)
        #mean, std = 22.6488078825629, 9.966804206
        # values from the config, see __init__
        targets[0] = (targets[0] - self.target_mean) / self.target_std

        # 5. Apply Sequence-Level Augmentations (Dropping)
        if self.landsat_drop:
            landsat_frames, landsat_time_stamps = self.landsat_drop(landsat_frames, landsat_time_stamps)
        if self.nl_drop:
            nl_frames, nl_years = self.nl_drop(nl_frames, nl_years)
            
        # 6. Apply Individual Modality Transforms (Scaling/Clamping)
        if self.landsat_transform:
            landsat_frames = self.landsat_transform(landsat_frames)
        if self.nl_transform:
            nl_frames = self.nl_transform(nl_frames)
        if self.bld_transform:
            buildings_frame = self.bld_transform(buildings_frame) #
            
        # 7. Apply Shared Spatial Transforms (Flips)
        if self.both_transform:
            landsat_frames, nl_frames, buildings_frame = self.both_transform(landsat_frames, nl_frames, buildings_frame)

        # 8. Temporal Encoding for Transformer Backbone
        target_year = target_time_stamp[0]
       
        frame_year = landsat_time_stamps[:, 0].float() * LANDSAT_YEAR_SCALE + LANDSAT_YEAR_OFFSET
        landsat_time_stamps[:, 0] = (target_year.float() - frame_year) / 5
        nl_years = (target_year - nl_years) / 5
        nl_time_stamps = torch.cat([nl_years.unsqueeze(1), torch.zeros(nl_years.shape[0], 2)], dim=1)
        #print(f"Sample {i} - Landsat frames: {len(landsat_frames)}, NL frames: {len(nl_frames)}, Target year: {targets}")
    
        
        return landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, buildings_frame, targets

    def get_mmap_indices(self, i):
        """Helper to find the correct fold index and sample index within that fold."""
        mmap_idx = 0
        while i >= self.mmap_lens[mmap_idx]:
            i -= self.mmap_lens[mmap_idx]
            mmap_idx += 1
        return mmap_idx, i

    def __len__(self):
        return sum(self.mmap_lens)

# --- DATAMODULE DEFINITION ---

class FdsDataModule(pl.LightningDataModule):
    """
    LightningDataModule to orchestrate the multi-modal IWI dataset.
    Handles the creation of Train, Val, and Predict loaders with custom collation.
    """
    def __init__(self, dataset_dir: str = 'data', batch_size: int = 64, num_workers: int = 0, 
                 val_batch_size: int = None, train_folds: Optional[List[str]] = None,
                 val_folds: Optional[List[str]] = None, test_folds: Optional[List[str]] = None,
                 target_mean: float = 19.0, target_std: float = 10.0):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size if val_batch_size is not None else batch_size
        self.num_workers = num_workers
        self.train_fold = train_folds or []
        self.val_fold = val_folds or []
        self.test_fold = test_folds or []
        # IWI normalisation, passed to every dataset
        self.norm = dict(target_mean=target_mean, target_std=target_std)

    def setup(self, stage: str):
        # Landsat: Rescale SR values, clamp hazy pixels, and normalize to 0-1
        landsat_transform = transforms.Compose([
            transforms.Lambda(lambda x: x * 0.0000275 - 0.2),
            transforms.Lambda(lambda x: torch.clamp(x, 0.0, 0.3)),
            transforms.Lambda(lambda x: (x - 0.0) / (0.3 - 0.0)),
        ])
        
        # Nightlights: Scale by max radiance proxy
        nl_transform = transforms.Lambda(lambda x: x / 65)
        
        # Building Transformation: Scale height to 0-1 based on a 20m assume max.
        # B0: presence (0-1), B1: height (m), B2: fractional count (0-1)
        bld_transform = transforms.Lambda(lambda x: torch.stack([
            x[:, 0, :, :],              # Presence probability
            torch.clamp(x[:, 1, :, :] / 20.0, 0, 1), # Height scaled/clamped
            x[:, 2, :, :]               # Fractional count density
        ], dim=1))

        if stage == "fit":
            # Training specific augmentation settings
            avg_ls, avg_nl = 15, 10
            ls_drop = lambda x: 1 - min(1, avg_ls / x)
            nl_drop = lambda x: 1 - min(1, avg_nl / x)
            
            self.train_dataset = FdsDataset(self.dataset_dir, self.train_fold,
                                            landsat_transform=landsat_transform, 
                                            nl_transform=nl_transform, 
                                            bld_transform=bld_transform,
                                            both_transform=RandomFlips(0.5),
                                            landsat_drop_prob=ls_drop,
                                            nl_drop_prob=nl_drop, **self.norm)
            
            self.val_dataset = FdsDataset(self.dataset_dir, self.val_fold, 
                                          landsat_transform=landsat_transform, 
                                          nl_transform=nl_transform,
                                          bld_transform=bld_transform, **self.norm)

            
            self.train_eval_dataset = FdsDataset(self.dataset_dir, self.train_fold,
                                                 landsat_transform=landsat_transform,
                                                 nl_transform=nl_transform,
                                                 bld_transform=bld_transform, **self.norm)
                                          
        elif stage == "predict":
            self.predict_dataset = FdsDataset(self.dataset_dir, self.test_fold,
                                              landsat_transform=landsat_transform, 
                                              nl_transform=nl_transform,
                                              bld_transform=bld_transform, **self.norm)

    def collate_fn(self, batch):
        """
        Organizes samples into batches. Landsat and NL are kept as lists of variable 
        sequences, while Building structural maps are stacked into a standard tensor 
        for efficient head-level processing.
        """
        landsat_frames, landsat_time_stamps = [], []
        nl_frames, nl_time_stamps = [], []
        building_frames = [] 
        targets = []
        
        for ls_f, ls_t, nl_f, nl_t, bld_f, tgt in batch:
            landsat_frames.append(ls_f)
            landsat_time_stamps.append(ls_t)
            nl_frames.append(nl_f)
            nl_time_stamps.append(nl_t)
            # Squeeze time dim as buildings are treated as static features
            building_frames.append(bld_f.squeeze(0)) 
            targets.append(tgt)
            
        return (landsat_frames, landsat_time_stamps, 
                nl_frames, nl_time_stamps, 
                torch.stack(building_frames), # Shape: (Batch, 3, 224, 224)
                torch.stack(targets))

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, 
                          num_workers=self.num_workers, collate_fn=self.collate_fn)
    
    def train_eval_dataloader(self):
        """Training folds in fixed order without augmentation, for metrics only (not for fitting)."""
        return DataLoader(self.train_eval_dataset, batch_size=self.val_batch_size, shuffle=False,
                          num_workers=self.num_workers, collate_fn=self.collate_fn)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.val_batch_size, shuffle=False, 
                          num_workers=self.num_workers, collate_fn=self.collate_fn)

    def predict_dataloader(self):
        return DataLoader(self.predict_dataset, batch_size=self.val_batch_size, shuffle=False, 
                          num_workers=self.num_workers, collate_fn=self.collate_fn)