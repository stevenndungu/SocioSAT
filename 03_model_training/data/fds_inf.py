# streamlined for inference purposes
import pytorch_lightning as pl
import os
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
from mmap_ninja.ragged import RaggedMmap
from typing import List, Optional


LANDSAT_YEAR_OFFSET, LANDSAT_YEAR_SCALE = 2023, 2

class FdsDataset(torch.utils.data.Dataset):
    """
    Dataset class for the Fds dataset (Inference-Only Version).
    Updated to support the 'buildings' RaggedMmap stream for structural 
    feature integration at the prediction head.
    """
    def __init__(self, samples_dir, folds, landsat_transform=None, nl_transform=None, bld_transform=None,
                 target_mean=19.0, target_std=10.0):
        self.landsat_mmaps = []
        self.landsat_dates_mmaps = []
        self.nl_mmaps = []
        self.nl_years_mmaps = []
        self.buildings_mmaps = [] # New MMap stream for structural features
        self.targets_mmaps = []
        self.target_dates_mmaps = []
        self.mmap_lens = []

        for fold in folds:
            fold_path = os.path.join(samples_dir, fold)
            print(f"Loading MMAPs from: {fold_path}")
            
            # Verify all 7 required modalities exist for the full pipeline
            required_types = ['landsat', 'landsat_dates', 'nl', 'nl_years', 'buildings', 'targets', 'target_dates']
            for data_type in required_types:
                mmap_path = os.path.join(fold_path, data_type)
                if not os.path.exists(mmap_path):
                    raise FileNotFoundError(f"Required MMap directory not found: {mmap_path}")
            
            self.landsat_mmaps.append(RaggedMmap(os.path.join(fold_path, 'landsat')))
            self.landsat_dates_mmaps.append(RaggedMmap(os.path.join(fold_path, 'landsat_dates')))
            self.nl_mmaps.append(RaggedMmap(os.path.join(fold_path, 'nl')))
            self.nl_years_mmaps.append(RaggedMmap(os.path.join(fold_path, 'nl_years')))
            self.buildings_mmaps.append(RaggedMmap(os.path.join(fold_path, 'buildings'))) #
            self.targets_mmaps.append(RaggedMmap(os.path.join(fold_path, 'targets')))
            self.target_dates_mmaps.append(RaggedMmap(os.path.join(fold_path, 'target_dates')))
            self.mmap_lens.append(len(self.landsat_mmaps[-1]))

            # Integrity check to ensure sequences match across modalities
            assert len(self.landsat_mmaps[-1]) == len(self.landsat_dates_mmaps[-1]) == \
                   len(self.nl_mmaps[-1]) == len(self.nl_years_mmaps[-1]) == \
                   len(self.buildings_mmaps[-1]) == len(self.targets_mmaps[-1]) == \
                   len(self.target_dates_mmaps[-1]), \
                   f'MMap length mismatch in fold {fold}.'

        self.landsat_transform = landsat_transform
        self.nl_transform = nl_transform
        self.bld_transform = bld_transform 
        
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)

    def __getitem__(self, i):
        mmap_idx, i = self.get_mmap_indices(i)
        
        # 1. Load spatiotemporal frames
        landsat_frames = torch.from_numpy(self.landsat_mmaps[mmap_idx][i].astype(np.float32))
        landsat_time_stamps = torch.from_numpy(self.landsat_dates_mmaps[mmap_idx][i].astype(np.float16))
        nl_frames = torch.from_numpy(self.nl_mmaps[mmap_idx][i].astype(np.float32))
        nl_years = torch.from_numpy(self.nl_years_mmaps[mmap_idx][i].astype(np.float16))
        
        # 2. Load the structural building map (Shape: 1, 3, 224, 224)
        buildings_frame = torch.from_numpy(self.buildings_mmaps[mmap_idx][i].astype(np.float32))
        
        if buildings_frame.numel() == 0:
            buildings_frame = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
        
        # 3. Load ground truth targets for evaluation
        targets = torch.tensor(self.targets_mmaps[mmap_idx][i].astype(np.float32))
        target_time_stamp = torch.tensor(self.target_dates_mmaps[mmap_idx][i].astype(np.float16))
        
        # 4. Normalize targets
        
        targets = (targets - self.target_mean) / self.target_std

        # 5. Apply normalization transforms (No augmentations during inference)
        if self.landsat_transform:
            landsat_frames = self.landsat_transform(landsat_frames)
        if self.nl_transform:
            nl_frames = self.nl_transform(nl_frames)
        if self.bld_transform:
            buildings_frame = self.bld_transform(buildings_frame)

        # 6. Temporal Encoding
        target_year = target_time_stamp
        frame_year = landsat_time_stamps[:, 0].float() * LANDSAT_YEAR_SCALE + LANDSAT_YEAR_OFFSET
        landsat_time_stamps[:, 0] = (target_year.float() - frame_year) / 5
        nl_years = (target_year - nl_years) / 5
        nl_time_stamps = torch.cat([nl_years.unsqueeze(1), torch.zeros(nl_years.shape[0], 2)], dim=1)
        
        # Return the expanded 6-item sequence
        return landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, buildings_frame, targets

    def get_mmap_indices(self, i):
        mmap_idx = 0
        while i >= self.mmap_lens[mmap_idx]:
            i -= self.mmap_lens[mmap_idx]
            mmap_idx += 1
        return mmap_idx, i

    def __len__(self):
        return sum(self.mmap_lens)


class FdsDataModule(pl.LightningDataModule):
    """
    DataModule optimized for inference. Loads data from a single specific folder.
    """
    def __init__(self, dataset_dir: str='data', folder_name: str='A', batch_size: int=64, num_workers: int=0, val_batch_size: int=None,
                 target_mean: float=19.0, target_std: float=10.0):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.folder_name = folder_name  
        self.val_batch_size = val_batch_size if val_batch_size is not None else batch_size
        self.num_workers = num_workers
        self.norm = dict(target_mean=target_mean, target_std=target_std)   
        print(f"FdsDataModule configured for PREDICTION/INFERENCE ONLY.")

    def setup(self, stage: str):
        # Landsat normalization
        landsat_transform = transforms.Compose([
            transforms.Lambda(lambda x: x * 0.0000275 - 0.2),
            transforms.Lambda(lambda x: torch.clamp(x, 0.0, 0.3)),
            transforms.Lambda(lambda x: (x - 0.0) / (0.3 - 0.0)),
        ])
        
        # Nightlights scaling
        nl_transform = transforms.Lambda(lambda x: x / 65)
        
        # Building Transformation: Scale height (index 1) to 0-1 range based on assumed 20m max.
        bld_transform = transforms.Lambda(lambda x: torch.stack([
            x[:, 0, :, :],              # Presence probability
            torch.clamp(x[:, 1, :, :] / 20.0, 0, 1), # Scaled Height
            x[:, 2, :, :]               # Fractional building density
        ], dim=1))
        
        folder_to_load = [self.folder_name]

        if stage == "predict":
            self.predict_dataset = FdsDataset(self.dataset_dir, folder_to_load,
                                              landsat_transform=landsat_transform, 
                                              nl_transform=nl_transform,
                                              bld_transform=bld_transform, **self.norm)
        else:
            raise ValueError(f"Stage '{stage}' is not supported in this inference module.")

    def collate_fn(self, batch):
        """
        Custom collation to handle variable sequence lengths (LS/NL) 
        and fixed structural maps (Buildings).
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

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset, 
            batch_size=self.val_batch_size, 
            shuffle=False, 
            num_workers=self.num_workers, 
            collate_fn=self.collate_fn
        )

    def train_dataloader(self):
        raise NotImplementedError("This DataModule is for prediction/inference only.")
    
    def val_dataloader(self):
        raise NotImplementedError("This DataModule is for prediction/inference only.")

    def test_dataloader(self):
        raise NotImplementedError("This DataModule is for prediction/inference only. Use trainer.predict().")