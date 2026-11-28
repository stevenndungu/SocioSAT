import pytorch_lightning as pl
import os
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
from mmap_ninja.ragged import RaggedMmap

class RandomFlips:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, landsat_img, nl_img):
        if torch.rand(1) < self.p:
            landsat_img = transforms.functional.hflip(landsat_img)
            if len(nl_img) > 0:
                nl_img = transforms.functional.hflip(nl_img)
        if torch.rand(1) < self.p:
            landsat_img = transforms.functional.vflip(landsat_img)
            if len(nl_img) > 0:
                nl_img = transforms.functional.vflip(nl_img)
        return landsat_img, nl_img

class DropFrames:
    def __init__(self, drop_prob=0.5, always_keep_one=False):

        if type(drop_prob) == float:
            self.drop_prob = lambda x: drop_prob
        else:
            self.drop_prob = drop_prob

        self.always_keep_one = always_keep_one

    def __call__(self, frames, time_stamps):
        n_frames = frames.shape[0]

        # If there is less than two frames, return the input
        if n_frames <= 1:
            return frames, time_stamps

        # Generate a mask to randomly drop frames
        mask = torch.rand(n_frames) < self.drop_prob(n_frames)

        if self.always_keep_one:
            # Ensure that at least one random frame is kept
            if (~mask).sum() == 0:
                mask[-1] = False

        # Apply the mask
        frames = frames[~mask]
        time_stamps = time_stamps[~mask]

        return frames, time_stamps

class DhsDataset(torch.utils.data.Dataset):
    """
    Dataset class for the DHS dataset

    Assumes that the MMAPs contain the following data:
    - Landsat images
    - Landsat dates
    - Nightlights images
    - Nightlights years
    - Targets
    
    """
    def __init__(self, samples_dir, folds, landsat_transform=None, nl_transform=None, both_transform=None, landsat_drop_prob=None, nl_drop_prob=None):
        folds = ['C','D']
        self.landsat_mmaps = []
        self.landsat_dates_mmaps = []
        self.nl_mmaps = []
        self.nl_years_mmaps = []
        self.targets_mmaps = []
        self.target_dates_mmaps = []
        self.mmap_lens = []

        for fold in folds:
            self.landsat_mmaps.append(RaggedMmap(os.path.join(samples_dir, fold, 'landsat')))
            self.landsat_dates_mmaps.append(RaggedMmap(os.path.join(samples_dir, fold, 'landsat_dates')))
            self.nl_mmaps.append(RaggedMmap(os.path.join(samples_dir, fold, 'nl')))
            self.nl_years_mmaps.append(RaggedMmap(os.path.join(samples_dir, fold, 'nl_years')))
            self.targets_mmaps.append(RaggedMmap(os.path.join(samples_dir, fold, 'targets')))
            self.target_dates_mmaps.append(RaggedMmap(os.path.join(samples_dir, fold, 'target_dates')))
            self.mmap_lens.append(len(self.landsat_mmaps[-1]))

            # self.landsat_mmaps = self.landsat_mmaps[-1][0:100]
            # self.landsat_dates_mmaps = self.landsat_dates_mmaps[-1][0:100]
            # self.nl_mmaps = self.nl_mmaps[-1][0:100]
            # self.nl_years_mmaps = self.nl_years_mmaps[-1][0:100]
            # self.targets_mmaps = self.targets_mmaps[-1][0:100]
            # self.target_dates_mmaps = self.target_dates_mmaps[-1][0:100]


            # Check that the MMAPs have the same length
            assert len(self.landsat_mmaps[-1]) == len(self.landsat_dates_mmaps[-1]) == \
                len(self.nl_mmaps[-1]) == len(self.nl_years_mmaps[-1]) == \
                len(self.targets_mmaps[-1]) == len(self.target_dates_mmaps[-1]), 'MMAPs contain different amount of samples'
            #break # SN edit: Only use the first fold for now
        
        self.landsat_transform = landsat_transform
        self.nl_transform = nl_transform
        self.both_transform = both_transform

        # Setup frame dropout
        if landsat_drop_prob is not None:
            self.landsat_drop = DropFrames(drop_prob=landsat_drop_prob, always_keep_one=True)
        else:
            self.landsat_drop = None
        if nl_drop_prob is not None:
            self.nl_drop = DropFrames(drop_prob=nl_drop_prob, always_keep_one=True)
        else:
            self.nl_drop = None

    def __getitem__(self, i):

        # Get the index of the MMAP that contains the sample
        mmap_idx, i = self.get_mmap_indices(i)

        # Load data from MMAPs
        landsat_frames = torch.from_numpy(self.landsat_mmaps[mmap_idx][i].astype(np.float32))
        landsat_time_stamps = torch.from_numpy(self.landsat_dates_mmaps[mmap_idx][i].astype(np.float16))
        nl_frames = torch.from_numpy(self.nl_mmaps[mmap_idx][i].astype(np.float32))
        nl_years = torch.from_numpy(self.nl_years_mmaps[mmap_idx][i].astype(np.float16))
        targets = torch.tensor(self.targets_mmaps[mmap_idx][i].astype(np.float32))
        target_time_stamp = torch.tensor(self.target_dates_mmaps[mmap_idx][i].astype(np.float16))
        
        assert len(landsat_frames) == len(landsat_time_stamps), f'Landsat frames: {len(landsat_frames)}, Landsat dates: {len(landsat_time_stamps)}'
        assert len(nl_frames) == len(nl_years), f'NL frames: {len(nl_frames)}, NL dates: {len(nl_years)}'
        assert len(targets) == len(target_time_stamp), f'Target frames: {len(targets)}, Target dates: {len(target_time_stamp)}'

        # mean = 32.170403
        # std = 19.450936
        # mean = 22.654900
        # std = 12.380508

        # Normalize the IWI targets
        # targets[0] = (targets[0] - mean) / std

        # Apply frame dropout
        if self.landsat_drop:
            landsat_frames, landsat_time_stamps = self.landsat_drop(landsat_frames, landsat_time_stamps)
        if self.nl_drop:
            nl_frames, nl_years = self.nl_drop(nl_frames, nl_years)

        # Apply transforms
        if self.landsat_transform:
            landsat_frames = self.landsat_transform(landsat_frames)
        if self.nl_transform:
            nl_frames = self.nl_transform(nl_frames)
        if self.both_transform:
            landsat_frames, nl_frames = self.both_transform(landsat_frames, nl_frames)

        # Rescale the time_stamps from target_year
        target_year = target_time_stamp[0]
        # landsat_time_stamps[:, 0] = (target_year - 1990) / 30 - landsat_time_stamps[:, 0]
        # nl_years = (target_year - nl_years) / 30

        landsat_time_stamps[:, 0] = (target_year - 2023) / 2 - landsat_time_stamps[:, 0]
        nl_years = (target_year - nl_years) / 2
        
        # Add month and hour to nl_years (T) -> (T, 3).
        # Assume zero for now
        nl_time_stamps = torch.cat([nl_years.unsqueeze(1), torch.zeros(nl_years.shape[0], 2)], dim=1)
        
        return landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, targets

    def get_mmap_indices(self, i):
        # Get the index of the MMAP that contains the sample
        mmap_idx = 0
        while i >= self.mmap_lens[mmap_idx]:  # len(self.landsat_mmaps[mmap_idx]):
            i -= self.mmap_lens[mmap_idx]  # len(self.landsat_mmaps[mmap_idx])
            mmap_idx += 1
        
        return mmap_idx, i

    def __len__(self):
        # Return the sum of all the MMAP lengths
        return sum(self.mmap_lens)

class DhsOotsDataset(DhsDataset):
    """
    Special dataset class for the DHS dataset that handles the OOTS experiment
    This isn't the most elegant solution, but it works
    """

    def __init__(self, samples_dir, fold, set_type, landsat_transform=None, nl_transform=None, both_transform=None, landsat_drop_prob=None, nl_drop_prob=None):
        super().__init__(samples_dir, fold, landsat_transform, nl_transform, both_transform, landsat_drop_prob, nl_drop_prob)

        # The same fold is used for train and val
        # This ensures that 80% of the data is used for training and 20% for validation
        # For test/predict, the fold is used as is
        if set_type == 'train':
            self.mmap_lens = [int(x * 0.8) for x in self.mmap_lens]
        elif set_type == 'val':
            self.mmap_lens = [int(x * 0.2) for x in self.mmap_lens]
            self.get_mmap_indices = self._get_val_mmap_indices

    def _get_val_mmap_indices(self, i):
        # Get the index of the MMAP that contains the sample
        mmap_idx = 0
        while i >= self.mmap_lens[mmap_idx]:
            i -= self.mmap_lens[mmap_idx]
            mmap_idx += 1
        
        # The validation set is the last 20% of the data. Therefore, the index is negative
        return mmap_idx, -i


class DhsDataModule(pl.LightningDataModule):
    """
    Data module for the Landsat dataset
    """

    def __init__(self, dataset_dir: str='data', fold: str='A', batch_size: int=64, num_workers: int=0, val_batch_size: int=None, oots: bool=False):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size if val_batch_size is not None else batch_size
        self.num_workers = num_workers
        self.oots = oots

        # Select three folds for training, one for validation, and one for testing
        if not self.oots:
            self.train_fold, self.val_fold, self.test_fold = self._get_folds(fold)
        else:
            self.train_fold, self.val_fold, self.test_fold = self._get_oots_folds(fold)

    def _get_folds(self, test_fold):
        """
        Get the train, validation, and test folds
        """
        fold_names = 'ABCDE'
        i = fold_names.find(test_fold)
        train_fold = [fold_names[(i+2) % 5], fold_names[(i+3) % 5], fold_names[(i+4) % 5]]
        val_fold = [fold_names[(i+1) % 5]]
        test_fold = [test_fold]

        return train_fold, val_fold, test_fold

    def _get_oots_folds(self, test_fold):
        """
        Get the train, validation, and test folds for the OOTS experiment
        """
        fold_names = '0ABCDE'
        i = fold_names.find(test_fold)

        # Use the same folds for both train and val. The split will be handled in DhsOotsDataset
        train_fold = fold_names[:i]
        val_fold = train_fold

        return train_fold, val_fold, test_fold

    def setup(self, stage: str):
        """
        Creates the train, validation, and test datasets
        @param stage: The stage of training (fit, test, predict)
        """

        landsat_transform = transforms.Compose([
            transforms.Lambda(lambda x: x * 0.0000275 - 0.2),
            transforms.Lambda(lambda x: torch.clamp(x, 0.0, 0.3)),
            transforms.Lambda(lambda x: (x - 0.0) / (0.3 - 0.0)),
        ])

        nl_transform = transforms.Lambda(lambda x: x / 65)

        # Assign train/val datasets for use in dataloaders
        if stage == "fit":

            # Calculate the drop probability to get avg_num_frames of frames on average
            avg_num_landsat_frames = 10
            avg_num_nl_frames = 5
            landsat_drop_prob = lambda x: 1 - min(1, avg_num_landsat_frames / x)
            nl_drop_prob = lambda x: 1 - min(1, avg_num_nl_frames / x)

            if not self.oots:
                self.train_dataset = DhsDataset(self.dataset_dir, self.train_fold,
                                            landsat_transform=landsat_transform, 
                                            nl_transform=nl_transform, 
                                            both_transform=RandomFlips(0.5),
                                            landsat_drop_prob=landsat_drop_prob,
                                            nl_drop_prob=nl_drop_prob)
                self.val_dataset = DhsDataset(self.dataset_dir, self.val_fold, landsat_transform=landsat_transform, nl_transform=nl_transform)
            else:
                self.train_dataset = DhsOotsDataset(self.dataset_dir, self.train_fold, 'train',
                                            landsat_transform=landsat_transform, 
                                            nl_transform=nl_transform, 
                                            both_transform=RandomFlips(0.5),
                                            landsat_drop_prob=landsat_drop_prob,
                                            nl_drop_prob=nl_drop_prob)
                self.val_dataset = DhsOotsDataset(self.dataset_dir, self.val_fold, 'val', landsat_transform=landsat_transform, nl_transform=nl_transform)
                
        elif stage == "test":
            # No need to use OOTS Dataset for test fold
            self.test_dataset = DhsDataset(self.dataset_dir, self.test_fold, landsat_transform=landsat_transform, nl_transform=nl_transform)
        else:
            # Not implemented
            raise NotImplementedError('Predict not implemented')

    def collate_fn(self, batch):
        """
        Custom collate function
        """

        landsat_frames = []
        landsat_time_stamps = []
        nl_frames = []
        nl_time_stamps = []
        targets = []

        for landsat_frames_i, landsat_time_stamps_i, nl_frames_i, nl_time_stamps_i, targets_i in batch:

            assert landsat_frames_i.shape[0] == landsat_time_stamps_i.shape[0], 'Different number of Landsat frames'
            assert nl_frames_i.shape[0] == nl_time_stamps_i.shape[0], 'Different number of NL frames'

            landsat_frames.append(landsat_frames_i)
            landsat_time_stamps.append(landsat_time_stamps_i)
            nl_frames.append(nl_frames_i)
            nl_time_stamps.append(nl_time_stamps_i)
            targets.append(targets_i)

        targets = torch.stack(targets)

        return landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, targets

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=self.collate_fn
        )
    
    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset, batch_size=self.val_batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=self.collate_fn
        )

    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_dataset, batch_size=self.val_batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=self.collate_fn
        )
