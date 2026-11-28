import pytorch_lightning as pl
import os
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
from mmap_ninja.ragged import RaggedMmap

class MmapDataset(torch.utils.data.Dataset):
    """
    Dataset for the Landsat dataset

    Assumes that the data is stored in MMAP datasets with the following structure:
    - samples_dir/imgs
    """
    def __init__(self, samples_dir, img_transform=None, date_transfrom=None):
        self.img_mmap = RaggedMmap(os.path.join(samples_dir, 'imgs'))
        self.img_transform = img_transform

    def __getitem__(self, i):
        # Load data sample
        imgs = self.img_mmap[i]
        img = imgs[np.random.randint(len(imgs))]
        img = torch.from_numpy(img.astype(np.float32))

        # Apply transforms
        if self.img_transform:
            img = self.img_transform(img)
        
        return img

    def __len__(self):
        return len(self.img_mmap)

class MmapDataModule(pl.LightningDataModule):
    """
    Data module for the Landsat dataset
    """

    def __init__(self, dataset_dir: str = "data", batch_size: int = 64, num_workers: int = 0):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str):
        """
        Creates the train, validation, and test datasets
        @param stage: The stage of training (fit, test, predict)
        """

        # Assign train/val datasets for use in dataloaders
        if stage == "fit":

            transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.Lambda(lambda x: x * 0.0000275 - 0.2),
                transforms.Lambda(lambda x: torch.clamp(x, 0.0, 0.3)),
                transforms.Lambda(lambda x: (x - 0.0) / (0.3 - 0.0)),
            ])

            self.train_dataset = MmapDataset(os.path.join(self.dataset_dir, 'train'), img_transform=transform)

            val_transform = transforms.Compose([
                transforms.Lambda(lambda x: x * 0.0000275 - 0.2),
                transforms.Lambda(lambda x: torch.clamp(x, 0.0, 0.3)),
                transforms.Lambda(lambda x: (x - 0.0) / (0.3 - 0.0)),
            ])

            self.val_dataset = MmapDataset(os.path.join(self.dataset_dir, 'val'), img_transform=val_transform)
        else:
            # Not implemented
            raise NotImplementedError('Test and predict not implemented')


    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=False
        )
    
    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=False
        )