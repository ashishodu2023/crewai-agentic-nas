import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from typing import Tuple, Optional, Dict, Any
import logging
from ..config.settings import config

class DatasetManager:
    """Manages dataset loading and preprocessing"""
    
    def __init__(self, dataset_config: Optional[Dict[str, Any]] = None):
        self.config = dataset_config or config.dataset
        self.logger = logging.getLogger(__name__)
        
        # Dataset registry
        self.dataset_registry = {
            'cifar10': self._load_cifar10,
            'cifar100': self._load_cifar100,
            'imagenet': self._load_imagenet,
            'mnist': self._load_mnist
        }
    
    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """Get train and validation data loaders"""
        if self.config.name not in self.dataset_registry:
            raise ValueError(f"Dataset {self.config.name} not supported")
        
        return self.dataset_registry[self.config.name]()
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get dataset metadata"""
        info_map = {
            'cifar10': {
                'input_shape': (3, 32, 32),
                'num_classes': 10,
                'class_names': ['plane', 'car', 'bird', 'cat', 'deer', 
                              'dog', 'frog', 'horse', 'ship', 'truck']
            },
            'cifar100': {
                'input_shape': (3, 32, 32),
                'num_classes': 100,
                'class_names': None
            },
            'mnist': {
                'input_shape': (1, 28, 28),
                'num_classes': 10,
                'class_names': [str(i) for i in range(10)]
            }
        }
        
        return info_map.get(self.config.name, {})
    
    def _load_cifar10(self) -> Tuple[DataLoader, DataLoader]:
        """Load CIFAR-10 dataset"""
        # Data augmentation for training
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(32, padding=4),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        # Simple normalization for validation
        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        train_dataset = torchvision.datasets.CIFAR10(
            root=self.config.data_root,
            train=True,
            download=self.config.download,
            transform=train_transform
        )
        
        val_dataset = torchvision.datasets.CIFAR10(
            root=self.config.data_root,
            train=False,
            download=self.config.download,
            transform=val_transform
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def _load_cifar100(self) -> Tuple[DataLoader, DataLoader]:
        """Load CIFAR-100 dataset"""
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        
        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        
        train_dataset = torchvision.datasets.CIFAR100(
            root=self.config.data_root, train=True, download=self.config.download, transform=train_transform)
        val_dataset = torchvision.datasets.CIFAR100(
            root=self.config.data_root, train=False, download=self.config.download, transform=val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=self.config.num_workers)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False, num_workers=self.config.num_workers)
        
        return train_loader, val_loader
    
    def _load_mnist(self) -> Tuple[DataLoader, DataLoader]:
        """Load MNIST dataset"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = torchvision.datasets.MNIST(
            root=self.config.data_root, train=True, download=self.config.download, transform=transform)
        val_dataset = torchvision.datasets.MNIST(
            root=self.config.data_root, train=False, download=self.config.download, transform=transform)
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=self.config.num_workers)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False, num_workers=self.config.num_workers)
        
        return train_loader, val_loader

    def _load_imagenet(self) -> Tuple[DataLoader, DataLoader]:
        """Load ImageNet dataset (placeholder)"""
        self.logger.warning("ImageNet dataset is not implemented yet. Using CIFAR-10 as a placeholder.")
        return self._load_cifar10()