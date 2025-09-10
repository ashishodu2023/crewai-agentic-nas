import os
from typing import Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

@dataclass
class DatasetConfig:
    """Dataset configuration"""
    name: str = 'cifar10'
    batch_size: int = 128
    num_workers: int = 2
    download: bool = True
    data_root: str = './data'

@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 5
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    quick_eval_batches: int = 50
    quick_val_batches: int = 20

@dataclass
class SearchConfig:
    """Search space configuration"""
    min_layers: int = 2
    max_layers: int = 6
    conv_channels: List[int] = None
    kernel_sizes: List[int] = None
    max_params: int = 10_000_000
    max_flops: float = 1e9

    def __post_init__(self):
        if self.conv_channels is None:
            self.conv_channels = [32, 64, 128, 256, 512]
        if self.kernel_sizes is None:
            self.kernel_sizes = [3, 5, 7]

@dataclass
class NASConfig:
    """Main NAS configuration"""
    project_name: str = "crewai_nas"
    experiment_name: str = "cifar10_search"
    output_dir: str = "./outputs"
    device: str = "cuda"
    random_seed: int = 42
    iterations: int = 5
    population_size: int = 10
    
    dataset: DatasetConfig = None
    training: TrainingConfig = None
    search: SearchConfig = None
    
    def __post_init__(self):
        if self.dataset is None:
            self.dataset = DatasetConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.search is None:
            self.search = SearchConfig()
        
        # Create output directory
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

# Global config instance
config = NASConfig()