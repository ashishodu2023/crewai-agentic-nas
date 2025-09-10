import torch
import numpy as np
import random
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Union
import logging

def set_random_seeds(seed: int):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_results(results: Dict[str, Any], filepath: Union[str, Path]):
    """Save results to JSON file"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, default=str)

def load_results(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Load results from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

def save_model(model: torch.nn.Module, filepath: Union[str, Path]):
    """Save PyTorch model"""
    torch.save(model.state_dict(), filepath)

def load_model(model: torch.nn.Module, filepath: Union[str, Path]) -> torch.nn.Module:
    """Load PyTorch model"""
    model.load_state_dict(torch.load(filepath))
    return model

class NASLogger:
    """Custom logger for NAS experiments"""
    
    def __init__(self, log_dir: str, experiment_name: str):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.metrics_log = []
        
    def log_architecture_result(self, arch_id: str, metrics: Dict[str, Any]):
        """Log architecture evaluation results"""
        log_entry = {
            'timestamp': time.time(),
            'architecture_id': arch_id,
            'metrics': metrics
        }
        self.metrics_log.append(log_entry)
        
    def save_log(self):
        """Save accumulated logs"""
        log_file = self.log_dir / f"{self.experiment_name}_metrics.json"
        save_results({'metrics_log': self.metrics_log}, log_file)
