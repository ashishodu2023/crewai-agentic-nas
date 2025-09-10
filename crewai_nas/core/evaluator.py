import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
from ..core.architecture import ArchitectureSpec
from ..core.network import DynamicNetwork
from ..datasets.data_loaders import DatasetManager
from ..utils.metrics import MetricsCalculator
from ..config.settings import config

@dataclass
class EvaluationResult:
    """Container for evaluation results"""
    accuracy: float
    val_loss: float
    train_loss: float
    num_params: int
    model_size_mb: float
    flops_estimate: float
    training_time: float
    inference_time: float
    memory_usage: float
    convergence_epoch: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'accuracy': self.accuracy,
            'val_loss': self.val_loss,
            'train_loss': self.train_loss,
            'num_params': self.num_params,
            'model_size_mb': self.model_size_mb,
            'flops_estimate': self.flops_estimate,
            'training_time': self.training_time,
            'inference_time': self.inference_time,
            'memory_usage': self.memory_usage,
            'convergence_epoch': self.convergence_epoch,
            'efficiency_score': self.get_efficiency_score()
        }
    
    def get_efficiency_score(self) -> float:
        """Calculate efficiency score (accuracy per parameter)"""
        if self.num_params == 0:
            return 0.0
        return self.accuracy / (self.num_params / 1e6)  # Accuracy per million parameters

class ArchitectureEvaluator:
    """Evaluates neural network architectures"""
    
    def __init__(self, 
                 dataset_manager: Optional[DatasetManager] = None,
                 device: Optional[str] = None):
        self.device = device or config.device
        if torch.cuda.is_available() and self.device == 'cuda':
            self.device = 'cuda'
        else:
            self.device = 'cpu'
            
        self.dataset_manager = dataset_manager or DatasetManager()
        self.metrics_calc = MetricsCalculator()
        
    def evaluate(self, 
                arch_spec: ArchitectureSpec,
                epochs: Optional[int] = None,
                quick_eval: bool = True) -> EvaluationResult:
        """Evaluate a single architecture"""
        epochs = epochs or config.training.epochs
        
        try:
            # Create model
            model = DynamicNetwork(arch_spec).to(self.device)
            
            # Get data loaders
            train_loader, val_loader = self.dataset_manager.get_dataloaders()
            
            # Setup training
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(
                model.parameters(), 
                lr=config.training.learning_rate,
                weight_decay=config.training.weight_decay
            )
            
            # Training metrics
            start_time = time.time()
            train_losses = []
            val_losses = []
            best_val_loss = float('inf')
            patience_counter = 0
            convergence_epoch = epochs
            
            # Training loop
            for epoch in range(epochs):
                # Training phase
                model.train()
                train_loss = 0.0
                train_batches = 0
                
                for i, (inputs, labels) in enumerate(train_loader):
                    if quick_eval and i >= config.training.quick_eval_batches:
                        break
                    
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item()
                    train_batches += 1
                
                avg_train_loss = train_loss / max(train_batches, 1)
                train_losses.append(avg_train_loss)
                
                # Validation phase
                val_loss, val_acc = self._validate(model, val_loader, criterion, quick_eval)
                val_losses.append(val_loss)
                
                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= config.training.early_stopping_patience:
                        convergence_epoch = epoch + 1
                        break
            
            training_time = time.time() - start_time
            
            # Final evaluation
            final_val_loss, final_accuracy = self._validate(model, val_loader, criterion, quick_eval)
            
            # Performance metrics
            inference_time = self._measure_inference_time(model, val_loader)
            memory_usage = self._measure_memory_usage(model)
            flops = self.metrics_calc.estimate_flops(arch_spec)
            
            return EvaluationResult(
                accuracy=final_accuracy,
                val_loss=final_val_loss,
                train_loss=train_losses[-1] if train_losses else float('inf'),
                num_params=model.get_param_count(),
                model_size_mb=model.get_model_size_mb(),
                flops_estimate=flops,
                training_time=training_time,
                inference_time=inference_time,
                memory_usage=memory_usage,
                convergence_epoch=convergence_epoch
            )
            
        except Exception as e:
            # Return failed evaluation
            return EvaluationResult(
                accuracy=0.0,
                val_loss=float('inf'),
                train_loss=float('inf'),
                num_params=float('inf'),
                model_size_mb=0.0,
                flops_estimate=float('inf'),
                training_time=0.0,
                inference_time=0.0,
                memory_usage=0.0,
                convergence_epoch=0
            )
    
    def _validate(self, model, val_loader, criterion, quick_eval: bool = True) -> Tuple[float, float]:
        """Validate model and return loss and accuracy"""
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        val_batches = 0
        
        with torch.no_grad():
            for i, (inputs, labels) in enumerate(val_loader):
                if quick_eval and i >= config.training.quick_val_batches:
                    break
                
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                val_batches += 1
        
        avg_val_loss = val_loss / max(val_batches, 1)
        accuracy = correct / max(total, 1)
        
        return avg_val_loss, accuracy
    
    def _measure_inference_time(self, model, val_loader) -> float:
        """Measure average inference time per sample"""
        model.eval()
        times = []
        
        with torch.no_grad():
            for i, (inputs, labels) in enumerate(val_loader):
                if i >= 10:  # Measure on first 10 batches
                    break
                
                inputs = inputs.to(self.device)
                start_time = time.time()
                _ = model(inputs)
                end_time = time.time()
                
                batch_time = (end_time - start_time) / inputs.size(0)
                times.append(batch_time)
        
        return sum(times) / len(times) if times else 0.0
    
    def _measure_memory_usage(self, model) -> float:
        """Measure model memory usage in MB"""
        if torch.cuda.is_available() and self.device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            # Forward pass to measure peak memory
            dummy_input = torch.randn(1, *model.arch_spec.input_shape).to(self.device)
            _ = model(dummy_input)
            
            peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)
            torch.cuda.empty_cache()
            
            return peak_memory
        else:
            return 0.0