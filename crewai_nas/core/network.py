import torch
import torch.nn as nn
from typing import Dict, Any
from ..core.architecture import ArchitectureSpec, LayerSpec

class LayerFactory:
    """Factory for creating PyTorch layers"""
    
    @staticmethod
    def create_layer(layer_spec: LayerSpec) -> nn.Module:
        """Create PyTorch layer from specification"""
        layer_type = layer_spec.type
        params = layer_spec.params
        
        layer_map = {
            'conv2d': lambda p: nn.Conv2d(**p),
            'conv1d': lambda p: nn.Conv1d(**p),
            'linear': lambda p: nn.Linear(**p),
            'relu': lambda p: nn.ReLU(),
            'leaky_relu': lambda p: nn.LeakyReLU(negative_slope=p.get('negative_slope', 0.01)),
            'gelu': lambda p: nn.GELU(),
            'tanh': lambda p: nn.Tanh(),
            'sigmoid': lambda p: nn.Sigmoid(),
            'maxpool2d': lambda p: nn.MaxPool2d(**p),
            'avgpool2d': lambda p: nn.AvgPool2d(**p),
            'adaptiveavgpool2d': lambda p: nn.AdaptiveAvgPool2d(**p),
            'adaptivemaxpool2d': lambda p: nn.AdaptiveMaxPool2d(**p),
            'batchnorm2d': lambda p: nn.BatchNorm2d(**p),
            'batchnorm1d': lambda p: nn.BatchNorm1d(**p),
            'layernorm': lambda p: nn.LayerNorm(**p),
            'dropout': lambda p: nn.Dropout(p=p.get('p', 0.5)),
            'dropout2d': lambda p: nn.Dropout2d(p=p.get('p', 0.5)),
            'flatten': lambda p: nn.Flatten(),
            'identity': lambda p: nn.Identity(),
        }
        
        if layer_type not in layer_map:
            raise ValueError(f"Unknown layer type: {layer_type}")
        
        return layer_map[layer_type](params)

class DynamicNetwork(nn.Module):
    """Dynamically constructed neural network"""
    
    def __init__(self, arch_spec: ArchitectureSpec):
        super().__init__()
        self.arch_spec = arch_spec
        self.layers = nn.ModuleList()
        self.layer_names = []
        self._build_network()
    
    def _build_network(self):
        """Build network from architecture specification"""
        for layer_spec in self.arch_spec.layers:
            layer = LayerFactory.create_layer(layer_spec)
            self.layers.append(layer)
            self.layer_names.append(layer_spec.name)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network"""
        # Simple sequential execution (can be extended for complex connections)
        for layer in self.layers:
            x = layer(x)
        return x
    
    def get_layer_outputs(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get intermediate layer outputs for analysis"""
        outputs = {}
        current_x = x
        
        for layer, name in zip(self.layers, self.layer_names):
            current_x = layer(current_x)
            outputs[name] = current_x.clone()
        
        return outputs
    
    def get_param_count(self) -> int:
        """Get actual parameter count"""
        return sum(p.numel() for p in self.parameters())
    
    def get_model_size_mb(self) -> float:
        """Get model size in MB"""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / (1024 * 1024)