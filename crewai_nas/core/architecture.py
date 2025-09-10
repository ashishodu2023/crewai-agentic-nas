from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
import json
import hashlib

@dataclass
class LayerSpec:
    """Individual layer specification"""
    type: str
    params: Dict[str, Any]
    name: Optional[str] = None
    
    def __post_init__(self):
        if self.name is None:
            self.name = f"{self.type}_{id(self)}"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LayerSpec':
        return cls(**data)

@dataclass
class ArchitectureSpec:
    """Complete architecture specification"""
    layers: List[LayerSpec]
    connections: List[Tuple[int, int]]
    input_shape: Tuple[int, ...]
    num_classes: int
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        
        # Generate architecture hash for identification
        self.metadata['arch_id'] = self._generate_hash()
    
    def _generate_hash(self) -> str:
        """Generate unique hash for architecture"""
        arch_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.md5(arch_str.encode()).hexdigest()[:8]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'layers': [layer.to_dict() for layer in self.layers],
            'connections': self.connections,
            'input_shape': self.input_shape,
            'num_classes': self.num_classes,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ArchitectureSpec':
        layers = [LayerSpec.from_dict(layer_data) for layer_data in data['layers']]
        return cls(
            layers=layers,
            connections=data['connections'],
            input_shape=tuple(data['input_shape']),
            num_classes=data['num_classes'],
            metadata=data.get('metadata', {})
        )
    
    def get_param_count_estimate(self) -> int:
        """Estimate parameter count"""
        total_params = 0
        current_channels = self.input_shape[0]
        
        for layer in self.layers:
            if layer.type == 'conv2d':
                in_ch = layer.params['in_channels']
                out_ch = layer.params['out_channels']
                kernel_size = layer.params['kernel_size']
                total_params += in_ch * out_ch * kernel_size * kernel_size + out_ch
                current_channels = out_ch
            elif layer.type == 'linear':
                in_feat = layer.params['in_features']
                out_feat = layer.params['out_features']
                total_params += in_feat * out_feat + out_feat
        
        return total_params