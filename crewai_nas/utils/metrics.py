import torch
import numpy as np
from typing import Dict, Any, List, Tuple
from ..core.architecture import ArchitectureSpec

class MetricsCalculator:
    """Calculate various architecture metrics"""
    
    def __init__(self):
        pass
    
    def estimate_flops(self, arch_spec: ArchitectureSpec) -> float:
        """Estimate FLOPS for an architecture"""
        flops = 0
        current_shape = list(arch_spec.input_shape)  # [C, H, W]
        
        for layer in arch_spec.layers:
            if layer.type == 'conv2d':
                params = layer.params
                in_ch = params['in_channels']
                out_ch = params['out_channels']
                kernel_size = params['kernel_size']
                stride = params.get('stride', 1)
                padding = params.get('padding', 0)
                
                # Calculate output dimensions
                h_out = (current_shape[1] + 2 * padding - kernel_size) // stride + 1
                w_out = (current_shape[2] + 2 * padding - kernel_size) // stride + 1
                
                # FLOPS = output_elements * (kernel_ops + bias)
                kernel_ops = in_ch * kernel_size * kernel_size
                output_elements = out_ch * h_out * w_out
                layer_flops = output_elements * kernel_ops
                
                flops += layer_flops
                current_shape = [out_ch, h_out, w_out]
                
            elif layer.type == 'linear':
                params = layer.params
                in_feat = params['in_features']
                out_feat = params['out_features']
                flops += in_feat * out_feat
                
            elif layer.type in ['maxpool2d', 'avgpool2d']:
                params = layer.params
                kernel_size = params['kernel_size']
                stride = params.get('stride', kernel_size)
                
                h_out = current_shape[1] // stride
                w_out = current_shape[2] // stride
                current_shape = [current_shape[0], h_out, w_out]
                
            elif layer.type == 'adaptiveavgpool2d':
                params = layer.params
                output_size = params['output_size']
                if isinstance(output_size, (list, tuple)):
                    current_shape = [current_shape[0], output_size[0], output_size[1]]
                else:
                    current_shape = [current_shape[0], output_size, output_size]
        
        return flops
    
    def calculate_model_complexity(self, arch_spec: ArchitectureSpec) -> Dict[str, float]:
        """Calculate various complexity metrics"""
        param_count = arch_spec.get_param_count_estimate()
        flops = self.estimate_flops(arch_spec)
        depth = len([layer for layer in arch_spec.layers 
                    if layer.type in ['conv2d', 'linear']])
        
        return {
            'param_count': param_count,
            'flops': flops,
            'depth': depth,
            'complexity_score': np.log10(param_count) + np.log10(flops + 1)
        }
    
    def calculate_efficiency_metrics(self, 
                                   accuracy: float,
                                   param_count: int,
                                   flops: float,
                                   inference_time: float) -> Dict[str, float]:
        """Calculate efficiency metrics"""
        return {
            'accuracy_per_param': accuracy / max(param_count / 1e6, 0.001),  # Accuracy per million params
            'accuracy_per_flop': accuracy / max(flops / 1e9, 0.001),         # Accuracy per GFLOP
            'accuracy_per_ms': accuracy / max(inference_time * 1000, 0.001), # Accuracy per ms
            'param_efficiency': param_count / max(accuracy, 0.001),          # Params needed per accuracy point
            'compute_efficiency': flops / max(accuracy, 0.001)               # FLOPs needed per accuracy point
        }
