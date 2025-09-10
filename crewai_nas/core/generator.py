import random
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from ..core.architecture import ArchitectureSpec, LayerSpec
from ..config.settings import config

class BaseArchitectureGenerator(ABC):
    """Base class for architecture generators"""
    
    def __init__(self, search_config: Optional[Dict[str, Any]] = None):
        self.search_config = search_config or config.search
    
    @abstractmethod
    def generate(self, input_shape: tuple, num_classes: int) -> ArchitectureSpec:
        """Generate a single architecture"""
        pass
    
    @abstractmethod
    def generate_population(self, 
                          input_shape: tuple, 
                          num_classes: int, 
                          population_size: int) -> List[ArchitectureSpec]:
        """Generate a population of architectures"""
        pass

class RandomArchitectureGenerator(BaseArchitectureGenerator):
    """Random architecture generator"""
    
    def __init__(self, search_config: Optional[Dict[str, Any]] = None):
        super().__init__(search_config)
        
    def generate(self, input_shape: tuple, num_classes: int) -> ArchitectureSpec:
        """Generate a random architecture"""
        layers = []
        current_channels = input_shape[0]
        current_spatial = input_shape[1:]  # (H, W)
        
        # Determine number of convolutional layers
        num_conv_layers = random.randint(
            self.search_config.min_layers, 
            self.search_config.max_layers
        )
        
        # Add convolutional layers
        for i in range(num_conv_layers):
            # Choose output channels
            out_channels = random.choice(self.search_config.conv_channels)
            kernel_size = random.choice(self.search_config.kernel_sizes)
            
            # Add convolution
            layers.append(LayerSpec(
                type='conv2d',
                params={
                    'in_channels': current_channels,
                    'out_channels': out_channels,
                    'kernel_size': kernel_size,
                    'stride': 1,
                    'padding': kernel_size // 2
                }
            ))
            
            # Add activation
            activation = random.choice(['relu', 'leaky_relu', 'gelu'])
            if activation == 'leaky_relu':
                layers.append(LayerSpec(
                    type='leaky_relu',
                    params={'negative_slope': 0.01}
                ))
            else:
                layers.append(LayerSpec(type=activation, params={}))
            
            # Optionally add batch normalization
            if random.random() < 0.7:
                layers.append(LayerSpec(
                    type='batchnorm2d',
                    params={'num_features': out_channels}
                ))
            
            # Add pooling (except for last conv layer)
            if i < num_conv_layers - 1 and random.random() < 0.8:
                pool_type = random.choice(['maxpool2d', 'avgpool2d'])
                layers.append(LayerSpec(
                    type=pool_type,
                    params={'kernel_size': 2, 'stride': 2}
                ))
                current_spatial = tuple(s // 2 for s in current_spatial)
            
            current_channels = out_channels
        
        # Add global pooling
        layers.append(LayerSpec(
            type='adaptiveavgpool2d',
            params={'output_size': (1, 1)}
        ))
        
        # Add flatten
        layers.append(LayerSpec(type='flatten', params={}))
        
        # Optionally add intermediate linear layers
        current_features = current_channels
        if random.random() < 0.3:
            hidden_size = random.choice([128, 256, 512])
            layers.append(LayerSpec(
                type='linear',
                params={'in_features': current_features, 'out_features': hidden_size}
            ))
            layers.append(LayerSpec(type='relu', params={}))
            
            if random.random() < 0.5:
                layers.append(LayerSpec(
                    type='dropout',
                    params={'p': random.choice([0.2, 0.3, 0.5])}
                ))
            
            current_features = hidden_size
        
        # Add final classifier
        layers.append(LayerSpec(
            type='linear',
            params={'in_features': current_features, 'out_features': num_classes}
        ))
        
        # Create connections (sequential for now)
        connections = [(i, i + 1) for i in range(len(layers) - 1)]
        
        return ArchitectureSpec(
            layers=layers,
            connections=connections,
            input_shape=input_shape,
            num_classes=num_classes
        )
    
    def generate_population(self, 
                          input_shape: tuple, 
                          num_classes: int, 
                          population_size: int) -> List[ArchitectureSpec]:
        """Generate a population of random architectures"""
        return [
            self.generate(input_shape, num_classes) 
            for _ in range(population_size)
        ]

class EvolutionaryGenerator(BaseArchitectureGenerator):
    """Evolutionary architecture generator"""
    
    def __init__(self, search_config: Optional[Dict[str, Any]] = None):
        super().__init__(search_config)
        self.mutation_rate = 0.1
        self.crossover_rate = 0.8
    
    def generate(self, input_shape: tuple, num_classes: int) -> ArchitectureSpec:
        # For initial generation, use random generator
        random_gen = RandomArchitectureGenerator(self.search_config)
        return random_gen.generate(input_shape, num_classes)
    
    def generate_population(self, 
                          input_shape: tuple, 
                          num_classes: int, 
                          population_size: int) -> List[ArchitectureSpec]:
        random_gen = RandomArchitectureGenerator(self.search_config)
        return random_gen.generate_population(input_shape, num_classes, population_size)
    
    def mutate(self, arch: ArchitectureSpec) -> ArchitectureSpec:
        """Mutate an architecture"""
        # Simple mutation: change a random layer parameter
        new_layers = arch.layers.copy()
        
        if new_layers and random.random() < self.mutation_rate:
            layer_idx = random.randint(0, len(new_layers) - 1)
            layer = new_layers[layer_idx]
            
            if layer.type == 'conv2d':
                # Mutate output channels
                new_params = layer.params.copy()
                new_params['out_channels'] = random.choice(self.search_config.conv_channels)
                new_layers[layer_idx] = LayerSpec(layer.type, new_params)
        
        return ArchitectureSpec(
            layers=new_layers,
            connections=arch.connections,
            input_shape=arch.input_shape,
            num_classes=arch.num_classes
        )
    
    def crossover(self, parent1: ArchitectureSpec, parent2: ArchitectureSpec) -> ArchitectureSpec:
        """Crossover between two architectures"""
        if random.random() > self.crossover_rate:
            return parent1
        
        # Simple crossover: take layers from both parents
        min_len = min(len(parent1.layers), len(parent2.layers))
        crossover_point = random.randint(1, min_len - 1)
        
        new_layers = parent1.layers[:crossover_point] + parent2.layers[crossover_point:]
        new_connections = [(i, i + 1) for i in range(len(new_layers) - 1)]
        
        return ArchitectureSpec(
            layers=new_layers,
            connections=new_connections,
            input_shape=parent1.input_shape,
            num_classes=parent1.num_classes
        )