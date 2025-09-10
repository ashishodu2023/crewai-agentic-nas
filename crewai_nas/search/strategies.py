from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import random
from core.architecture import ArchitectureSpec
from core.evaluator import EvaluationResult

class SearchStrategy(ABC):
    """Base class for search strategies"""
    
    @abstractmethod
    def select_candidates(self, 
                         population: List[ArchitectureSpec],
                         evaluations: List[EvaluationResult],
                         generation: int) -> List[ArchitectureSpec]:
        """Select candidates for next generation"""
        pass

class RandomSearchStrategy(SearchStrategy):
    """Random search strategy"""
    
    def select_candidates(self, 
                         population: List[ArchitectureSpec],
                         evaluations: List[EvaluationResult],
                         generation: int) -> List[ArchitectureSpec]:
        """Randomly select from population"""
        return random.sample(population, min(len(population), 5))

class EvolutionarySearchStrategy(SearchStrategy):
    """Evolutionary search strategy"""
    
    def __init__(self, 
                 selection_pressure: float = 0.7,
                 mutation_rate: float = 0.1,
                 crossover_rate: float = 0.8):
        self.selection_pressure = selection_pressure
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
    
    def select_candidates(self, 
                         population: List[ArchitectureSpec],
                         evaluations: List[EvaluationResult],
                         generation: int) -> List[ArchitectureSpec]:
        """Select based on fitness and apply genetic operations"""
        
        # Sort by fitness (efficiency score)
        fitness_scores = [eval_result.get_efficiency_score() for eval_result in evaluations]
        sorted_indices = np.argsort(fitness_scores)[::-1]  # Descending order
        
        # Select top performers
        elite_count = int(len(population) * self.selection_pressure)
        elite_indices = sorted_indices[:elite_count]
        
        selected = []
        
        # Keep elite architectures
        for idx in elite_indices[:2]:  # Keep top 2
            selected.append(population[idx])
        
        # Generate offspring through crossover and mutation
        while len(selected) < 5:
            if len(elite_indices) >= 2 and random.random() < self.crossover_rate:
                # Crossover
                parent1_idx = random.choice(elite_indices)
                parent2_idx = random.choice(elite_indices)
                offspring = self._crossover(population[parent1_idx], population[parent2_idx])
            else:
                # Mutation
                parent_idx = random.choice(elite_indices)
                offspring = self._mutate(population[parent_idx])
            
            selected.append(offspring)
        
        return selected[:5]
    
    def _crossover(self, parent1: ArchitectureSpec, parent2: ArchitectureSpec) -> ArchitectureSpec:
        """Create offspring through crossover"""
        # Simple layer-wise crossover
        min_layers = min(len(parent1.layers), len(parent2.layers))
        crossover_point = random.randint(1, min_layers - 1)
        
        new_layers = parent1.layers[:crossover_point] + parent2.layers[crossover_point:]
        new_connections = [(i, i + 1) for i in range(len(new_layers) - 1)]
        
        return ArchitectureSpec(
            layers=new_layers,
            connections=new_connections,
            input_shape=parent1.input_shape,
            num_classes=parent1.num_classes
        )
    
    def _mutate(self, architecture: ArchitectureSpec) -> ArchitectureSpec:
        """Mutate an architecture"""
        new_layers = architecture.layers.copy()
        
        if random.random() < self.mutation_rate and new_layers:
            # Mutate a random layer
            layer_idx = random.randint(0, len(new_layers) - 1)
            layer = new_layers[layer_idx]
            
            if layer.type == 'conv2d':
                # Mutate output channels
                new_params = layer.params.copy()
                current_channels = new_params['out_channels']
                mutation_factor = random.uniform(0.5, 2.0)
                new_channels = int(current_channels * mutation_factor)
                new_channels = max(16, min(512, new_channels))  # Clamp values
                new_params['out_channels'] = new_channels
                
                from core.architecture import LayerSpec
                new_layers[layer_idx] = LayerSpec(layer.type, new_params)
        
        return ArchitectureSpec(
            layers=new_layers,
            connections=architecture.connections,
            input_shape=architecture.input_shape,
            num_classes=architecture.num_classes
        )