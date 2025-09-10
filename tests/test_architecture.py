import unittest
import tempfile
import json
from pathlib import Path

from crewai_nas.core.architecture import ArchitectureSpec, LayerSpec
from crewai_nas.core.network import DynamicNetwork
from crewai_nas.core.generator import RandomArchitectureGenerator

class TestArchitecture(unittest.TestCase):
    """Test architecture specification and network building"""
    
    def setUp(self):
        """Setup test fixtures"""
        self.input_shape = (3, 32, 32)
        self.num_classes = 10
        
        # Create a simple test architecture
        self.test_layers = [
            LayerSpec('conv2d', {'in_channels': 3, 'out_channels': 32, 'kernel_size': 3, 'padding': 1}),
            LayerSpec('relu', {}),
            LayerSpec('maxpool2d', {'kernel_size': 2}),
            LayerSpec('conv2d', {'in_channels': 32, 'out_channels': 64, 'kernel_size': 3, 'padding': 1}),
            LayerSpec('relu', {}),
            LayerSpec('adaptiveavgpool2d', {'output_size': (1, 1)}),
            LayerSpec('flatten', {}),
            LayerSpec('linear', {'in_features': 64, 'out_features': 10})
        ]
        
        self.test_arch = ArchitectureSpec(
            layers=self.test_layers,
            connections=[(i, i+1) for i in range(len(self.test_layers)-1)],
            input_shape=self.input_shape,
            num_classes=self.num_classes
        )
    
    def test_architecture_creation(self):
        """Test architecture specification creation"""
        self.assertEqual(len(self.test_arch.layers), 8)
        self.assertEqual(self.test_arch.input_shape, self.input_shape)
        self.assertEqual(self.test_arch.num_classes, self.num_classes)
        self.assertIn('arch_id', self.test_arch.metadata)
    
    def test_architecture_serialization(self):
        """Test architecture to/from dict conversion"""
        arch_dict = self.test_arch.to_dict()
        reconstructed_arch = ArchitectureSpec.from_dict(arch_dict)
        
        self.assertEqual(len(reconstructed_arch.layers), len(self.test_arch.layers))
        self.assertEqual(reconstructed_arch.input_shape, self.test_arch.input_shape)
        self.assertEqual(reconstructed_arch.num_classes, self.test_arch.num_classes)
    
    def test_network_building(self):
        """Test dynamic network construction"""
        network = DynamicNetwork(self.test_arch)
        
        self.assertEqual(len(network.layers), len(self.test_arch.layers))
        
        # Test parameter count
        param_count = network.get_param_count()
        self.assertGreater(param_count, 0)
    
    def test_network_forward_pass(self):
        """Test network forward pass"""
        import torch
        
        network = DynamicNetwork(self.test_arch)
        dummy_input = torch.randn(1, *self.input_shape)
        
        output = network(dummy_input)
        
        self.assertEqual(output.shape, (1, self.num_classes))
    
    def test_parameter_estimation(self):
        """Test parameter count estimation"""
        estimated_params = self.test_arch.get_param_count_estimate()
        
        network = DynamicNetwork(self.test_arch)
        actual_params = network.get_param_count()
        
        # Estimation should be close to actual (within 10%)
        relative_error = abs(estimated_params - actual_params) / actual_params
        self.assertLess(relative_error, 0.1)

class TestGenerator(unittest.TestCase):
    """Test architecture generators"""
    
    def setUp(self):
        self.generator = RandomArchitectureGenerator()
        self.input_shape = (3, 32, 32)
        self.num_classes = 10
    
    def test_random_generation(self):
        """Test random architecture generation"""
        arch = self.generator.generate(self.input_shape, self.num_classes)
        
        self.assertEqual(arch.input_shape, self.input_shape)
        self.assertEqual(arch.num_classes, self.num_classes)
        self.assertGreater(len(arch.layers), 0)
    
    def test_population_generation(self):
        """Test population generation"""
        population = self.generator.generate_population(
            self.input_shape, self.num_classes, population_size=5
        )
        
        self.assertEqual(len(population), 5)
        
        # Check that architectures are different
        arch_hashes = [arch.metadata['arch_id'] for arch in population]
        self.assertEqual(len(set(arch_hashes)), len(arch_hashes))  # All unique

if __name__ == '__main__':
    unittest.main()