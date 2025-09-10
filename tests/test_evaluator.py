import unittest
import torch
from unittest.mock import Mock, patch

from crewai_nas.core.evaluator import ArchitectureEvaluator, EvaluationResult
from crewai_nas.core.architecture import ArchitectureSpec, LayerSpec
from crewai_nas.datasets.data_loaders import DatasetManager

class TestEvaluator(unittest.TestCase):
    """Test architecture evaluator"""
    
    def setUp(self):
        """Setup test fixtures"""
        # Create a simple test architecture
        self.test_layers = [
            LayerSpec('conv2d', {'in_channels': 3, 'out_channels': 16, 'kernel_size': 3, 'padding': 1}),
            LayerSpec('relu', {}),
            LayerSpec('adaptiveavgpool2d', {'output_size': (1, 1)}),
            LayerSpec('flatten', {}),
            LayerSpec('linear', {'in_features': 16, 'out_features': 10})
        ]
        
        self.test_arch = ArchitectureSpec(
            layers=self.test_layers,
            connections=[(i, i+1) for i in range(len(self.test_layers)-1)],
            input_shape=(3, 32, 32),
            num_classes=10
        )
        
        # Mock dataset manager to avoid downloading data in tests
        self.mock_dataset_manager = Mock(spec=DatasetManager)
        
        # Create mock data loaders
        mock_dataset = [(torch.randn(2, 3, 32, 32), torch.randint(0, 10, (2,))) for _ in range(5)]
        self.mock_dataset_manager.get_dataloaders.return_value = (mock_dataset, mock_dataset)
        
        self.evaluator = ArchitectureEvaluator(dataset_manager=self.mock_dataset_manager, device='cpu')
    
    def test_evaluation_result_creation(self):
        """Test evaluation result data structure"""
        result = EvaluationResult(
            accuracy=0.85,
            val_loss=0.5,
            train_loss=0.3,
            num_params=1000,
            model_size_mb=4.0,
            flops_estimate=1e6,
            training_time=10.0,
            inference_time=0.01,
            memory_usage=100.0,
            convergence_epoch=5
        )
        
        self.assertEqual(result.accuracy, 0.85)
        self.assertGreater(result.get_efficiency_score(), 0)
        
        result_dict = result.to_dict()
        self.assertIn('efficiency_score', result_dict)
    
    @patch('crewai_nas.core.evaluator.DatasetManager')
    def test_evaluator_initialization(self, mock_dataset_manager_class):
        """Test evaluator initialization"""
        evaluator = ArchitectureEvaluator(device='cpu')
        self.assertEqual(evaluator.device, 'cpu')
        self.assertIsNotNone(evaluator.dataset_manager)
    
    def test_architecture_evaluation(self):
        """Test architecture evaluation process"""
        # This test might be slow, so we use very few epochs
        result = self.evaluator.evaluate(self.test_arch, epochs=1, quick_eval=True)
        
        self.assertIsInstance(result, EvaluationResult)
        self.assertGreaterEqual(result.accuracy, 0.0)
        self.assertLessEqual(result.accuracy, 1.0)
        self.assertGreater(result.num_params, 0)