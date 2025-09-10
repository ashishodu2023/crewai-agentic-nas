import unittest
from crewai_nas.core.generator import RandomArchitectureGenerator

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

if __name__ == '__main__':
    unittest.main()
