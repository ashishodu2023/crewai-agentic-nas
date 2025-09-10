# CrewAI Neural Architecture Search (NAS) Framework

A comprehensive framework for automated neural architecture search using CrewAI intelligent agents.

## 🚀 Features

- **Multi-Agent Architecture Search**: Specialized CrewAI agents for generation, evaluation, and optimization
- **Flexible Search Strategies**: Random, evolutionary, and Bayesian optimization approaches
- **Comprehensive Evaluation**: Accuracy, efficiency, parameter count, FLOPS, and timing metrics
- **Modular Design**: Easily extensible architecture components and search strategies
- **Multiple Datasets**: Support for CIFAR-10, CIFAR-100, MNIST, and custom datasets
- **Efficient Training**: Quick evaluation with early stopping and resource management

## 📁 Project Structure

```
crewai_nas/
├── __init__.py                 # Package initialization
├── main.py                     # Main entry point
├── config/
│   ├── __init__.py
│   └── settings.py            # Configuration management
├── core/
│   ├── __init__.py
│   ├── architecture.py        # Architecture specifications
│   ├── network.py             # Dynamic network building
│   ├── generator.py           # Architecture generators
│   └── evaluator.py           # Architecture evaluation
├── agents/
│   ├── __init__.py
│   └── nas_crew.py           # CrewAI agent orchestration
├── tools/
│   ├── __init__.py
│   └── nas_tools.py          # CrewAI tools for NAS
├── datasets/
│   ├── __init__.py
│   └── data_loaders.py       # Dataset management
├── search/
│   ├── __init__.py
│   ├── strategies.py         # Search strategies
│   └── optimizers.py         # Optimization algorithms
├── utils/
│   ├── __init__.py
│   ├── helpers.py            # Utility functions
│   ├── metrics.py            # Performance metrics
│   └── logging.py            # Logging configuration
└── tests/
    ├── __init__.py
    ├── test_architecture.py
    └── test_evaluator.py
```

## 🛠️ Installation

### From Source

```bash
git clone https://github.com/example/crewai-nas.git
cd crewai-nas
pip install -e .
```

### With Development Dependencies

```bash
pip install -e ".[dev]"
```

### With Experiment Tracking

```bash
pip install -e ".[tracking]"
```

## 🚀 Quick Start

### Basic Usage

```python
from crewai_nas import NASPipeline, NASConfig

# Create configuration
config = NASConfig(
    experiment_name="my_cifar10_search",
    iterations=5,
    population_size=10
)

# Initialize and run pipeline
pipeline = NASPipeline({'config': config})
results = pipeline.run_search()

# View results
print(f"Best accuracy: {results['summary']['best_accuracy_achieved']:.4f}")
```

### Custom Configuration

```python
from crewai_nas.config.settings import NASConfig, DatasetConfig, TrainingConfig

config = NASConfig(
    experiment_name="custom_search",
    iterations=10,
    dataset=DatasetConfig(
        name='cifar100',
        batch_size=256
    ),
    training=TrainingConfig(
        epochs=10,
        learning_rate=0.001,
        early_stopping_patience=3
    )
)
```

### Advanced Usage

```python
from crewai_nas import (
    NASPipeline, 
    EvolutionaryGenerator,
    BayesianOptimizer
)

# Use evolutionary search strategy
from crewai_nas.search.strategies import EvolutionarySearchStrategy

# Custom pipeline with evolutionary approach
pipeline = NASPipeline()
pipeline.generator = EvolutionaryGenerator()

results = pipeline.run_search()
```

## 🔧 Configuration

The framework uses a hierarchical configuration system:

```python
@dataclass
class NASConfig:
    project_name: str = "crewai_nas"
    experiment_name: str = "cifar10_search"
    iterations: int = 5
    population_size: int = 10
    device: str = "cuda"
    random_seed: int = 42
    
    dataset: DatasetConfig
    training: TrainingConfig  
    search: SearchConfig
```

See `config/settings.py` for complete configuration options.

## 🤖 CrewAI Agents

The framework uses three specialized agents:

1. **Architecture Generator Agent**: Creates diverse neural architectures
2. **Architecture Evaluator Agent**: Trains and evaluates architectures  
3. **Search Optimizer Agent**: Analyzes results and guides search strategy

## 📊 Evaluation Metrics

The framework provides comprehensive evaluation:

- **Performance**: Accuracy, loss, convergence speed
- **Efficiency**: Parameters, FLOPS, model size, inference time
- **Resource Usage**: Training time, memory consumption
- **Composite Scores**: Efficiency score (accuracy per parameter)

## 🔍 Search Strategies

### Random Search
```python
from crewai_nas.core.generator import RandomArchitectureGenerator
generator = RandomArchitectureGenerator()
```

### Evolutionary Search
```python
from crewai_nas.core.generator import EvolutionaryGenerator  
generator = EvolutionaryGenerator()
```

### Bayesian Optimization
```python
from crewai_nas.search.optimizers import BayesianOptimizer
optimizer = BayesianOptimizer(bounds={'depth': (2, 8), 'width': (32, 256)})
```

## 🧪 Testing

Run the test suite:

```bash
python -m pytest tests/
```

Run specific tests:

```bash
python -m pytest tests/test_architecture.py -v
```

## 📈 Experiment Tracking

The framework supports multiple tracking backends:

### Weights & Biases
```python
import wandb
wandb.init(project="crewai-nas", name="my_experiment")
```

### TensorBoard
```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/crewai_nas')
```

## 🛡️ Error Handling

The framework includes robust error handling:

- **Architecture Validation**: Ensures valid layer configurations
- **Training Stability**: Handles training failures gracefully
- **Resource Management**: Prevents OOM errors with memory monitoring
- **Graceful Degradation**: Falls back to simpler strategies on failures

## 🚀 Performance Tips

1. **Use GPU**: Set `device="cuda"` for faster training
2. **Quick Evaluation**: Enable `quick_eval=True` for faster iterations
3. **Batch Size**: Adjust based on available memory
4. **Population Size**: Start small (5-10) for initial experiments
5. **Early Stopping**: Use patience settings to avoid overtraining

## 📚 Examples

See the `examples/` directory for:

- Basic CIFAR-10 search
- Multi-dataset comparison  
- Custom architecture search spaces
- Advanced search strategies
- Distributed search setup

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- CrewAI team for the multi-agent framework
- PyTorch team for the deep learning foundation
- Research community for NAS innovations

## 🐛 Bug Reports

Please report bugs through GitHub Issues with:

- Python version
- Hardware specifications
- Complete error traceback
- Minimal reproducible example

## 📞 Support

- GitHub Issues: Bug reports and feature requests
- Discussions: General questions and ideas
- Email: contact@example.com for commercial support

---

**Happy Architecture Searching! 🏗️🤖**