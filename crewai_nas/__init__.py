# crewai_nas/__init__.py
'''
CrewAI Neural Architecture Search Framework

A comprehensive framework for automated neural architecture search using CrewAI agents.
'''

__version__ = "0.1.0"
__author__ = "CrewAI NAS Team"

from .main import NASPipeline
from .config.settings import NASConfig
from .core.architecture import ArchitectureSpec, LayerSpec
from .core.generator import RandomArchitectureGenerator, EvolutionaryGenerator
from .core.evaluator import ArchitectureEvaluator, EvaluationResult

__all__ = [
    'NASPipeline',
    'NASConfig', 
    'ArchitectureSpec',
    'LayerSpec',
    'RandomArchitectureGenerator',
    'EvolutionaryGenerator', 
    'ArchitectureEvaluator',
    'EvaluationResult'
]