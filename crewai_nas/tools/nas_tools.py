from crewai.tools import BaseTool
import json
import logging
from typing import Any, Dict, List
from pydantic import Field

from ..core.generator import RandomArchitectureGenerator, EvolutionaryGenerator
from ..core.evaluator import ArchitectureEvaluator
from ..core.architecture import ArchitectureSpec
from ..datasets.data_loaders import DatasetManager
from ..config.settings import config

class ArchitectureGeneratorTool(BaseTool):
    name: str = "architecture_generator"
    description: str = "Generates neural network architectures for evaluation"
    
    def _run(self, 
             count: int = 5,
             input_shape: str = "(3, 32, 32)",
             num_classes: int = 10,
             strategy: str = "random") -> str:
        """Generate neural architectures"""
        try:
            shape = eval(input_shape)
            architectures = []
            
            if strategy == "evolutionary":
                generator = EvolutionaryGenerator()
            else:
                generator = RandomArchitectureGenerator()
            
            for i in range(count):
                arch = generator.generate(shape, num_classes)
                architectures.append({
                    'id': f"arch_{i}_{arch.metadata.get('arch_id', 'unknown')}",
                    'specification': arch.to_dict()
                })
            
            result = {
                'architectures': architectures,
                'count': len(architectures),
                'strategy_used': strategy
            }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            logging.error(f"Error generating architectures: {str(e)}")
            return json.dumps({'error': str(e), 'architectures': []})

class ArchitectureEvaluatorTool(BaseTool):
    name: str = "architecture_evaluator"
    description: str = "Evaluates neural network architectures on specified datasets"
    
    def _run(self, 
             architectures_json: str,
             epochs: int = 5,
             quick_eval: bool = True) -> str:
        """Evaluate architectures"""
        try:
            evaluator = ArchitectureEvaluator()
            data = json.loads(architectures_json)
            architectures = data.get('architectures', [])
            
            results = []
            
            for arch_data in architectures:
                arch_spec = ArchitectureSpec.from_dict(arch_data['specification'])
                
                eval_result = evaluator.evaluate(
                    arch_spec, 
                    epochs=epochs, 
                    quick_eval=quick_eval
                )
                
                results.append({
                    'architecture_id': arch_data['id'],
                    'architecture': arch_data['specification'],
                    'metrics': eval_result.to_dict()
                })
            
            return json.dumps({
                'evaluations': results,
                'total_evaluated': len(results)
            }, indent=2)
            
        except Exception as e:
            logging.error(f"Error evaluating architectures: {str(e)}")
            return json.dumps({'error': str(e), 'evaluations': []})

class SearchOptimizerTool(BaseTool):
    name: str = "search_optimizer"
    description: str = "Analyzes evaluation results and optimizes search strategy"
    
    def _run(self, evaluation_results_json: str) -> str:
        """Optimize search strategy based on results"""
        try:
            data = json.loads(evaluation_results_json)
            evaluations = data.get('evaluations', [])
            
            if not evaluations:
                return json.dumps({'error': 'No evaluations to analyze'})
            
            # Analyze results
            sorted_evals = sorted(
                evaluations, 
                key=lambda x: x['metrics']['efficiency_score'], 
                reverse=True
            )
            
            best_arch = sorted_evals[0]
            worst_arch = sorted_evals[-1]
            
            # Generate insights
            avg_accuracy = sum(e['metrics']['accuracy'] for e in evaluations) / len(evaluations)
            avg_params = sum(e['metrics']['num_params'] for e in evaluations) / len(evaluations)
            
            analysis = {
                'best_architecture': {
                    'id': best_arch['architecture_id'],
                    'accuracy': best_arch['metrics']['accuracy'],
                    'efficiency_score': best_arch['metrics']['efficiency_score'],
                    'num_params': best_arch['metrics']['num_params']
                },
                'performance_statistics': {
                    'average_accuracy': avg_accuracy,
                    'average_parameters': avg_params,
                    'accuracy_range': [
                        min(e['metrics']['accuracy'] for e in evaluations),
                        max(e['metrics']['accuracy'] for e in evaluations)
                    ]
                },
                'recommendations': {
                    'focus_areas': self._generate_recommendations(evaluations),
                    'next_iteration_strategy': 'evolutionary' if len(evaluations) > 3 else 'random'
                },
                'top_architectures': [
                    {
                        'id': arch['architecture_id'],
                        'efficiency_score': arch['metrics']['efficiency_score'],
                        'accuracy': arch['metrics']['accuracy']
                    }
                    for arch in sorted_evals[:3]
                ]
            }
            
            return json.dumps(analysis, indent=2)
            
        except Exception as e:
            return json.dumps({'error': str(e)})
    
    def _generate_recommendations(self, evaluations: List[Dict]) -> List[str]:
        """Generate recommendations based on evaluation results"""
        recommendations = []
        
        # Analyze parameter efficiency
        high_eff_archs = [e for e in evaluations if e['metrics']['efficiency_score'] > 10]
        if len(high_eff_archs) > 0:
            recommendations.append("Focus on architectures with fewer parameters for better efficiency")
        
        # Analyze accuracy distribution
        accuracies = [e['metrics']['accuracy'] for e in evaluations]
        if max(accuracies) - min(accuracies) > 0.1:
            recommendations.append("High variance in accuracy suggests diverse search space exploration")
        
        # Analyze convergence
        fast_converge = [e for e in evaluations if e['metrics']['convergence_epoch'] < 3]
        if len(fast_converge) > len(evaluations) / 2:
            recommendations.append("Many architectures converge quickly - consider longer training")
        
        return recommendations