import logging
import json
import time
from pathlib import Path
from typing import List, Dict, Any

from .config.settings import config, NASConfig
from .core.generator import RandomArchitectureGenerator, EvolutionaryGenerator
from .core.evaluator import ArchitectureEvaluator, EvaluationResult
from .datasets.data_loaders import DatasetManager
from .agents.nas_crew import NASCrew
from .utils.logging import setup_logging
from .utils.helpers import set_random_seeds, save_results, load_results

class NASPipeline:
    """Main NAS Pipeline orchestrator"""
    
    def __init__(self, config_override: Dict[str, Any] = None):
        # Setup configuration
        if config_override:
            for key, value in config_override.items():
                setattr(config, key, value)
        
        # Setup logging
        setup_logging(config.output_dir)
        self.logger = logging.getLogger(__name__)
        
        # Set random seeds
        set_random_seeds(config.random_seed)
        
        # Initialize components
        self.dataset_manager = DatasetManager()
        self.generator = RandomArchitectureGenerator()
        self.evaluator = ArchitectureEvaluator(self.dataset_manager)
        self.nas_crew = NASCrew()
        
        # Results storage
        self.results_history: List[Dict[str, Any]] = []
        self.best_architectures: List[Dict[str, Any]] = []
    
    def run_search(self) -> Dict[str, Any]:
        """Run the complete NAS search"""
        self.logger.info(f"Starting NAS Pipeline: {config.experiment_name}")
        self.logger.info(f"Configuration: {config}")
        
        search_results = {
            'experiment_name': config.experiment_name,
            'config': config.__dict__,
            'iterations': [],
            'best_architectures': [],
            'summary': {}
        }
        
        try:
            # Run CrewAI search iterations
            for iteration in range(config.iterations):
                self.logger.info(f"Starting iteration {iteration + 1}/{config.iterations}")
                
                iteration_results = self._run_iteration(iteration)
                search_results['iterations'].append(iteration_results)
                
                # Update best architectures
                self._update_best_architectures(iteration_results)
                
                self.logger.info(f"Completed iteration {iteration + 1}")
            
            # Generate final summary
            search_results['best_architectures'] = self.best_architectures
            search_results['summary'] = self._generate_summary()
            
            # Save results
            self._save_results(search_results)
            
            return search_results
            
        except Exception as e:
            self.logger.error(f"Error in NAS pipeline: {str(e)}")
            raise
    
    def _run_iteration(self, iteration: int) -> Dict[str, Any]:
        """Run a single search iteration"""
        # Use CrewAI to orchestrate the search
        crew_results = self.nas_crew.run_search_iteration(
            iteration=iteration,
            generator=self.generator,
            evaluator=self.evaluator
        )
        
        return {
            'iteration': iteration,
            'timestamp': time.time(),
            'crew_results': crew_results,
            'architectures_evaluated': len(crew_results.get('evaluations', [])),
            'best_accuracy': max([r.get('accuracy', 0) for r in crew_results.get('evaluations', [])], default=0)
        }
    
    def _update_best_architectures(self, iteration_results: Dict[str, Any]):
        """Update best architectures list"""
        evaluations = iteration_results['crew_results'].get('evaluations', [])
        
        for eval_result in evaluations:
            if eval_result.get('accuracy', 0) > 0.5:  # Threshold for good architectures
                self.best_architectures.append({
                    'iteration': iteration_results['iteration'],
                    'architecture': eval_result.get('architecture'),
                    'metrics': eval_result.get('metrics'),
                    'efficiency_score': eval_result.get('metrics', {}).get('efficiency_score', 0)
                })
        
        # Keep only top 10 architectures
        self.best_architectures.sort(key=lambda x: x['efficiency_score'], reverse=True)
        self.best_architectures = self.best_architectures[:10]
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate search summary"""
        total_architectures = sum(len(iter_res.get('crew_results', {}).get('evaluations', [])) 
                                for iter_res in self.results_history)
        
        best_accuracy = max([arch['metrics'].get('accuracy', 0) 
                           for arch in self.best_architectures], default=0)
        
        return {
            'total_iterations': config.iterations,
            'total_architectures_evaluated': total_architectures,
            'best_accuracy_achieved': best_accuracy,
            'best_architecture_count': len(self.best_architectures),
            'search_space_coverage': total_architectures / (config.iterations * config.population_size)
        }
    
    def _save_results(self, results: Dict[str, Any]):
        """Save results to file"""
        results_file = Path(config.output_dir) / f"{config.experiment_name}_results.json"
        save_results(results, results_file)
        self.logger.info(f"Results saved to {results_file}")

def main():
    """Main entry point"""
    print("Starting CrewAI Neural Architecture Search")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = NASPipeline()
    
    # Run search
    results = pipeline.run_search()
    
    # Print summary
    print("\n📊 Search Results Summary:")
    print("=" * 40)
    summary = results['summary']
    print(f"Total Architectures Evaluated: {summary['total_architectures_evaluated']}")
    print(f"Best Accuracy Achieved: {summary['best_accuracy_achieved']:.4f}")
    print(f"Best Architectures Found: {summary['best_architecture_count']}")
    
    print("\n🏆 Top 3 Architectures:")
    for i, arch in enumerate(results['best_architectures'][:3], 1):
        metrics = arch['metrics']
        print(f"{i}. Accuracy: {metrics['accuracy']:.4f}, "
              f"Params: {metrics['num_params']:,}, "
              f"Efficiency: {metrics['efficiency_score']:.2f}")
    
    return results

if __name__ == "__main__":
    results = main()
