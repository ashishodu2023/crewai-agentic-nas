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