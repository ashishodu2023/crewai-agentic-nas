from crewai import Agent, Task, Crew, Process
from typing import Dict, Any, List
import json
import logging
from ..tools.nas_tools import (
    ArchitectureGeneratorTool,
    ArchitectureEvaluatorTool,
    SearchOptimizerTool
)
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_ollama import OllamaLLM # Correct import

class NASCrew:
    """CrewAI orchestration for Neural Architecture Search"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        # Initialize open-source embedding model
        self.embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Set LLM to None for now to bypass litellm issues
        self.open_source_llm = None 

        self.tools = self._initialize_tools()
        self.agents = self._create_agents(self.open_source_llm) # Pass LLM to agents
        self.crew = self._create_crew(self.open_source_llm) # Pass LLM to crew
    
    def _initialize_tools(self):
        """Initialize NAS tools"""
        return {
            'generator': ArchitectureGeneratorTool(),
            'evaluator': ArchitectureEvaluatorTool(),
            'optimizer': SearchOptimizerTool()
        }
    
    def _create_agents(self, llm): # Accept LLM as parameter
        """Create specialized NAS agents"""
        
        generator_agent = Agent(
            role='Neural Architecture Generator',
            goal='Generate diverse and innovative neural network architectures optimized for the target task',
            backstory='''You are an expert neural architecture designer with deep knowledge of 
                        computer vision models, efficiency optimization, and architectural innovations. 
                        You excel at creating architectures that balance accuracy and computational efficiency.''',
            tools=[self.tools['generator']],
            verbose=True,
            memory=True,
            llm=llm # Set the LLM for the agent
        )
        
        evaluator_agent = Agent(
            role='Architecture Performance Evaluator',
            goal='Thoroughly evaluate neural architectures across multiple performance metrics',
            backstory='''You are a meticulous ML engineer specializing in model benchmarking and 
                        performance analysis. You provide comprehensive evaluations including accuracy, 
                        efficiency, and resource utilization metrics.''',
            tools=[self.tools['evaluator']],
            verbose=True,
            memory=True,
            llm=llm # Set the LLM for the agent
        )
        
        optimizer_agent = Agent(
            role='Search Strategy Optimizer',
            goal='Analyze evaluation results and guide the search toward optimal architectures',
            backstory='''You are a strategic AI researcher with expertise in optimization algorithms 
                        and search strategies. You excel at identifying patterns in architecture 
                        performance and directing the search toward promising regions.''',
            tools=[self.tools['optimizer']],
            verbose=True,
            memory=True,
            llm=llm # Set the LLM for the agent
        )
        
        return {
            'generator': generator_agent,
            'evaluator': evaluator_agent,
            'optimizer': optimizer_agent
        }
    
    def _create_crew(self, llm): # Accept LLM as parameter
        """Create the NAS crew"""
        return Crew(
            agents=list(self.agents.values()),
            tasks=[],  # Tasks will be created dynamically
            process=Process.sequential,
            verbose=True,
            memory=True,
            embedding_function=self.embedding_function,
            llm=llm # Set the LLM for the crew
        )
    
    def run_search_iteration(self, 
                           iteration: int,
                           generator,
                           evaluator) -> Dict[str, Any]:
        """Run a single search iteration"""
        
        # Create dynamic tasks for this iteration
        tasks = self._create_iteration_tasks(iteration)
        
        # Update crew with new tasks
        self.crew.tasks = tasks
        
        try:
            # Execute the crew
            result = self.crew.kickoff()
            
            # Parse and structure results
            structured_results = self._parse_crew_results(result)
            
            return structured_results
            
        except Exception as e:
            self.logger.error(f"Error in crew iteration {iteration}: {str(e)}")
            return {'error': str(e), 'evaluations': []}
    
    def _create_iteration_tasks(self, iteration: int) -> List[Task]:
        """Create tasks for a specific iteration"""
        
        generation_task = Task(
            description=f'''Generate {5} diverse neural network architectures for iteration {iteration}.
                          Focus on creating architectures with different depth, width, and connectivity patterns.
                          Consider efficiency constraints and target CIFAR-10 classification.
                          Input shape: (3, 32, 32), Output classes: 10''',
            agent=self.agents['generator'],
            expected_output='JSON list of 5 architecture specifications with layer details and configurations'
        )
        
        evaluation_task = Task(
            description=f'''Evaluate each generated architecture from the previous task.
                          Measure accuracy, training loss, validation loss, parameter count, 
                          model size, FLOPS, and training time. Provide comprehensive metrics 
                          for architecture comparison and selection.''',
            agent=self.agents['evaluator'],
            expected_output='Detailed evaluation results for all architectures in structured JSON format'
        )
        
        optimization_task = Task(
            description=f'''Analyze the evaluation results and provide strategic insights.
                          Identify the best performing architectures, analyze performance patterns,
                          and recommend directions for the next search iteration.
                          Focus on architectures that achieve good accuracy-efficiency trade-offs.''',
            agent=self.agents['optimizer'],
            expected_output='Strategic analysis with architecture rankings and next iteration recommendations'
        )
        
        return [generation_task, evaluation_task, optimization_task]
    
    def _parse_crew_results(self, raw_results) -> Dict[str, Any]:
        """Parse and structure crew execution results"""
        try:
            # Extract structured data from crew results
            # This would parse the actual agent outputs and structure them
            return {
                'raw_output': str(raw_results),
                'evaluations': [],  # Would contain parsed evaluation results
                'recommendations': {},  # Would contain optimization recommendations
                'generation_count': 5,  # Number of architectures generated
                'success': True
            }
        except Exception as e:
            return {
                'error': str(e),
                'evaluations': [],
                'success': False
            }
