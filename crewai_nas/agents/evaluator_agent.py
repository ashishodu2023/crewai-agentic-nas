from .base_agent import BaseAgent
from tools.nas_tools import ArchitectureEvaluatorTool

class EvaluatorAgent(BaseAgent):
    """Agent responsible for evaluating neural architectures"""
    
    def __init__(self):
        super().__init__(
            role='Architecture Performance Evaluator',
            goal='Evaluate neural architectures to determine their performance and efficiency',
            backstory='''You are a meticulous ML engineer who specializes in benchmarking models.''',
            tools=[ArchitectureEvaluatorTool()]
        )
