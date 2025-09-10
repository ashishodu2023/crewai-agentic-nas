from .base_agent import BaseAgent
from tools.nas_tools import SearchOptimizerTool

class OptimizerAgent(BaseAgent):
    """Agent responsible for optimizing the search strategy"""
    
    def __init__(self):
        super().__init__(
            role='Search Strategy Optimizer',
            goal='Analyze evaluation results and guide the search towards optimal architectures',
            backstory='''You are a strategic AI researcher who excels at identifying performance patterns.''',
            tools=[SearchOptimizerTool()]
        )
