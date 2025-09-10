from .base_agent import BaseAgent
from tools.nas_tools import ArchitectureGeneratorTool

class GeneratorAgent(BaseAgent):
    """Agent responsible for generating neural architectures"""
    
    def __init__(self):
        super().__init__(
            role='Neural Architecture Generator',
            goal='Generate diverse and innovative neural network architectures',
            backstory='''You are an expert in neural architecture design, creating efficient and high-performing models.''',
            tools=[ArchitectureGeneratorTool()]
        )
