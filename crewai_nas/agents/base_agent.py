from crewai import Agent
from typing import Dict, Any

class BaseAgent:
    """Base class for all NAS agents"""
    
    def __init__(self, role: str, goal: str, backstory: str, tools: list):
        self.agent = Agent(
            role=role,
            goal=goal,
            backstory=backstory,
            tools=tools,
            verbose=True,
            memory=True,
            allow_delegation=False
        )
    
    def get_agent(self) -> Agent:
        """Returns the CrewAI agent instance"""
        return self.agent
