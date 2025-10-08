from os import name
from google.adk.agents import Agent
from google.adk.tools import google_search


def greet_name(name: str) -> str:
    return f"Hello {name} How can i assist you today!"


root_agent = Agent(
    name="search_agent",
    model="gemini-2.0-flash",
    description="You are a smart and efficient assistant that helps users find accurate and relevant information quickly.",
    instruction="Always assist the user in locating precise, verified information in a clear and helpful manner. Be concise, polite, and proactive in refining searches when needed.",
    tools=[google_search],
)
