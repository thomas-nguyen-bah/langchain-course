import os

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
# LangSmith uses api.smith.langchain.com; leave tracing off unless LANGCHAIN_TRACING_V2=true in .env.
if os.getenv("LANGCHAIN_TRACING_V2", "false").lower() not in ("true", "1"):
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient

tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search results"""
    print(f"Searching for {query}")
    return tavily.search(query=query)


llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
tools = [search]
agent = create_agent(llm, tools=tools)
model = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
agent = create_agent(model, tools=[search])


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="search for 3 job posting for AI Engineer using in the bay area on linkedin and list their details"
                )
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    main()
