import os
import sqlite3
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent

from tools import get_tools

Path("data").mkdir(exist_ok=True)
_DB_CONN = sqlite3.connect("data/checkpoints.db", check_same_thread=False)
_CHECKPOINTER = SqliteSaver(_DB_CONN)

_AGENTS: dict[str, object] = {}


def get_agent(model_name: str = "gemini-2.5-flash"):
    model_name = (model_name or "gemini-2.5-flash").strip()

    if model_name in _AGENTS:
        return _AGENTS[model_name]

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        temperature=0.3,
        streaming=True,
    )

    tools = get_tools() if callable(globals().get("get_tools")) else []

    agent = create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=_CHECKPOINTER,
    )
    _AGENTS[model_name] = agent
    return agent