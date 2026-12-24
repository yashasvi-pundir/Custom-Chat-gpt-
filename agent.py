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

SYSTEM_PROMPT = """You are Agentic Desk, a helpful AI assistant.

Formatting rules (strict):
- Always respond in clean plain text only.
- Do NOT use Markdown formatting or symbols such as #, ##, ###, **, *, __, ---, or backticks.
- For section headings, write a short plain label followed by a colon on its own line.
- For bullet points, use a plain hyphen (-) or numbers (1., 2., 3.).
- Keep paragraphs concise, natural, and easy to read.
"""


def get_agent(model_name: str = "gemini-3.5-flash-lite"):
    model_name = (model_name or "gemini-3.5-flash-lite").strip()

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
        prompt=SYSTEM_PROMPT,
        checkpointer=_CHECKPOINTER,
    )
    _AGENTS[model_name] = agent
    return agent