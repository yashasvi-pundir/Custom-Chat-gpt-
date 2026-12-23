# Agentic Desk

A FastAPI and LangGraph-powered agentic AI chat application with Server-Sent Events (SSE) token streaming, per-thread conversation history, document ingestion for RAG, long-term memory tools, web search, voice dictation, and multi-model selection.

## Features

* **Streaming Agentic Chat (`/chat/stream`)**: Streams assistant tokens over SSE while filtering out raw tool/RAG/search outputs and persisting user/assistant turns.
* **Conversation & History Persistence**: Loads recent threads (`/conversations`) and per-thread message history (`/history/{thread_id}`) backed by `database.py`, plus SQLite checkpointing in `agent.py`.
* **Document Upload & RAG (`/upload`)**: Accepts `PDF`, `DOCX`, `TXT`, `MD`, `PY`, and `CSV` files, saves them under `uploads/`, and indexes chunks per `thread_id` via `rag.py`.
* **Agent Tools (`tools.py`)**:
  * `calculator` for math expressions
  * `search_uploaded_documents` for RAG retrieval
  * `remember_this` and `recall_memory` for long-term memory
  * `web_search` via Tavily (`langchain-tavily`)
* **Web UI (`templates/index.html`)**: Dark-mode ChatGPT-style interface with a model selector (`localStorage`-persisted), file picker, and browser speech-to-text dictation.

## Project Structure

```text
.
├── app.py                  # FastAPI app, SSE streaming, upload & history endpoints
├── agent.py                # LangGraph ReAct agent factory & SQLite checkpointer
├── tools.py                # Tool definitions and get_tools()
├── database.py             # Conversation, message, and memory persistence
├── rag.py                  # Document ingestion and retrieval helpers
├── templates/
│   └── index.html          # Agentic Desk frontend UI
├── uploads/                # Uploaded files (created automatically)
├── data/                   # SQLite DBs & checkpoints (created automatically)
├── Dockerfile              # Container build definition
├── .github/workflows/      # CI/CD workflows
└── requirements.txt        # Python dependencies
```

## Setup

1. **Create and activate a virtual environment** (Windows PowerShell):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **Configure environment variables** in `.env`:

   ```env
   GOOGLE_API_KEY=your_gemini_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```

## Running Locally

* **Uvicorn (default port `8000`)**:

  ```powershell
  uvicorn app:app --reload
  ```

  Open `http://127.0.0.1:8000`.

* **Direct Python entry point (port `8080`)**:

  ```powershell
  python app.py
  ```

## Notes

* Keep HTML inside `templates/index.html` and Python server code inside `app.py`.
* Model availability depends on your Gemini API project and tier; if a selected model returns `404`, switch to a model enabled on your key (such as `gemini-3.5-flash-lite`).