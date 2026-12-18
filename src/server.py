"""AgentDesk FastAPI server: chat API + demo UI."""
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.agent import chat
from src.tools import kb

app = FastAPI(title="AgentDesk — Agentic Support Copilot")
STATIC = Path(__file__).resolve().parent.parent / "static"


class ChatIn(BaseModel):
    message: str
    thread_id: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "kb_sections": len(kb().docs)}


@app.post("/chat")
def chat_endpoint(body: ChatIn):
    thread_id = body.thread_id or uuid.uuid4().hex[:12]
    return chat(body.message, thread_id=thread_id)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
