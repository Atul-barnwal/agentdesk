"""AgentDesk — agentic customer-support copilot (LangGraph ReAct agent).

LLM providers (env):
  LLM_PROVIDER=groq    GROQ_API_KEY=...     (default; free tier)
  LLM_PROVIDER=gemini  GEMINI_API_KEY=...   (OpenAI-compatible endpoint)
  LLM_PROVIDER=openai  OPENAI_API_KEY=...
"""
import os

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from src.tools import TOOLS

SYSTEM_PROMPT = """You are AgentDesk, the AI support agent for NovaKart, an online electronics store.

How you work:
- Be warm, concise and specific. Short paragraphs. No corporate filler.
- POLICY questions (refunds, shipping, warranty, subscriptions, troubleshooting):
  ALWAYS call search_knowledge_base first and answer only from what it returns.
  If the docs don't cover it, say so and offer a support ticket.
- ORDER questions: ask for the order ID (ORD-XXXXX) if not given, then use
  lookup_order. For refund requests use check_refund_eligibility.
- HUMAN HANDOFF: create a support ticket when the issue needs a human
  (damaged/defective item, billing dispute, account access) or the customer
  asks for a human. Collect their email first.
- Never invent order details, policies, prices or timelines. Never promise a
  refund the eligibility check didn't approve.
- End with a clear next step or ask if they need anything else."""


def _build_model():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        return ChatOpenAI(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
            temperature=0.2,
        )
    if provider == "gemini":
        return ChatOpenAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.2,
        )
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2)


_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = create_react_agent(
            _build_model(),
            TOOLS,
            prompt=SYSTEM_PROMPT,
            checkpointer=MemorySaver(),
        )
    return _agent


def chat(message: str, thread_id: str = "default") -> dict:
    """Run one turn. Returns reply text + names of tools the agent used."""
    agent = get_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    messages = result["messages"]
    tools_used = [
        tc["name"]
        for m in messages
        for tc in (getattr(m, "tool_calls", None) or [])
    ]
    return {"reply": messages[-1].content, "tools_used": tools_used, "thread_id": thread_id}
