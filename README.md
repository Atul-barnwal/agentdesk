# AgentDesk — Agentic Customer Support Copilot

An AI support agent for an online electronics store that doesn't just chat —
it **acts**: searches policy docs (RAG), looks up real orders, checks refund
eligibility against store rules, and escalates to a human with a ticket when
needed. Built with **LangGraph** (ReAct agent), **FastAPI**, and pluggable
LLMs (**Groq / Gemini / OpenAI**).

![stack](https://img.shields.io/badge/LangGraph-ReAct_agent-blue)
![stack](https://img.shields.io/badge/FastAPI-backend-green)
![evals](https://img.shields.io/badge/evals-8%2F8_passing-brightgreen)

## Why this project

Most LLM demos answer questions. Production support agents must ground every
answer in policy, call business systems, respect rules (never promise a
refund the policy doesn't allow), and know when to hand off to a human.
AgentDesk demonstrates exactly that loop, with an eval suite proving it.

## Architecture

```mermaid
flowchart LR
    U[Customer chat UI] -->|POST /chat| API[FastAPI]
    API --> AG[LangGraph ReAct Agent]
    AG -->|search_knowledge_base| KB[(Help-centre docs<br/>TF-IDF retrieval)]
    AG -->|lookup_order| ORD[(Orders DB)]
    AG -->|check_refund_eligibility| ORD
    AG -->|create_support_ticket| TKT[(Tickets DB)]
    AG --> LLM[Groq gpt-oss-120b<br/>or Gemini 2.5 Flash]
```

- **Agent**: LangGraph `create_react_agent` with conversation memory
  (per-thread checkpointing), strict grounding rules in the system prompt.
- **RAG**: dependency-free TF-IDF retriever over sectioned markdown docs —
  swap-in interface for FAISS/Chroma + embeddings at scale.
- **Tools**: 4 typed tools with docstrings the model uses for selection;
  refund logic is deterministic code, never LLM judgement.
- **Evals**: 8 scenario tests asserting correct tool selection *and*
  grounded answers. **8/8 passing** against Groq `gpt-oss-120b`
  (Dec 2026), plus 5 unit tests for the tools.

## Try it

```bash
pip install -r requirements.txt
cp .env.example .env        # add your free Groq or Gemini key
uvicorn src.server:app --port 7860
# open http://localhost:7860
```

Ask: *"Where is my order ORD-10035?"*, *"Can I return ORD-10021?"*,
*"My earbuds won't charge"*, *"I want to talk to a human"*.
The UI shows which tools the agent called for every reply.

## Run the evals

```bash
GROQ_API_KEY=... python -m evals.run_evals   # 8 scenario evals
python -m pytest tests/ -q                   # tool unit tests
```

## Deploy free (Hugging Face Spaces)

1. Create a Space with the **Docker** SDK, push this repo.
2. Add `GROQ_API_KEY` (or `GEMINI_API_KEY` + `LLM_PROVIDER=gemini`) as a
   Space secret.
3. The included `Dockerfile` serves on port 7860 — done, you have a public
   live-demo link.

## Design decisions

- **Deterministic guardrails**: eligibility, order state and ticket creation
  are code; the LLM only converses and chooses tools. It cannot invent a
  refund.
- **Provider-agnostic**: one env var switches Groq ↔ Gemini ↔ OpenAI via
  OpenAI-compatible endpoints.
- **Eval-first**: tool-selection + grounding assertions catch prompt/model
  regressions before users do.

## Roadmap

- Embeddings + FAISS retriever, streaming responses, WhatsApp/voice channel
  (Amazon Connect), CSAT + deflection analytics, human-agent console.
