"""AgentDesk tools: knowledge-base search, order lookup, ticket creation.

The KB retriever is a dependency-free TF-IDF implementation so the demo
runs anywhere; swap in FAISS/Chroma + embeddings for production scale
(the interface stays the same).
"""
import json
import math
import os
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "kb"
ORDERS_FILE = ROOT / "data" / "orders.json"
TICKETS_FILE = ROOT / "data" / "tickets.json"

STOP = set("the a an and or of to in is are for on with my i me it this that".split())


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class KnowledgeBase:
    def __init__(self, kb_dir=KB_DIR):
        self.docs = []
        for path in sorted(Path(kb_dir).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            # Split into sections on markdown headings for finer retrieval.
            sections = re.split(r"\n(?=#{1,3} )", text)
            for sec in sections:
                sec = sec.strip()
                if len(sec) > 40:
                    self.docs.append({"source": path.name, "text": sec})
        self.df = Counter()
        self.tf = []
        for doc in self.docs:
            counts = Counter(_tokens(doc["text"]))
            self.tf.append(counts)
            for term in counts:
                self.df[term] += 1
        n = max(len(self.docs), 1)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in self.df.items()}

    def search(self, query, k=3):
        q = Counter(_tokens(query))
        scored = []
        for i, counts in enumerate(self.tf):
            score = sum(q[t] * counts.get(t, 0) * self.idf.get(t, 0) for t in q)
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [self.docs[i] for _, i in scored[:k]]


_KB = None


def kb():
    global _KB
    if _KB is None:
        _KB = KnowledgeBase()
    return _KB


def _load_orders():
    return json.loads(ORDERS_FILE.read_text(encoding="utf-8"))


@tool
def search_knowledge_base(query: str) -> str:
    """Search product documentation, policies and FAQs. Use for any question
    about refunds, shipping, warranty, subscriptions, troubleshooting or
    product features. Always search before answering policy questions."""
    hits = kb().search(query, k=3)
    if not hits:
        return "No relevant documentation found."
    return "\n\n---\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by ID (format ORD-XXXXX): items, status, delivery
    estimate, payment and refund eligibility."""
    orders = _load_orders()
    order = orders.get(order_id.strip().upper())
    if not order:
        return f"Order {order_id} not found. Ask the customer to double-check the ID."
    return json.dumps(order, indent=2)


@tool
def create_support_ticket(customer_email: str, issue_summary: str, priority: str = "normal") -> str:
    """Create a support ticket for issues that need a human (damaged items,
    billing disputes, account problems) or when the customer asks for a human.
    priority: low | normal | high."""
    ticket_id = "TKT-" + uuid.uuid4().hex[:8].upper()
    ticket = {
        "ticket_id": ticket_id,
        "customer_email": customer_email,
        "issue_summary": issue_summary,
        "priority": priority,
        "status": "OPEN",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets = []
    if TICKETS_FILE.exists():
        tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))
    tickets.append(ticket)
    TICKETS_FILE.write_text(json.dumps(tickets, indent=2), encoding="utf-8")
    return (
        f"Ticket {ticket_id} created with {priority} priority. "
        f"A support specialist will email {customer_email} within one business day."
    )


@tool
def check_refund_eligibility(order_id: str) -> str:
    """Check whether an order is eligible for a refund under store policy,
    based on delivery date and item category."""
    orders = _load_orders()
    order = orders.get(order_id.strip().upper())
    if not order:
        return f"Order {order_id} not found."
    if order["status"] != "DELIVERED":
        return (
            f"Order {order_id} is {order['status']}, not delivered yet. "
            "The customer can cancel before delivery for a full refund."
        )
    delivered = datetime.strptime(order["delivered_on"], "%Y-%m-%d").date()
    days = (datetime.now(timezone.utc).date() - delivered).days
    window = 30
    if days <= window:
        return (
            f"Order {order_id} was delivered {days} days ago, inside the "
            f"{window}-day return window. Eligible for a full refund to the "
            "original payment method within 5-7 business days after pickup."
        )
    return (
        f"Order {order_id} was delivered {days} days ago, outside the "
        f"{window}-day return window. Not eligible for a standard refund; "
        "offer warranty support or create a ticket for a goodwill review."
    )


TOOLS = [search_knowledge_base, lookup_order, create_support_ticket, check_refund_eligibility]
