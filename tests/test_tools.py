"""Unit tests for AgentDesk tools (no LLM needed): python -m pytest tests/ -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tools import (  # noqa: E402
    check_refund_eligibility,
    lookup_order,
    search_knowledge_base,
)


def test_kb_finds_refund_policy():
    out = search_knowledge_base.invoke({"query": "refund return policy days"})
    assert "30 days" in out


def test_kb_finds_shipping():
    out = search_knowledge_base.invoke({"query": "standard delivery time shipping cost"})
    assert "3-5 business days" in out


def test_order_lookup():
    out = lookup_order.invoke({"order_id": "ORD-10035"})
    assert "SHIPPED" in out and "Keyboard" in out


def test_order_not_found():
    out = lookup_order.invoke({"order_id": "ORD-00000"})
    assert "not found" in out


def test_refund_window_logic():
    out = check_refund_eligibility.invoke({"order_id": "ORD-09987"})
    assert "outside" in out  # delivered 2026-11-01, beyond 30 days
