"""Run AgentDesk evals: checks tool selection + answer grounding.

Usage: GROQ_API_KEY=... python -m evals.run_evals
Each case runs in its own thread. A case passes when every expected tool
was called and every expected substring appears in the reply (case-insensitive).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.agent import chat  # noqa: E402


def main():
    cases = json.loads((Path(__file__).parent / "questions.json").read_text())
    passed = 0
    for case in cases:
        out = chat(case["message"], thread_id=f"eval-{case['id']}")
        tools_ok = all(t in out["tools_used"] for t in case["expect_tools"])
        reply_norm = out["reply"].lower().replace("\u2011", "-").replace("\u00a0", " ")
        text_ok = all(s.lower() in reply_norm for s in case["expect_contains"])
        ok = tools_ok and text_ok
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['id']:18s} tools={out['tools_used']}")
        if not ok:
            print(f"      reply: {out['reply'][:200]}")
    print(f"\n{passed}/{len(cases)} passed")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
