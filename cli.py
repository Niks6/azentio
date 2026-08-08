"""Headless CLI — handy for demos and for testing RBAC without the web UI.

    python cli.py --role CTO "How did revenue change over the last 3 years?"
    python cli.py --role Analyst "What was executive compensation?"   # should refuse
"""
from __future__ import annotations

import argparse

from agent.agent import answer
from store import feedback_db, metrics_db


def main():
    feedback_db.init()
    metrics_db.init()

    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="Analyst")
    ap.add_argument("question", nargs="+")
    args = ap.parse_args()

    result = answer(" ".join(args.question), args.role)
    print(f"\n[{result['role']}] {result['answer']}\n")
    for c in result.get("chunks", []):
        m = c["meta"]
        print(f"  · {m['source']} p.{m.get('page')} ({m['data_class']})")


if __name__ == "__main__":
    main()
