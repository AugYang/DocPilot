"""Manual real-provider smoke test; never invoked by pytest."""
from __future__ import annotations
import argparse
from pathlib import Path
import httpx

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--question", required=True)
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()
    print("WARNING: this uses the configured real Embedding and LLM providers.")
    if input("Type REAL_API to continue: ") != "REAL_API":
        print("Cancelled")
        return 2
    with args.document.open("rb") as file:
        response = httpx.post(f"{args.api_url}/documents/upload",
                              files={"file": (args.document.name, file)}, timeout=180)
    response.raise_for_status()
    document_id = response.json()["id"]
    chat = httpx.post(f"{args.api_url}/chat", json={"query": args.question,
        "session_id": "real-smoke", "mode": "hybrid_rerank",
        "candidate_k": 10, "top_k": 3}, timeout=180)
    chat.raise_for_status()
    print(chat.json())
    if args.delete:
        response = httpx.delete(f"{args.api_url}/documents/{document_id}", timeout=60)
        response.raise_for_status()
        print(f"Deleted {document_id}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
