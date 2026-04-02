"""Store extracted memories from sub-agent analysis into Qdrant.

Usage:
    python store_memories.py <memories_json_file>
    python store_memories.py --inline '<json_string>'

Each memory should have: content, category, importance, tags, pinned (optional)
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config
from memory_store import ensure_collection, get_client, store_memory


async def store_memories_from_list(memories: list[dict]) -> dict:
    """Store a list of memory dicts into Qdrant.
    
    Args:
        memories: List of memory dicts with content, category, importance, tags.
    
    Returns:
        Dict with import statistics.
    """
    config = load_config()
    client = await get_client(config)
    await ensure_collection(client, config)
    
    stored = 0
    errors = 0
    
    for i, mem in enumerate(memories):
        try:
            content = mem.get("content", "").strip()
            if not content or len(content) < 10:
                continue
            
            await store_memory(
                client=client,
                config=config,
                content=content,
                category=mem.get("category", "general"),
                importance=max(1, min(10, mem.get("importance", 5))),
                tags=mem.get("tags", []) + ["chatgpt-deep-import"],
                source="import",
                pinned=mem.get("pinned", False),
            )
            stored += 1
            
            if (stored) % 10 == 0:
                print(f"  Stored {stored}...", file=sys.stderr)
                
        except Exception as e:
            errors += 1
            print(f"  Error storing memory {i}: {e}", file=sys.stderr)
    
    return {"stored": stored, "errors": errors, "total_input": len(memories)}


async def main():
    parser = argparse.ArgumentParser(description="Store extracted memories into Qdrant")
    parser.add_argument("file", nargs="?", help="Path to JSON file with memories array")
    parser.add_argument("--inline", help="Inline JSON string with memories array")
    args = parser.parse_args()
    
    if args.inline:
        memories = json.loads(args.inline)
    elif args.file:
        with open(args.file, encoding="utf-8-sig") as f:
            memories = json.load(f)
    else:
        # Read from stdin
        memories = json.load(sys.stdin)
    
    if isinstance(memories, dict) and "memories" in memories:
        memories = memories["memories"]
    
    result = await store_memories_from_list(memories)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
