"""Import memories from a ChatGPT data export.

Parses the conversations.json file from a ChatGPT export and extracts
key information to store as memories in the Qdrant vector database.

Usage:
    python import_chatgpt.py /path/to/conversations.json

This script processes conversations and uses a simple heuristic approach
to extract memorable content:
    - User messages longer than a threshold (likely substantive)
    - Messages containing personal info patterns
    - Skips very short/trivial messages
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from config import load_config
from memory_store import ensure_collection, get_client, store_memory


# Patterns that suggest personal/memorable content
PERSONAL_INDICATORS = [
    "i am", "i'm", "my name", "i work", "i live", "my job",
    "i prefer", "i like", "i love", "i hate", "i dislike",
    "my wife", "my husband", "my partner", "my kid", "my child",
    "my dog", "my cat", "my pet", "my family",
    "i studied", "i graduated", "my degree", "my major",
    "my salary", "i make", "i earn",
    "i'm from", "i grew up", "my hometown",
    "my hobby", "my hobbies", "in my free time",
    "i believe", "my opinion", "my view",
    "my goal", "my dream", "i want to",
    "i'm planning", "my plan",
]

# Categories to attempt to auto-classify
CATEGORY_KEYWORDS = {
    "work": ["work", "job", "career", "boss", "manager", "company", "office",
             "salary", "promotion", "meeting", "project", "deadline", "coworker",
             "microsoft", "team", "level", "review"],
    "personal": ["family", "wife", "husband", "kid", "child", "parent", "friend",
                 "health", "doctor", "exercise", "hobby", "vacation", "travel",
                 "home", "apartment", "house", "pet", "dog", "cat"],
    "preference": ["prefer", "like", "love", "hate", "dislike", "favorite",
                   "best", "worst", "always", "never"],
    "fact": ["born", "graduated", "studied", "degree", "live in", "from"],
    "project": ["building", "coding", "developing", "creating", "working on",
                "side project", "prototype", "repo", "github"],
}


def classify_category(text: str) -> str:
    """Attempt to auto-classify a memory into a category.

    Args:
        text: The memory text to classify.

    Returns:
        Best-guess category string.
    """
    text_lower = text.lower()
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[category] = score

    if scores:
        return max(scores, key=scores.get)
    return "general"


def estimate_importance(text: str) -> int:
    """Estimate importance of a memory on a 1-10 scale.

    Longer, more personal content gets higher importance.

    Args:
        text: The memory text.

    Returns:
        Integer importance score from 1-10.
    """
    text_lower = text.lower()

    # Base importance from length
    if len(text) > 500:
        base = 6
    elif len(text) > 200:
        base = 5
    else:
        base = 4

    # Boost for personal indicators
    personal_count = sum(
        1 for indicator in PERSONAL_INDICATORS
        if indicator in text_lower
    )
    boost = min(3, personal_count)

    return min(10, base + boost)


def is_memorable(text: str) -> bool:
    """Determine if a message is worth storing as a memory.

    Filters out trivial messages and keeps substantive personal content.

    Args:
        text: The message text.

    Returns:
        True if the message should be stored.
    """
    if not text or len(text.strip()) < 50:
        return False

    text_lower = text.lower().strip()

    # Skip very generic/trivial messages
    trivial_starts = [
        "thanks", "thank you", "ok", "okay", "sure", "yes", "no",
        "got it", "sounds good", "perfect", "great", "nice",
        "hello", "hi ", "hey ", "good morning", "good afternoon",
    ]
    for start in trivial_starts:
        if text_lower.startswith(start) and len(text) < 100:
            return False

    # Keep messages with personal indicators
    for indicator in PERSONAL_INDICATORS:
        if indicator in text_lower:
            return True

    # Keep longer substantive messages (likely sharing context/stories)
    if len(text) > 200:
        return True

    return False


def extract_user_messages(conversations: list[dict]) -> list[dict]:
    """Extract user messages from ChatGPT conversations export.

    Args:
        conversations: List of conversation dicts from conversations.json.

    Returns:
        List of dicts with 'content', 'conversation_title', and 'created_at'.
    """
    messages = []

    for conv in conversations:
        title = conv.get("title", "Untitled")
        mapping = conv.get("mapping", {})

        for node_id, node in mapping.items():
            message = node.get("message")
            if not message:
                continue

            if message.get("author", {}).get("role") != "user":
                continue

            content_parts = message.get("content", {}).get("parts", [])
            text_parts = [
                p for p in content_parts
                if isinstance(p, str) and p.strip()
            ]

            if not text_parts:
                continue

            full_text = "\n".join(text_parts)

            if is_memorable(full_text):
                create_time = message.get("create_time")
                messages.append({
                    "content": full_text,
                    "conversation_title": title,
                    "created_at": create_time,
                })

    return messages


async def import_memories(
    file_path: str,
    batch_size: int = 10,
    dry_run: bool = False,
) -> dict:
    """Import memories from a ChatGPT export file.

    Args:
        file_path: Path to conversations.json.
        batch_size: Number of memories to store in each batch.
        dry_run: If true, only show what would be imported.

    Returns:
        Dict with import statistics.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    print(f"Loading {file_path}...", file=sys.stderr)
    with open(path) as f:
        conversations = json.load(f)

    print(
        f"Found {len(conversations)} conversations. Extracting messages...",
        file=sys.stderr,
    )
    messages = extract_user_messages(conversations)
    print(f"Found {len(messages)} memorable messages.", file=sys.stderr)

    if dry_run:
        # Show preview
        for i, msg in enumerate(messages[:20]):
            cat = classify_category(msg["content"])
            imp = estimate_importance(msg["content"])
            preview = msg["content"][:100].replace("\n", " ")
            print(f"  [{cat}] (imp={imp}) {preview}...", file=sys.stderr)

        return {
            "status": "dry_run",
            "total_conversations": len(conversations),
            "memorable_messages": len(messages),
            "preview_shown": min(20, len(messages)),
        }

    # Actually import
    config = load_config()
    client = await get_client(config)
    await ensure_collection(client, config)

    imported = 0
    errors = 0

    for i, msg in enumerate(messages):
        try:
            category = classify_category(msg["content"])
            importance = estimate_importance(msg["content"])

            # Truncate very long messages
            content = msg["content"][:3000]

            # Add conversation context
            if msg["conversation_title"]:
                content = (
                    f"[From conversation: {msg['conversation_title']}] "
                    f"{content}"
                )

            await store_memory(
                client=client,
                config=config,
                content=content,
                category=category,
                importance=importance,
                tags=["chatgpt-import"],
                source="import",
            )
            imported += 1

            if (i + 1) % 10 == 0:
                print(
                    f"  Imported {imported}/{len(messages)}...",
                    file=sys.stderr,
                )

        except Exception as e:
            errors += 1
            print(f"  Error importing message {i}: {e}", file=sys.stderr)

    return {
        "status": "completed",
        "total_conversations": len(conversations),
        "memorable_messages": len(messages),
        "imported": imported,
        "errors": errors,
    }


async def main():
    parser = argparse.ArgumentParser(
        description="Import ChatGPT conversations as memories"
    )
    parser.add_argument(
        "file",
        help="Path to conversations.json from ChatGPT export",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be imported without storing",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Batch size for imports (default: 10)",
    )

    args = parser.parse_args()

    result = await import_memories(
        file_path=args.file,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
