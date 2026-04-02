"""OpenAI embedding generation."""

import httpx

from config import Config


async def get_embedding(text: str, config: Config) -> list[float]:
    """Generate an embedding vector for the given text using OpenAI API.

    Args:
        text: The text to embed.
        config: Server configuration containing API key and model settings.

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        RuntimeError: If the API call fails.
    """
    if not config.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY environment variable is not set. "
            "Please set it before using the memory server."
        )

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {config.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "input": text,
                "model": config.embedding_model,
                "dimensions": config.embedding_dimensions,
            },
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"OpenAI embedding API error ({response.status_code}): "
                f"{response.text}"
            )

        data = response.json()
        return data["data"][0]["embedding"]


async def get_embeddings_batch(
    texts: list[str], config: Config
) -> list[list[float]]:
    """Generate embeddings for multiple texts in a single API call.

    Args:
        texts: List of texts to embed.
        config: Server configuration.

    Returns:
        List of embedding vectors in the same order as input texts.
    """
    if not config.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    if not texts:
        return []

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {config.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "input": texts,
                "model": config.embedding_model,
                "dimensions": config.embedding_dimensions,
            },
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"OpenAI embedding API error ({response.status_code}): "
                f"{response.text}"
            )

        data = response.json()
        # Sort by index to preserve order
        sorted_data = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in sorted_data]
