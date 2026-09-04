from functools import lru_cache

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def format_vector(values: list[float]) -> str:
    """Render a vector as the text literal pgvector accepts: [0.1,0.2,...]"""
    return "[" + ",".join(str(value) for value in values) + "]"


def build_decision_text(
        decision: str,
        reasoning: str | None,
        alternatives_rejected: list[str],
) -> str:
    """Compose the text that gets embedded for a decision, including the reasoning and rejected alternatives."""
    alternatives = ", ".join(alternatives_rejected) or "none"

    return (
        f"Decision: {decision}. "
        f"Rejected alternatives: {alternatives}. "
        f"Reasoning: {reasoning or 'none'}."
    )

def embed_text(text: str) -> list[float]:
    embedding = get_embedding_model().encode(text, show_progress_bar=False)
    vector = embedding.tolist()

    if len(vector) != EMBEDDING_DIMENSIONS:
        raise RuntimeError(
            f"Expected {EMBEDDING_DIMENSIONS} embedding dimensions, got {len(vector)}"
        )

    return vector
