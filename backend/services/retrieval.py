from sqlalchemy import text

from backend.database import engine
from backend.models import RetrievedDecision
from backend.services.embeddings import format_vector

TOP_N = 3
MIN_SIMILARITY = 0.30

SEARCH_DECISIONS_SQL = text(
    """
    SELECT
        id,
        decision,
        reasoning,
        alternatives_rejected,
        created_at,
        1 - (embedding <=> CAST(:query_embedding AS vector)) AS similarity
    FROM decisions
    WHERE embedding IS NOT NULL
        AND status = 'active'
    ORDER BY embedding <=> CAST(:query_embedding AS vector)
    LIMIT :top_n
    """
)

def search_decisions(query_embedding: list[float]) -> tuple[list[RetrievedDecision], float | None]:
    with engine.connect() as connection:
        rows = connection.execute(
            SEARCH_DECISIONS_SQL,
            {
                "query_embedding": format_vector(query_embedding),
                "top_n": TOP_N,
            },
        ).fetchall()

        best_similarity = rows[0]._mapping["similarity"] if rows else None


    retrieved = []

    for row in rows:
        data = dict(row._mapping)

        if data["similarity"] < MIN_SIMILARITY:
            continue

        data["alternatives_rejected"] = data["alternatives_rejected"] or []
        retrieved.append(RetrievedDecision.model_validate(data))
    return retrieved, best_similarity