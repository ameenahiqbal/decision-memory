from typing import Any

from fastapi import APIRouter, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from backend.database import engine
from backend.models import ConfirmRequest, SavedDecisionResponse
from backend.services.embeddings import embed_text, format_vector, build_decision_text


router = APIRouter(prefix="/confirm", tags=["confirm"])


SELECT_DECISION_SQL = text(
    """
    SELECT
        id,
        decision,
        reasoning,
        alternatives_rejected,
        status,
        source,
        capture_scope,
        confirmation_id,
        created_at
    FROM decisions
    WHERE confirmation_id = :confirmation_id
    """
)


INSERT_DECISION_SQL = text(
    """
    INSERT INTO decisions (
        raw_input,
        decision,
        reasoning,
        alternatives_rejected,
        status,
        source,
        capture_scope,
        confirmation_id,
        embedding
    )
    VALUES (
        :raw_input,
        :decision,
        :reasoning,
        :alternatives_rejected,
        'active',
        :source,
        :capture_scope,
        :confirmation_id,
        CAST(:embedding AS vector)
    )
    RETURNING
        id,
        decision,
        reasoning,
        alternatives_rejected,
        status,
        source,
        capture_scope,
        confirmation_id,
        created_at
    """
)


def row_to_response(row: Any) -> SavedDecisionResponse:
    data = dict(row._mapping)
    data["alternatives_rejected"] = data["alternatives_rejected"] or []
    return SavedDecisionResponse.model_validate(data)


def find_existing_decision(confirmation_id: Any) -> SavedDecisionResponse | None:
    with engine.connect() as connection:
        row = connection.execute(
            SELECT_DECISION_SQL,
            {"confirmation_id": confirmation_id},
        ).fetchone()

    if row is None:
        return None

    return row_to_response(row)


@router.post("", response_model=SavedDecisionResponse)
def confirm_decision(request: ConfirmRequest) -> SavedDecisionResponse:
    embedding = embed_text(
        build_decision_text(
            request.decision,
            request.reasoning,
            request.alternatives_rejected,
        )
    )

    try:
        with engine.begin() as connection:
            saved = connection.execute(
                INSERT_DECISION_SQL,
                {
                    "raw_input": request.raw_input,
                    "decision": request.decision,
                    "reasoning": request.reasoning,
                    "alternatives_rejected": request.alternatives_rejected,
                    "source": request.source,
                    "capture_scope": request.capture_scope,
                    "confirmation_id": request.confirmation_id,
                    "embedding": format_vector(embedding),
                },
            ).fetchone()
    except IntegrityError as exc:
        existing = find_existing_decision(request.confirmation_id)
        if existing is not None:
            return existing

        raise HTTPException(status_code=500, detail="Failed to confirm decision") from exc

    if saved is None:
        raise HTTPException(status_code=500, detail="Database did not return saved row")

    return row_to_response(saved)
