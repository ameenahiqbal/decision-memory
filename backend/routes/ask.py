from fastapi import APIRouter, HTTPException

from backend.models import AskRequest, AskResponse
from backend.services.answering import AnsweringError, generate_answer
from backend.services.embeddings import embed_text
from backend.services.retrieval import search_decisions

router = APIRouter(prefix="/ask", tags=["ask"])


@router.post("", response_model=AskResponse)
def ask_question(request: AskRequest) -> AskResponse:
    query_embedding = embed_text(request.question)
    retrieved_decisions, best_similarity = search_decisions(query_embedding)

    if not retrieved_decisions:
        return AskResponse(answer_found=False, best_similarity=best_similarity)

    try:
        answer = generate_answer(request.question, retrieved_decisions)
    except AnsweringError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return AskResponse(
        answer_found=True,
        answer=answer,
        retrieved_decisions=retrieved_decisions,
        best_similarity=best_similarity
    )
