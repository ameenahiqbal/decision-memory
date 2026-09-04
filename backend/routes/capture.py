from fastapi import APIRouter, HTTPException

from backend.models import CaptureRequest, CaptureResponse
from backend.services.extraction import ExtractionError, extract_decision


router = APIRouter(prefix="/capture", tags=["capture"])


@router.post("", response_model=CaptureResponse)
def capture_decision(request: CaptureRequest) -> CaptureResponse:
    try:
        candidate = extract_decision(request.raw_input)
    except ExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return CaptureResponse(
        raw_input=request.raw_input,
        source=request.source,
        capture_scope=request.capture_scope,
        decision_found=candidate.decision_found,
        decision=candidate.decision,
        reasoning=candidate.reasoning,
        alternatives_rejected=candidate.alternatives_rejected,
    )
