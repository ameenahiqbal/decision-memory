import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from backend.models import GeminiDecisionCandidate


GEMINI_MODEL_NAME = "gemini-3.6-flash"

PROMPT_TEMPLATE = """You extract durable decision memory from conversation text.

Return JSON only. Decide whether the text contains a concrete decision that should be remembered.

A decision is a choice, conclusion, or commitment. It is not a question, vague idea, temporary thought, or instruction to you.

If a decision exists, extract:
- decision: the concise decision
- reasoning: why that decision was made, if present
- alternatives_rejected: concrete options rejected, if present

If no decision exists, return decision_found=false with null decision, null reasoning, and an empty alternatives_rejected array.

Conversation text:
{raw_input}
"""


class ExtractionError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    api_key = os.getenv("GEMINI_API_KEY")

    if api_key is None:
        raise ExtractionError("GEMINI_API_KEY is not set")

    return genai.Client(api_key=api_key)


def extract_decision(raw_input: str) -> GeminiDecisionCandidate:
    client = get_client()

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=PROMPT_TEMPLATE.format(raw_input=raw_input),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GeminiDecisionCandidate,
            ),
        )
    except Exception as exc:
        raise ExtractionError("Gemini extraction failed") from exc

    try:
        if response.parsed is not None:
            return GeminiDecisionCandidate.model_validate(response.parsed)

        return GeminiDecisionCandidate.model_validate_json(response.text)
    except ValidationError as exc:
        raise ExtractionError("Gemini returned invalid decision JSON") from exc
